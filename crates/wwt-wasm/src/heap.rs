//! The translator's heap in its own linear memory.
//!
//! Translating a large PE makes hundreds of millions of allocations, nearly
//! all of them small and short-lived, and holds gigabytes at its peak. Two
//! costs decide the design: `memory.grow` takes about a millisecond in a
//! browser however little it adds, and every live byte counts against the
//! 4 GiB a 32-bit memory can have.
//!
//! * Blocks up to [`SMALL_MAX`] bytes come from *slabs*: runs of 4 KiB
//!   granules cut into blocks of one size. Each thread keeps a list of free
//!   blocks per size, which serves nearly all requests, and fills it from the
//!   slabs it owns.
//! * Everything larger is a run of granules of its own (a *span*), found by
//!   size among the free ones, merged with free neighbours when released, and
//!   extended in place when it can be. Slabs are spans too, so memory moves
//!   between block sizes.
//!
//! Threads: a block returned to a slab another thread owns goes onto the
//! slab's `remote` list, which the owner empties when it runs out of blocks.
//! A slab without free blocks has no owner, and the first thread to return a
//! block to it takes it over: what one thread builds and others consume is
//! reused by the consumers instead of piling up with the producer. Only spans
//! are shared, under a lock. Without WebAssembly's `atomics` feature the
//! atomics and the lock compile to plain memory accesses.
//!
//! All addresses are `u32` offsets in the memory; 0 stands for none.

use std::alloc::Layout;
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard};

/// The largest block that comes from a slab.
const SMALL_MAX: usize = 8192;
/// Unit of spans.
const GRANULE: usize = 4096;
/// Granules in a WebAssembly page, the unit `memory.grow` takes.
const PAGE_GRANULES: u32 = 16;
/// Granules in the largest memory.
const GRANULES: usize = 1 << 20;

/// Memory grows by a quarter of its size, within these bounds (in pages). A
/// heap that only translates code found at run time stays small, and one near
/// the end of the address space does not claim much more than it uses.
const MIN_GROWTH: u32 = 16;
const MAX_GROWTH: u32 = 1024;

/// A growing linear memory.
pub trait Memory {
    /// The byte at offset `at`.
    fn at(&self, at: u32) -> *mut u8;
    /// The offset of `p`.
    fn offset(&self, p: *mut u8) -> u32;
    /// The size in pages of 64 KiB.
    fn pages(&self) -> u32;
    /// Adds `pages` pages, which read as zero. Returns the size before, or
    /// `None` when that much is not to be had.
    fn grow(&self, pages: u32) -> Option<u32>;
}

// ---- Block sizes ---------------------------------------------------------

/// The multiples of 16 up to 128, then four sizes per doubling.
const CLASSES: usize = 32;

const fn class_of(size: usize) -> usize {
    if size <= 128 {
        (size - 1) >> 4
    } else {
        let e = usize::BITS - 1 - (size - 1).leading_zeros();
        8 + (e as usize - 7) * 4 + ((size - 1) >> (e - 2) & 3)
    }
}

const fn class_size(class: usize) -> usize {
    if class < 8 {
        (class + 1) * 16
    } else {
        let base = 128 << ((class - 8) / 4);
        base + ((class - 8) % 4 + 1) * (base / 4)
    }
}

/// Granules of a slab per class: the fewest that hold a useful number of
/// blocks and leave little over at the end.
const SLAB_GRANULES: [u8; CLASSES] = {
    let mut table = [0; CLASSES];
    let mut c = 0;
    while c < CLASSES {
        let size = class_size(c);
        let mut n = if size <= 1024 { 4 } else { 8 };
        loop {
            let room = n * GRANULE - HEADER as usize;
            if room / size >= 8 && room % size * 24 <= room {
                break;
            }
            n += 1;
        }
        table[c] = n as u8;
        c += 1;
    }
    table
};

/// Blocks of a slab per class.
const SLAB_BLOCKS: [u32; CLASSES] = {
    let mut table = [0; CLASSES];
    let mut c = 0;
    while c < CLASSES {
        table[c] = (SLAB_GRANULES[c] as u32 * GRANULE as u32 - HEADER) / class_size(c) as u32;
        c += 1;
    }
    table
};

/// Free blocks a thread keeps at hand per class: a slab's worth of the sizes
/// that are allocated and freed all the time, none of the larger ones. Those
/// hold what stays, and a block freed among them had better wait for the rest
/// of its slab than take the next thing that stays: were the last block freed
/// always reused first, few slabs would ever empty and serve another size.
const CACHED: [i32; CLASSES] = {
    let mut table = [0; CLASSES];
    let mut c = 0;
    while class_size(c) <= 256 {
        table[c] = SLAB_BLOCKS[c] as i32;
        c += 1;
    }
    table
};

/// The class of blocks `layout` is served from, or `None` for a span.
#[inline(always)]
fn small_class(layout: Layout) -> Option<usize> {
    (layout.size() <= SMALL_MAX && layout.align() <= 16).then(|| class_of(layout.size()))
}

fn granules(size: usize) -> u32 {
    size.div_ceil(GRANULE) as u32
}

// ---- Slabs ---------------------------------------------------------------

/// The start of a slab; its blocks follow. The `Cell`s belong to the owner.
#[repr(C, align(16))]
struct Slab {
    /// Blocks returned, each holding the next one's address.
    free: Cell<u32>,
    /// Blocks handed out, counting those on `remote`.
    used: Cell<u32>,
    /// Blocks handed out at least once: the first ones of the slab.
    touched: Cell<u32>,
    class: Cell<u32>,
    /// Neighbours in the owner's list of slabs of this class.
    next: Cell<u32>,
    prev: Cell<u32>,
    /// The owning thread's `Local::id`, or `NOBODY`.
    owner: AtomicU32,
    /// Blocks other threads returned, linked like `free`, with `OWNED` set
    /// while the slab has an owner.
    remote: AtomicU32,
}

const HEADER: u32 = std::mem::size_of::<Slab>() as u32;
const NOBODY: u32 = u32::MAX;
/// Blocks are 16-byte aligned, which leaves the low bit free.
const OWNED: u32 = 1;

/// A thread's own part of the heap.
pub struct Local {
    /// Identifies the thread as an owner; 0 until it first needs that.
    id: Cell<u32>,
    /// Free blocks per class, linked like `Slab::free`: the ones freed last
    /// come first, still in the processor's cache.
    cache: [Cell<u32>; CLASSES],
    /// `CACHED` less the length of each cache list: how many more it takes. A
    /// list filled from a slab may be longer.
    room: [Cell<i32>; CLASSES],
    /// The slabs this thread owns per class.
    slabs: [Cell<u32>; CLASSES],
}

impl Local {
    pub const fn new() -> Local {
        let room = [const { Cell::new(0) }; CLASSES];
        let mut c = 0;
        while c < CLASSES {
            room[c].replace(CACHED[c]);
            c += 1;
        }
        Local {
            id: Cell::new(0),
            cache: [const { Cell::new(0) }; CLASSES],
            room,
            slabs: [const { Cell::new(0) }; CLASSES],
        }
    }
}

// ---- Spans ---------------------------------------------------------------

/// What `Heap::map` holds for a granule: for one of a slab, one more than its
/// distance from the slab's first; for the first and last granule of any
/// other span, whether it is free. Other granules may hold anything.
const IN_USE: u8 = 0;
const FREE: u8 = u8::MAX;

/// Free spans by size: exact up to 63 granules, then eight per doubling.
const BINS: usize = 192;

fn bin_of(n: u32) -> usize {
    if n < 64 {
        n as usize
    } else {
        let e = n.ilog2();
        64 + (e as usize - 6) * 8 + (n >> (e - 3) & 7) as usize
    }
}

/// How many spans of a bin that also holds shorter ones are tried.
const BIN_PROBES: usize = 8;

/// The start of a free span. Its last word repeats `size`.
#[repr(C)]
struct FreeSpan {
    size: Cell<u32>,
    /// Neighbours in the bin, as granule numbers.
    next: Cell<u32>,
    prev: Cell<u32>,
}

struct Spans {
    bins: [u32; BINS],
    /// Which bins hold spans.
    filled: [u32; BINS / 32],
    /// The granule after the last one of the memory taken so far.
    end: u32,
}

pub struct Heap<M> {
    memory: M,
    spans: Mutex<Spans>,
    last_id: AtomicU32,
    map: [AtomicU8; GRANULES],
}

// SAFETY: slabs are used by one owner at a time, which `Slab::owner` and
// `Slab::remote` hand over; everything else is atomic or under the lock.
unsafe impl<M: Sync> Sync for Heap<M> {}

impl<M: Memory> Heap<M> {
    pub const fn new(memory: M) -> Heap<M> {
        Heap {
            memory,
            spans: Mutex::new(Spans {
                bins: [0; BINS],
                filled: [0; BINS / 32],
                end: 0,
            }),
            last_id: AtomicU32::new(0),
            map: [const { AtomicU8::new(IN_USE) }; GRANULES],
        }
    }

    /// # Safety
    /// As for `GlobalAlloc::alloc`, with `local` used by this thread only.
    #[inline]
    pub unsafe fn alloc(&self, local: &Local, layout: Layout) -> *mut u8 {
        let Some(class) = small_class(layout) else {
            return self.alloc_span(layout);
        };
        let block = local.cache[class].get();
        if block == 0 {
            return self.alloc_slow(local, class);
        }
        local.cache[class].set(self.link(block).get());
        local.room[class].set(local.room[class].get() + 1);
        self.memory.at(block)
    }

    /// # Safety
    /// As for `GlobalAlloc::dealloc`, with `local` used by this thread only.
    #[inline]
    pub unsafe fn dealloc(&self, local: &Local, p: *mut u8, layout: Layout) {
        let block = self.memory.offset(p);
        let Some(class) = small_class(layout) else {
            let first = block / GRANULE as u32;
            return self.lock().release(self, first, granules(layout.size()));
        };
        if local.room[class].get() <= 0 {
            return self.free_slow(local, class, block);
        }
        self.keep(local, class, block);
    }

    /// Adds a block to a cache list.
    #[inline(always)]
    unsafe fn keep(&self, local: &Local, class: usize, block: u32) {
        self.link(block).set(local.cache[class].get());
        local.cache[class].set(block);
        local.room[class].set(local.room[class].get() - 1);
    }

    /// # Safety
    /// As for `GlobalAlloc::realloc`, with `local` used by this thread only.
    pub unsafe fn realloc(
        &self,
        local: &Local,
        p: *mut u8,
        layout: Layout,
        size: usize,
    ) -> *mut u8 {
        let new = Layout::from_size_align_unchecked(size, layout.align());
        match (small_class(layout), small_class(new)) {
            (Some(a), Some(b)) if a == b => return p,
            (None, None) => {
                let first = self.memory.offset(p) / GRANULE as u32;
                let (from, to) = (granules(layout.size()), granules(size));
                if from == to || self.lock().resize(self, first, from, to) {
                    return p;
                }
            }
            _ => {}
        }
        let q = self.alloc(local, new);
        if !q.is_null() {
            std::ptr::copy_nonoverlapping(p, q, layout.size().min(size));
            self.dealloc(local, p, layout);
        }
        q
    }

    /// Gives up what `local` holds, for a thread that ends or will not
    /// allocate for long: other threads take its slabs over as they return
    /// blocks to them.
    ///
    /// # Safety
    /// `local` must be used by this thread only.
    #[cfg(any(test, target_feature = "atomics"))]
    pub unsafe fn release(&self, local: &Local) {
        for class in 0..CLASSES {
            self.flush(local, class, 0);
            let list = &local.slabs[class];
            while list.get() != 0 {
                let at = list.get();
                let slab = self.slab(at);
                self.collect(slab);
                self.unlink(local, slab);
                if slab.used.get() == 0 {
                    self.free_slab(at, slab);
                } else if !self.disown(local, slab) {
                    self.insert(local, at, slab);
                }
            }
        }
    }

    unsafe fn slab(&self, at: u32) -> &Slab {
        &*(self.memory.at(at) as *const Slab)
    }

    /// The link a free block holds.
    unsafe fn link(&self, block: u32) -> &Cell<u32> {
        &*(self.memory.at(block) as *const Cell<u32>)
    }

    /// Frees a block the cache has no room for.
    #[cold]
    #[inline(never)]
    unsafe fn free_slow(&self, local: &Local, class: usize, block: u32) {
        if CACHED[class] == 0 {
            return self.free_block(local, block);
        }
        self.flush(local, class, CACHED[class] / 2);
        self.keep(local, class, block);
    }

    /// Returns all but the first `keep` blocks of a cache list to their slabs.
    unsafe fn flush(&self, local: &Local, class: usize, keep: i32) {
        let mut last = &local.cache[class];
        for _ in 0..keep {
            last = self.link(last.get());
        }
        let mut block = last.replace(0);
        while block != 0 {
            let next = self.link(block).get();
            self.free_block(local, block);
            block = next;
        }
        local.room[class].set(CACHED[class] - keep);
    }

    /// Returns a block to its slab.
    unsafe fn free_block(&self, local: &Local, block: u32) {
        let granule = block / GRANULE as u32;
        let back = self.map[granule as usize].load(Ordering::Relaxed) as u32 - 1;
        let slab_at = (granule - back) * GRANULE as u32;
        if self.slab(slab_at).owner.load(Ordering::Relaxed) == local.id.get() {
            self.free_own(local, slab_at, block);
        } else {
            self.free_remote(local, slab_at, block);
        }
    }

    unsafe fn free_own(&self, local: &Local, slab_at: u32, block: u32) {
        let slab = self.slab(slab_at);
        self.link(block).set(slab.free.get());
        slab.free.set(block);
        slab.used.set(slab.used.get() - 1);
        if slab.used.get() == 0 {
            self.unlink(local, slab);
            self.free_slab(slab_at, slab);
        }
    }

    /// Returns a block to a slab this thread does not own.
    unsafe fn free_remote(&self, local: &Local, slab_at: u32, block: u32) {
        let slab = self.slab(slab_at);
        let mut old = slab.remote.load(Ordering::Relaxed);
        loop {
            let new = if old == 0 {
                OWNED
            } else {
                self.link(block).set(old & !OWNED);
                block | OWNED
            };
            match slab
                .remote
                .compare_exchange_weak(old, new, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(now) => old = now,
            }
        }
        if old == 0 {
            slab.owner.store(self.id(local), Ordering::Relaxed);
            self.insert(local, slab_at, slab);
            self.free_own(local, slab_at, block);
        }
    }

    fn id(&self, local: &Local) -> u32 {
        if local.id.get() == 0 {
            local
                .id
                .set(self.last_id.fetch_add(1, Ordering::Relaxed) + 1);
        }
        local.id.get()
    }

    /// Allocates when the cache is empty, and fills it from a slab.
    #[cold]
    #[inline(never)]
    unsafe fn alloc_slow(&self, local: &Local, class: usize) -> *mut u8 {
        loop {
            let mut at = local.slabs[class].get();
            if at == 0 {
                at = self.new_slab(local, class);
                if at == 0 {
                    return std::ptr::null_mut();
                }
            }
            let slab = self.slab(at);
            self.collect(slab);
            if slab.free.get() == 0 {
                self.extend(at, slab);
            }
            let block = slab.free.replace(0);
            if block != 0 {
                let n = slab.touched.get() - slab.used.get();
                slab.used.set(slab.touched.get());
                local.cache[class].set(self.link(block).get());
                local.room[class].set(CACHED[class] - (n as i32 - 1));
                return self.memory.at(block);
            }
            self.unlink(local, slab);
            if !self.disown(local, slab) {
                self.insert(local, at, slab);
            }
        }
    }

    /// Takes back the blocks other threads freed.
    unsafe fn collect(&self, slab: &Slab) {
        if slab.remote.load(Ordering::Relaxed) == OWNED {
            return;
        }
        let mut block = slab.remote.swap(OWNED, Ordering::Acquire) & !OWNED;
        while block != 0 {
            let link = self.link(block);
            let next = link.get();
            link.set(slab.free.get());
            slab.free.set(block);
            slab.used.set(slab.used.get() - 1);
            block = next;
        }
    }

    /// Puts blocks never used so far on the free list, a granule's worth at a
    /// time: the rest of the slab stays untouched until it is needed.
    unsafe fn extend(&self, at: u32, slab: &Slab) {
        let class = slab.class.get() as usize;
        let size = class_size(class) as u32;
        let touched = slab.touched.get();
        let n = (GRANULE as u32 / size)
            .max(1)
            .min(SLAB_BLOCKS[class] - touched);
        for i in (touched..touched + n).rev() {
            let block = at + HEADER + i * size;
            self.link(block).set(slab.free.get());
            slab.free.set(block);
        }
        slab.touched.set(touched + n);
    }

    /// Gives up a slab, unlinked already. Fails when a block was returned to
    /// it meanwhile, which only its owner can take back.
    unsafe fn disown(&self, local: &Local, slab: &Slab) -> bool {
        slab.owner.store(NOBODY, Ordering::Relaxed);
        let given = slab
            .remote
            .compare_exchange(OWNED, 0, Ordering::Release, Ordering::Relaxed);
        if given.is_err() {
            slab.owner.store(local.id.get(), Ordering::Relaxed);
        }
        given.is_ok()
    }

    /// Adds a slab after the first one, so that its other blocks have time to
    /// be freed too before it is used.
    unsafe fn insert(&self, local: &Local, at: u32, slab: &Slab) {
        let list = &local.slabs[slab.class.get() as usize];
        let head = list.get();
        slab.prev.set(head);
        if head == 0 {
            slab.next.set(0);
            list.set(at);
            return;
        }
        let head = self.slab(head);
        slab.next.set(head.next.get());
        if head.next.get() != 0 {
            self.slab(head.next.get()).prev.set(at);
        }
        head.next.set(at);
    }

    unsafe fn unlink(&self, local: &Local, slab: &Slab) {
        let (prev, next) = (slab.prev.get(), slab.next.get());
        if prev != 0 {
            self.slab(prev).next.set(next);
        } else {
            local.slabs[slab.class.get() as usize].set(next);
        }
        if next != 0 {
            self.slab(next).prev.set(prev);
        }
    }

    /// Returns the new slab, first in `local`'s list, or 0.
    unsafe fn new_slab(&self, local: &Local, class: usize) -> u32 {
        let n = SLAB_GRANULES[class] as u32;
        let Some(first) = self.lock().take(self, n) else {
            return 0;
        };
        for i in 0..n {
            self.map[(first + i) as usize].store(i as u8 + 1, Ordering::Relaxed);
        }
        let at = first * GRANULE as u32;
        (self.memory.at(at) as *mut Slab).write(Slab {
            free: Cell::new(0),
            used: Cell::new(0),
            touched: Cell::new(0),
            class: Cell::new(class as u32),
            next: Cell::new(0),
            prev: Cell::new(0),
            owner: AtomicU32::new(self.id(local)),
            remote: AtomicU32::new(OWNED),
        });
        self.insert(local, at, self.slab(at));
        at
    }

    unsafe fn free_slab(&self, at: u32, slab: &Slab) {
        let n = SLAB_GRANULES[slab.class.get() as usize] as u32;
        self.lock().release(self, at / GRANULE as u32, n);
    }

    fn lock(&self) -> MutexGuard<'_, Spans> {
        self.spans
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_span(&self, layout: Layout) -> *mut u8 {
        let n = granules(layout.size().max(1));
        // Any granule will do up to its own alignment. For more, take enough
        // to find an aligned one and return the rest.
        let align = granules(layout.align());
        let mut spans = self.lock();
        let Some(first) = spans.take(self, n + align - 1) else {
            return std::ptr::null_mut();
        };
        let start = if align > 1 {
            let base = self.memory.at(0) as usize / GRANULE;
            let start = (base + first as usize).next_multiple_of(align as usize) - base;
            spans.trim(self, first, n + align - 1, start as u32, n);
            start as u32
        } else {
            first
        };
        self.memory.at(start * GRANULE as u32)
    }
}

impl Spans {
    unsafe fn head<'a, M: Memory>(&self, heap: &'a Heap<M>, first: u32) -> &'a FreeSpan {
        &*(heap.memory.at(first * GRANULE as u32) as *const FreeSpan)
    }

    /// The last word of the granule before `granule`.
    unsafe fn tail<'a, M: Memory>(&self, heap: &'a Heap<M>, granule: u32) -> &'a Cell<u32> {
        let at = (granule - 1) * GRANULE as u32 + (GRANULE as u32 - 4);
        &*(heap.memory.at(at) as *const Cell<u32>)
    }

    fn is_free<M: Memory>(&self, heap: &Heap<M>, granule: u32) -> bool {
        heap.map[granule as usize].load(Ordering::Relaxed) == FREE
    }

    fn mark<M: Memory>(&self, heap: &Heap<M>, first: u32, n: u32, mark: u8) {
        heap.map[first as usize].store(mark, Ordering::Relaxed);
        heap.map[(first + n - 1) as usize].store(mark, Ordering::Relaxed);
    }

    /// Adds a free span to its bin.
    unsafe fn add<M: Memory>(&mut self, heap: &Heap<M>, first: u32, n: u32) {
        self.mark(heap, first, n, FREE);
        let bin = bin_of(n);
        let next = self.bins[bin];
        let head = self.head(heap, first);
        head.size.set(n);
        head.next.set(next);
        head.prev.set(0);
        self.tail(heap, first + n).set(n);
        if next != 0 {
            self.head(heap, next).prev.set(first);
        }
        self.bins[bin] = first;
        self.filled[bin / 32] |= 1 << (bin % 32);
    }

    /// Removes a free span from its bin. Returns its size.
    unsafe fn remove<M: Memory>(&mut self, heap: &Heap<M>, first: u32) -> u32 {
        let head = self.head(heap, first);
        let (size, next, prev) = (head.size.get(), head.next.get(), head.prev.get());
        let bin = bin_of(size);
        if prev != 0 {
            self.head(heap, prev).next.set(next);
        } else {
            self.bins[bin] = next;
            if next == 0 {
                self.filled[bin / 32] &= !(1 << (bin % 32));
            }
        }
        if next != 0 {
            self.head(heap, next).prev.set(prev);
        }
        size
    }

    /// The size of the free span that ends before `granule`, or 0.
    unsafe fn free_before<M: Memory>(&self, heap: &Heap<M>, granule: u32) -> u32 {
        if granule == 0 || !self.is_free(heap, granule - 1) {
            return 0;
        }
        self.tail(heap, granule).get()
    }

    /// The size of the free span that starts at `granule`, or 0.
    unsafe fn free_at<M: Memory>(&self, heap: &Heap<M>, granule: u32) -> u32 {
        if granule >= self.end || !self.is_free(heap, granule) {
            return 0;
        }
        self.head(heap, granule).size.get()
    }

    /// Frees granules in use, merging them with free neighbours.
    unsafe fn release<M: Memory>(&mut self, heap: &Heap<M>, mut first: u32, mut n: u32) {
        let after = self.free_at(heap, first + n);
        if after != 0 {
            self.remove(heap, first + n);
            n += after;
        }
        let before = self.free_before(heap, first);
        if before != 0 {
            first -= before;
            self.remove(heap, first);
            n += before;
        }
        self.add(heap, first, n);
    }

    /// Takes `n` granules, growing the memory when no free span fits.
    unsafe fn take<M: Memory>(&mut self, heap: &Heap<M>, n: u32) -> Option<u32> {
        if n as usize > GRANULES {
            return None;
        }
        let first = loop {
            if let Some(first) = self.find(heap, n) {
                break first;
            }
            if !self.grow(heap, n) {
                return None;
            }
        };
        let size = self.remove(heap, first);
        if size > n {
            self.add(heap, first + n, size - n);
        }
        self.mark(heap, first, n, IN_USE);
        Some(first)
    }

    /// A free span of at least `n` granules: a tight one, not always the
    /// tightest.
    unsafe fn find<M: Memory>(&self, heap: &Heap<M>, n: u32) -> Option<u32> {
        let mut bin = bin_of(n);
        if n >= 64 {
            let mut best = (u32::MAX, 0);
            let mut at = self.bins[bin];
            for _ in 0..BIN_PROBES {
                if at == 0 {
                    break;
                }
                let span = self.head(heap, at);
                let size = span.size.get();
                if size >= n && size < best.0 {
                    best = (size, at);
                }
                at = span.next.get();
            }
            if best.1 != 0 {
                return Some(best.1);
            }
            bin += 1;
        }
        let mut word = bin / 32;
        let mut filled = self.filled.get(word)? & (u32::MAX << (bin % 32));
        while filled == 0 {
            word += 1;
            filled = *self.filled.get(word)?;
        }
        Some(self.bins[word * 32 + filled.trailing_zeros() as usize])
    }

    /// Grows the memory for a span of `n` granules at its end.
    unsafe fn grow<M: Memory>(&mut self, heap: &Heap<M>, n: u32) -> bool {
        let size = heap.memory.pages();
        // The end of the memory may be free already. It is not ours when the
        // host has grown the memory itself.
        let have = if self.end == size * PAGE_GRANULES {
            self.free_before(heap, self.end)
        } else {
            0
        };
        let need = (n - have.min(n - 1)).div_ceil(PAGE_GRANULES);
        let most = (GRANULES as u32 / PAGE_GRANULES).saturating_sub(size);
        let mut pages = (size / 4).clamp(MIN_GROWTH, MAX_GROWTH).min(most).max(need);
        let before = loop {
            if let Some(before) = heap.memory.grow(pages) {
                break before;
            }
            if pages == need {
                return false;
            }
            pages = (pages / 2).max(need);
        };
        let first = before * PAGE_GRANULES;
        self.end = first + pages * PAGE_GRANULES;
        self.release(heap, first, pages * PAGE_GRANULES);
        true
    }

    /// Makes a span in use longer or shorter without moving it, if possible.
    unsafe fn resize<M: Memory>(&mut self, heap: &Heap<M>, first: u32, from: u32, to: u32) -> bool {
        if to < from {
            self.trim(heap, first, from, first, to);
            return true;
        }
        let after = first + from;
        let mut free = self.free_at(heap, after);
        // When a copy would grow the memory anyway, growing it by the
        // difference is enough if this is the last span.
        if from + free < to
            && after + free == self.end
            && self.find(heap, to).is_none()
            && self.grow(heap, to - from)
        {
            free = self.free_at(heap, after);
        }
        if from + free < to {
            return false;
        }
        self.remove(heap, after);
        if from + free > to {
            self.add(heap, first + to, from + free - to);
        }
        self.mark(heap, first, to, IN_USE);
        true
    }

    /// Keeps `n` granules from `start` of a span in use and frees the rest.
    unsafe fn trim<M: Memory>(&mut self, heap: &Heap<M>, first: u32, len: u32, start: u32, n: u32) {
        self.mark(heap, start, n, IN_USE);
        let (before, after) = (start - first, first + len - (start + n));
        if before != 0 {
            self.mark(heap, first, before, IN_USE);
            self.release(heap, first, before);
        }
        if after != 0 {
            self.mark(heap, start + n, after, IN_USE);
            self.release(heap, start + n, after);
        }
    }
}

// ---- The module's allocator ----------------------------------------------

#[cfg(target_arch = "wasm32")]
mod global {
    use super::{Heap, Layout, Local, Memory};
    use core::arch::wasm32::{memory_grow, memory_size};
    use std::alloc::GlobalAlloc;

    struct LinearMemory;

    impl Memory for LinearMemory {
        #[inline(always)]
        fn at(&self, at: u32) -> *mut u8 {
            std::ptr::with_exposed_provenance_mut(at as usize)
        }
        #[inline(always)]
        fn offset(&self, p: *mut u8) -> u32 {
            p.expose_provenance() as u32
        }
        fn pages(&self) -> u32 {
            memory_size::<0>() as u32
        }
        fn grow(&self, pages: u32) -> Option<u32> {
            let before = memory_grow::<0>(pages as usize);
            (before != usize::MAX).then_some(before as u32)
        }
    }

    struct ModuleHeap;

    static HEAP: Heap<LinearMemory> = Heap::new(LinearMemory);
    thread_local! {
        static LOCAL: Local = const { Local::new() };
    }
    #[global_allocator]
    static ALLOCATOR: ModuleHeap = ModuleHeap;

    /// For a worker that ends, or waits for others: hands its part of the
    /// heap to the threads still running.
    #[cfg(target_feature = "atomics")]
    #[no_mangle]
    pub extern "C" fn wwt_release_thread_heap() {
        // SAFETY: a thread's `Local` is reached from that thread only.
        LOCAL.with(|local| unsafe { HEAP.release(local) })
    }

    // SAFETY: `Heap` follows the same contract, and a thread's `Local` is
    // reached from that thread only.
    unsafe impl GlobalAlloc for ModuleHeap {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            LOCAL.with(|local| HEAP.alloc(local, layout))
        }
        #[inline]
        unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
            LOCAL.with(|local| HEAP.dealloc(local, p, layout))
        }
        unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            LOCAL.with(|local| HEAP.realloc(local, p, layout, size))
        }
    }
}

#[cfg(test)]
mod tests;
