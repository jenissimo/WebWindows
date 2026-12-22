use super::*;
use std::alloc::{GlobalAlloc, System};
use std::sync::atomic::Ordering::Relaxed;

const PAGE: usize = 1 << 16;

/// The pages `first..first + limit` of a 32-bit address space. Those below
/// `first` count as taken by something else.
struct Region {
    mapping: *mut u8,
    first: u32,
    limit: u32,
    pages: AtomicU32,
    growths: AtomicU32,
}

// SAFETY: the heap hands out its memory; `Region` only does arithmetic.
unsafe impl Sync for Region {}
unsafe impl Send for Region {}

impl Region {
    fn layout(limit: u32) -> Layout {
        Layout::from_size_align(limit as usize * PAGE, PAGE).unwrap()
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        unsafe { System.dealloc(self.mapping, Region::layout(self.limit)) }
    }
}

impl Memory for Region {
    fn at(&self, at: u32) -> *mut u8 {
        self.mapping
            .wrapping_sub(self.first as usize * PAGE)
            .wrapping_add(at as usize)
    }
    fn offset(&self, p: *mut u8) -> u32 {
        (p as usize - self.mapping as usize + self.first as usize * PAGE) as u32
    }
    fn pages(&self) -> u32 {
        self.pages.load(Relaxed)
    }
    fn grow(&self, pages: u32) -> Option<u32> {
        let before = self.pages.load(Relaxed);
        if before + pages > self.first + self.limit {
            return None;
        }
        self.growths.fetch_add(1, Relaxed);
        self.pages.store(before + pages, Relaxed);
        Some(before)
    }
}

fn heap(first: u32, limit: u32) -> Box<Heap<Region>> {
    let mapping = unsafe { System.alloc_zeroed(Region::layout(limit)) };
    assert!(!mapping.is_null());
    Box::new(Heap::new(Region {
        mapping,
        first,
        limit,
        pages: AtomicU32::new(first),
        growths: AtomicU32::new(0),
    }))
}

/// Address spaces to test in: at the start, and up to the 4 GiB end.
fn placements(limit: u32) -> [Box<Heap<Region>>; 2] {
    [heap(17, limit), heap(65536 - limit, limit)]
}

impl Heap<Region> {
    /// Checks the free spans and returns the granules they hold.
    fn check(&self) -> Vec<u32> {
        let spans = self.lock();
        let mut out = vec![];
        for bin in 0..BINS {
            let mut at = spans.bins[bin];
            assert_eq!(spans.filled[bin / 32] >> (bin % 32) & 1 != 0, at != 0);
            let mut prev = 0;
            while at != 0 {
                unsafe {
                    let head = spans.head(self, at);
                    let n = head.size.get();
                    assert_eq!(bin_of(n), bin);
                    assert_eq!(head.prev.get(), prev);
                    assert_eq!(spans.tail(self, at + n).get(), n);
                    assert!(spans.is_free(self, at) && spans.is_free(self, at + n - 1));
                    assert_eq!(spans.free_before(self, at), 0, "unmerged");
                    assert_eq!(spans.free_at(self, at + n), 0, "unmerged");
                    out.push(n);
                    prev = at;
                    at = head.next.get();
                }
            }
        }
        out
    }

    /// Checks that everything was returned and merged into one span.
    fn check_empty(&self) {
        let taken = self.memory.pages() - self.memory.first;
        assert_eq!(self.check(), [taken * PAGE_GRANULES]);
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize
    }
    /// Mostly small sizes, some of each magnitude.
    fn size(&mut self) -> usize {
        let bits = [3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 16, 19][self.next() % 12];
        self.next() % (1 << bits) + 1
    }
    fn layout(&mut self) -> Layout {
        let align = 1 << [0, 0, 2, 3, 3, 4, 4, 6, 12, 14][self.next() % 10];
        Layout::from_size_align(self.size(), align).unwrap()
    }
}

/// A block filled with a pattern of its own.
struct Block {
    p: *mut u8,
    layout: Layout,
    seed: u8,
}

// SAFETY: a block has one user at a time.
unsafe impl Send for Block {}

impl Block {
    fn new(heap: &Heap<Region>, local: &Local, layout: Layout, seed: u8) -> Option<Block> {
        let p = unsafe { heap.alloc(local, layout) };
        if p.is_null() {
            return None;
        }
        assert_eq!(p as usize % layout.align(), 0);
        let mut block = Block { p, layout, seed };
        block.fill();
        Some(block)
    }

    fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.p, self.layout.size()) }
    }

    fn fill(&mut self) {
        let seed = self.seed;
        for (i, b) in self.bytes().iter_mut().enumerate() {
            *b = seed.wrapping_add((i % 251) as u8);
        }
    }

    fn verify(&mut self, len: usize) {
        let seed = self.seed;
        for (i, b) in self.bytes()[..len].iter().enumerate() {
            assert_eq!(*b, seed.wrapping_add((i % 251) as u8), "byte {i}");
        }
    }

    fn realloc(&mut self, heap: &Heap<Region>, local: &Local, size: usize) {
        let p = unsafe { heap.realloc(local, self.p, self.layout, size) };
        if p.is_null() {
            return;
        }
        assert_eq!(p as usize % self.layout.align(), 0);
        let kept = size.min(self.layout.size());
        self.p = p;
        self.layout = Layout::from_size_align(size, self.layout.align()).unwrap();
        self.verify(kept);
        self.fill();
    }

    fn free(mut self, heap: &Heap<Region>, local: &Local) {
        self.verify(self.layout.size());
        unsafe { heap.dealloc(local, self.p, self.layout) }
    }
}

fn bytes(size: usize) -> Layout {
    Layout::from_size_align(size, 1).unwrap()
}

#[test]
fn classes_cover_every_small_size() {
    for size in 1..=SMALL_MAX {
        let c = class_of(size);
        assert!(class_size(c) >= size, "{size}");
        assert!(c == 0 || class_size(c - 1) < size, "{size}");
    }
    assert_eq!(class_of(SMALL_MAX), CLASSES - 1);
    for (c, &n) in SLAB_GRANULES.iter().enumerate() {
        let room = n as usize * GRANULE - HEADER as usize;
        assert!(room % class_size(c) * 20 <= room, "class {c}");
        assert!(n < FREE);
    }
}

#[test]
fn bins_are_ordered_by_size() {
    let mut last = 0;
    for n in 1..=GRANULES as u32 {
        let bin = bin_of(n);
        assert!(bin == last || bin == last + 1, "{n}");
        last = bin;
    }
    assert!(last < BINS);
}

#[test]
fn blocks_are_reused() {
    let heap = heap(17, 64);
    let local = Local::new();
    for size in [1, 8, 24, 100, 1000, 8192, 8193, 100_000, 1 << 20] {
        unsafe {
            let p = heap.alloc(&local, bytes(size));
            heap.dealloc(&local, p, bytes(size));
            assert_eq!(heap.alloc(&local, bytes(size)), p, "{size}");
            heap.dealloc(&local, p, bytes(size));
        }
    }
    let pages = heap.memory.pages();
    let mut random = Random(1);
    for _ in 0..200_000 {
        let layout = bytes(random.size().min(1 << 17));
        Block::new(&heap, &local, layout, 7)
            .unwrap()
            .free(&heap, &local);
    }
    assert_eq!(heap.memory.pages(), pages);
    unsafe { heap.release(&local) };
    heap.check_empty();
}

#[test]
fn memory_moves_between_block_sizes() {
    let heap = heap(17, 128);
    let local = Local::new();
    let mut reached = 0;
    for size in [16, 5000, 48, 300_000, 700, 8192, 64] {
        let blocks: Vec<Block> = (0..(4 << 20) / size)
            .map(|i| Block::new(&heap, &local, bytes(size), i as u8).unwrap())
            .collect();
        reached = reached.max(heap.memory.pages());
        for block in blocks {
            block.free(&heap, &local);
        }
    }
    // 4 MiB in use each time, plus what rounding and growth ahead add.
    assert!(reached - 17 < 110, "{reached}");
}

#[test]
fn growth_is_geometric_and_bounded() {
    let heap = heap(17, 4096);
    let local = Local::new();
    let blocks: Vec<Block> = (0..400)
        .map(|i| Block::new(&heap, &local, bytes(500_000), i as u8).unwrap())
        .collect();
    let used = (400 * 500_000 / PAGE) as u32;
    assert!(heap.memory.growths.load(Relaxed) < 24);
    assert!(heap.memory.pages() < used * 5 / 4 + 64);
    for block in blocks {
        block.free(&heap, &local);
    }
    heap.check_empty();
}

#[test]
fn large_blocks_grow_in_place() {
    let heap = heap(17, 2048);
    let local = Local::new();
    let mut block = Block::new(&heap, &local, bytes(1 << 20), 3).unwrap();
    let start = block.p;
    for mb in [2, 3, 7, 20, 60, 100] {
        block.realloc(&heap, &local, mb << 20);
        assert_eq!((block.p, block.layout.size()), (start, mb << 20));
    }
    // With a neighbour, up to the space it leaves.
    let next = Block::new(&heap, &local, bytes(1 << 20), 4).unwrap();
    block.realloc(&heap, &local, 10 << 20);
    assert_eq!(block.p, start);
    heap.check();
    block.realloc(&heap, &local, 100 << 20);
    assert_eq!(block.p, start);
    block.free(&heap, &local);
    next.free(&heap, &local);
    heap.check_empty();
}

#[test]
fn exhaustion_uses_all_memory_and_is_recoverable() {
    for heap in placements(256) {
        let local = Local::new();
        for size in [32, 3000, 8000, 60_000, 3 << 20] {
            let mut blocks = vec![];
            while let Some(block) = Block::new(&heap, &local, bytes(size), blocks.len() as u8) {
                blocks.push(block);
            }
            let used = blocks.len() * size;
            assert!(used > 256 * PAGE * 4 / 5, "{size}: {used}");
            assert_eq!(heap.memory.pages(), heap.memory.first + 256);
            // A failed realloc leaves the block as it was.
            let last = blocks.last_mut().unwrap();
            last.realloc(&heap, &local, 20 << 20);
            assert_eq!(last.layout.size(), size);
            for block in blocks {
                block.free(&heap, &local);
            }
            unsafe { heap.release(&local) };
            heap.check_empty();
        }
        let all = bytes(256 * PAGE);
        Block::new(&heap, &local, all, 1)
            .unwrap()
            .free(&heap, &local);
        assert!(Block::new(&heap, &local, bytes(256 * PAGE + 1), 1).is_none());
        assert!(Block::new(&heap, &local, bytes(i32::MAX as usize), 1).is_none());
    }
}

#[test]
fn memory_grown_by_the_host_is_left_alone() {
    let heap = heap(17, 1024);
    let local = Local::new();
    let mut blocks = vec![];
    for i in 0..20 {
        blocks.push(Block::new(&heap, &local, bytes(700_000), i).unwrap());
        if i % 3 == 0 {
            let before = heap.memory.grow(1).unwrap();
            let theirs = heap.memory.at(before << 16);
            unsafe { theirs.write_bytes(0xAA, PAGE) };
        }
        blocks[i as usize / 2].realloc(&heap, &local, 100_000 * (i as usize + 1));
        heap.check();
    }
    for block in blocks {
        block.free(&heap, &local);
    }
    heap.check();
}

#[test]
fn random_operations() {
    for (seed, heap) in placements(1024).into_iter().enumerate() {
        let local = Local::new();
        let mut random = Random(0x9E37_79B9 + seed as u64);
        let mut blocks: Vec<Block> = vec![];
        for step in 0..60_000 {
            // Grow and shrink the population in waves.
            let growing = step / 10_000 % 2 == 0;
            let at = random.next() % blocks.len().max(1);
            match random.next() % 8 {
                0..=1 if !blocks.is_empty() => {
                    let size = random.size();
                    blocks[at].realloc(&heap, &local, size);
                }
                n if blocks.is_empty() || (n < 6) == growing => {
                    let layout = random.layout();
                    blocks.extend(Block::new(&heap, &local, layout, step as u8));
                }
                _ => blocks.swap_remove(at).free(&heap, &local),
            }
            if step % 1000 == 0 {
                heap.check();
            }
        }
        for block in blocks {
            block.free(&heap, &local);
        }
        unsafe { heap.release(&local) };
        heap.check_empty();
    }
}

#[test]
fn threads_exchange_blocks() {
    for heap in placements(2048) {
        let heap = &*heap;
        let shared: [Mutex<Vec<Block>>; 4] = Default::default();
        std::thread::scope(|s| {
            for t in 0..8u64 {
                let shared = &shared;
                s.spawn(move || {
                    let local = Local::new();
                    let mut random = Random(0xDEAD_BEEF_0001 * (t + 1));
                    let mut mine: Vec<Block> = vec![];
                    for step in 0..60_000 {
                        match random.next() % 8 {
                            0..=2 => {
                                let layout = random.layout();
                                mine.extend(Block::new(heap, &local, layout, step as u8));
                            }
                            3 if !mine.is_empty() => {
                                let (at, size) = (random.next() % mine.len(), random.size());
                                mine[at].realloc(heap, &local, size);
                            }
                            4 if !mine.is_empty() => {
                                let at = random.next() % mine.len();
                                mine.swap_remove(at).free(heap, &local);
                            }
                            5 => {
                                let mut pool = shared[random.next() % 4].lock().unwrap();
                                pool.append(&mut mine);
                            }
                            _ => {
                                let taken = {
                                    let mut pool = shared[random.next() % 4].lock().unwrap();
                                    let keep = pool.len() - pool.len().min(6);
                                    pool.split_off(keep)
                                };
                                for block in taken {
                                    block.free(heap, &local);
                                }
                            }
                        }
                        if step % 20_000 == 0 {
                            unsafe { heap.release(&local) };
                        }
                    }
                    for block in mine {
                        block.free(heap, &local);
                    }
                    unsafe { heap.release(&local) };
                });
            }
        });
        heap.check();
        let local = Local::new();
        for pool in shared {
            for block in pool.into_inner().unwrap() {
                block.free(heap, &local);
            }
        }
        unsafe { heap.release(&local) };
        heap.check_empty();
    }
}

/// What one thread builds and others replace, the others can reuse.
#[test]
fn consumers_reuse_what_a_producer_built() {
    let heap = &*heap(17, 4096);
    let local = Local::new();
    let layout = bytes(700);
    let built: Vec<Block> = (0..60_000)
        .map(|i| Block::new(heap, &local, layout, i as u8).unwrap())
        .collect();
    let growths = heap.memory.growths.load(Relaxed);
    let work = Mutex::new(built);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let local = Local::new();
                let mut done = vec![];
                while let Some(block) = {
                    let next = work.lock().unwrap().pop();
                    next
                } {
                    block.free(heap, &local);
                    done.push(Block::new(heap, &local, layout, 1).unwrap());
                }
                for block in done {
                    block.free(heap, &local);
                }
                unsafe { heap.release(&local) };
            });
        }
    });
    assert!(heap.memory.growths.load(Relaxed) <= growths + 1);
    unsafe { heap.release(&local) };
    heap.check_empty();
}
