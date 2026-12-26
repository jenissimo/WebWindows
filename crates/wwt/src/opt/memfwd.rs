//! Guest memory values reused within a block.
//!
//! x86 code reloads what it just loaded or stored: operands of x87
//! arithmetic read straight from memory again and again, spills read back
//! from the stack. Within a block such a load is given the value already at
//! hand: the earlier load's result, or the stored value. Translated code
//! runs one guest thread at a time and leaves only at block ends, so
//! between the two accesses nothing but this block writes the location,
//! and a load that returns the earlier value is one the guest could have
//! seen. A load that would fault has already faulted at the first access.
//!
//! Addresses are compared as a root plus a constant offset, the root being
//! a temporary or a version of a state register within the block. A store
//! forgets everything it may overlap: other roots, and the same root's
//! overlapping bytes. Atomic accesses, block copies and fills, and
//! code-write barriers forget everything. The CPU struct (`Space::Native`)
//! is separate from guest memory and does not take part.
//!
//! When guest threads run in parallel (`Function::parallel`), another one can
//! write between the two accesses. x86 promises that loads happen in order,
//! so a load that returns an older value than a load before it is one the
//! guest could not have seen: a load from memory forgets what was known of
//! other memory. The stack is left out, as its thread alone uses it. (A
//! program that waits for another thread to fill in a variable on its stack
//! reads it after a branch, in another block.)

use super::simplify::Values;
use super::{reset, state_bit, StateMask};
use crate::ir::*;

const NONE: u32 = u32::MAX;

/// Numbers a value addresses are computed from: a temporary not computed
/// from a constant offset of another address (its own number), or a state
/// register's value between two definitions in a block (numbers from the
/// function's vreg count on).
type Root = u32;

#[derive(Default)]
pub(super) struct Addresses {
    /// Temporaries as root + offset, filled in block order; `NONE` for a
    /// temporary that is its own root.
    of: Vec<(Root, u32)>,
    memory: Memory,
}

/// A value of guest memory.
#[derive(Clone, Copy, Debug)]
struct Known {
    root: Root,
    /// Byte offset from the root, modulo 2^32.
    off: u32,
    size: u8,
    /// Narrow loads only: whether the value was sign-extended.
    signed: bool,
    /// The register holding the value: a full-width value, or for a narrow
    /// store the 32-bit value whose low bytes were stored.
    val: V,
    stored: bool,
    /// On the stack, by an address made from the stack or frame pointer.
    stack: bool,
}

/// Bytes in a line, the unit values are looked up by: as many as the largest
/// value has, so that one touches at most two.
const LINE: u32 = 16;
/// How many values are searched without an index.
const FEW: usize = 32;

/// The values known in the block being visited: most blocks know a few, in a
/// list. But there can be as many as the block has instructions. When there
/// are more than a few, they get an index, and an access only looks at those
/// near its own address.
#[derive(Default)]
struct Memory {
    known: Vec<Known>,
    /// Without an index: state registers that hold a known value.
    holding: StateMask,
    indexed: bool,
    index: Index,
    /// How many values were looked at.
    #[cfg(test)]
    looked_at: usize,
}

/// What a store through another root or a definition makes void is told by
/// when it was found, and dropped later.
#[derive(Default)]
struct Index {
    /// For each value, when it was found, 0 once it is void, and the next one
    /// in its slot, as index + 1.
    links: Vec<(u32, u32)>,
    /// The first value of each slot, as index + 1. A value's root and the
    /// line it starts in select its slot. A power of two of them.
    slots: Vec<u32>,
    /// How many values there can be before the void ones are dropped.
    room: usize,
    /// Counts stores and definitions.
    now: u32,
    /// The root of the last store, when that was, and when the last one
    /// through another root was.
    root: Root,
    stored: u32,
    stored_elsewhere: u32,
    /// When a load last made void what is not on the stack.
    loaded: u32,
    /// When each state register was last defined.
    defined: Vec<u32>,
}

impl Memory {
    fn forget(&mut self) {
        self.known.clear();
        self.holding = 0;
        self.indexed = false;
    }

    /// State register `v` gets another value: those it held are gone.
    #[inline]
    fn define(&mut self, v: V) {
        if self.indexed {
            self.index.now += 1;
            self.index.defined[v as usize] = self.index.now;
        } else if self.holding & state_bit(v) != 0 {
            self.holding &= !state_bit(v);
            self.known.retain(|k| k.val != v);
        }
    }

    #[inline]
    fn find(&mut self, root: Root, off: u32, size: u8) -> Option<&Known> {
        let same = |k: &Known| k.root == root && k.off == off && k.size == size;
        self.looks_at(root, off / LINE);
        if !self.indexed {
            return self.known.iter().rev().find(|k| same(k));
        }
        let mut found = None;
        self.index.retain(&self.known, root, off / LINE, |i, k| {
            if same(k) {
                found = Some(i);
            }
            true
        });
        found.map(|i| &self.known[i])
    }

    /// Forgets what a store may overwrite.
    #[inline]
    fn store(&mut self, root: Root, off: u32, size: u8) {
        let keep = |k: &Known| k.root == root && !overlaps(k.off, k.size, off, size);
        if !self.indexed {
            self.looks_at(root, 0);
            self.known.retain(keep);
            return;
        }
        self.index.store(root);
        // The first line a value that reaches into these bytes can start in.
        let mut line = off.wrapping_sub(LINE - 1) / LINE;
        let last = off.wrapping_add(size as u32 - 1) / LINE;
        loop {
            self.looks_at(root, line);
            let keep = |_, k: &Known| keep(k);
            self.index.retain(&self.known, root, line, keep);
            if line == last {
                break;
            }
            line = (line + 1) % (u32::MAX / LINE + 1);
        }
    }

    /// Another processor may have written what is not on the stack.
    fn load_in_order(&mut self) {
        if self.indexed {
            self.index.now += 1;
            self.index.loaded = self.index.now;
        } else {
            self.known.retain(|k| k.stack);
        }
    }

    /// Counts the values in the slot of `line`, or all without an index.
    fn looks_at(&mut self, _root: Root, _line: u32) {
        #[cfg(test)]
        if !self.indexed {
            self.looked_at += self.known.len();
        } else {
            let mut last = self.index.slots[self.index.slot(_root, _line)];
            while last != 0 {
                self.looked_at += 1;
                last = self.index.links[last as usize - 1].1;
            }
        }
    }

    /// Adds a value that `find` did not find or that was just stored.
    #[inline]
    fn learn(&mut self, k: Known) {
        if self.indexed || self.known.len() == FEW {
            self.learn_many(k);
        } else {
            self.holding |= state_bit(k.val);
            self.known.push(k);
        }
    }

    #[cold]
    fn learn_many(&mut self, k: Known) {
        if !self.indexed {
            self.index.start();
            self.index.add(&self.known);
            self.indexed = true;
        } else if self.known.len() == self.index.room {
            let mut links = self.index.links.iter();
            let index = &self.index;
            self.known
                .retain(|k| index.holds(k, links.next().unwrap().0));
            if self.known.len() < FEW {
                self.indexed = false;
                self.holding = self.known.iter().fold(0, |m, k| m | state_bit(k.val));
                return self.learn(k);
            }
            self.index.start();
            self.index.add(&self.known);
        }
        self.known.push(k);
        self.index.add_last(&k);
    }
}

impl Index {
    fn start(&mut self) {
        self.links.clear();
        self.now = 1;
        self.root = NONE;
        self.stored = 0;
        self.stored_elsewhere = 0;
        self.loaded = 0;
        reset(&mut self.defined, NUM_STATE as usize, 0);
    }

    fn add(&mut self, known: &[Known]) {
        self.room = 2 * known.len();
        reset(&mut self.slots, known.len().next_power_of_two() / 4, 0);
        known.iter().for_each(|k| self.add_last(k));
    }

    /// Adds the value that comes after those it has.
    fn add_last(&mut self, k: &Known) {
        let slot = self.slot(k.root, k.off / LINE);
        self.links.push((self.now, self.slots[slot]));
        self.slots[slot] = self.links.len() as u32;
    }

    /// Something is stored through `root`.
    fn store(&mut self, root: Root) {
        if root != self.root {
            self.root = root;
            self.stored_elsewhere = self.stored;
        }
        self.stored = self.now;
        self.now += 1;
    }

    /// Whether nothing has made `k`, found at `at`, void since.
    fn holds(&self, k: &Known, at: u32) -> bool {
        let overwritten = if k.root == self.root {
            self.stored_elsewhere
        } else {
            self.stored
        };
        at > overwritten
            && (k.stack || at >= self.loaded)
            && self.defined.get(k.val as usize).is_none_or(|&d| at >= d)
    }

    fn slot(&self, root: Root, line: u32) -> usize {
        let hash = (root.wrapping_mul(0x9e37_79b1) ^ line).wrapping_mul(0x85eb_ca6b);
        (hash ^ hash >> 16) as usize & (self.slots.len() - 1)
    }

    /// Drops the values in the slot of `line` that do not hold any more or
    /// that `keep` does not want.
    fn retain(
        &mut self,
        known: &[Known],
        root: Root,
        line: u32,
        mut keep: impl FnMut(usize, &Known) -> bool,
    ) {
        let slot = self.slot(root, line);
        let (mut before, mut last) = (0, self.slots[slot]);
        while last != 0 {
            let i = last as usize - 1;
            let (at, next) = self.links[i];
            if self.holds(&known[i], at) && keep(i, &known[i]) {
                before = last;
            } else {
                self.links[i].0 = 0;
                match before {
                    0 => self.slots[slot] = next,
                    _ => self.links[before as usize - 1].1 = next,
                }
            }
            last = next;
        }
    }
}

fn overlaps(a: u32, asz: u8, b: u32, bsz: u8) -> bool {
    b.wrapping_sub(a) < asz as u32 || a.wrapping_sub(b) < bsz as u32
}

/// Whether a value of type `ty` is exactly `size` bytes of memory, or the
/// 32-bit register of a narrow (1- or 2-byte) access.
fn fits(size: u8, ty: Ty) -> bool {
    matches!(
        (size, ty),
        (1 | 2, Ty::I32) | (4, Ty::I32 | Ty::F32) | (8, Ty::I64 | Ty::F64) | (16, Ty::V128)
    )
}

/// Whether EBP is the frame pointer of `f`: made from the stack pointer, and
/// else only taken back from the stack.
fn has_frame_pointer(f: &Function, values: &Values) -> bool {
    let mut on_stack = vec![false; f.vtypes.len()];
    on_stack[ESP as usize] = true;
    let mut found = false;
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        let Some(d) = inst.dst else { continue };
        let from_stack = match &inst.op {
            Op::Copy(x) => on_stack[*x as usize],
            Op::Bin(BinOp::I32Add | BinOp::I32Sub, x, y) => {
                on_stack[*x as usize] && values.constant(*y).is_some()
            }
            _ => false,
        };
        if d == EBP {
            let restored = matches!(inst.op, Op::Load { addr, mem }
                if mem.space == Space::Trusted && values.constant(addr).is_none());
            if !from_stack && !restored {
                return false;
            }
            found |= from_stack;
        } else if d != ESP {
            on_stack[d as usize] = from_stack;
        }
    }
    found
}

/// Reuses guest loads and stores within each block (see the module docs).
/// Returns how many loads were replaced.
pub(super) fn forward_memory(f: &mut Function, values: &Values, a: &mut Addresses) -> usize {
    // In protected mode a load may be of a device register, which has to see
    // every access.
    if f.mode != Mode::X86 || f.protected {
        return 0;
    }
    let parallel = f.parallel;
    let frame = parallel && has_frame_pointer(f, values);
    let Function { blocks, vtypes, .. } = f;
    let ty = |v: V| vtypes[v as usize];
    let Addresses { of, memory } = a;
    reset(of, vtypes.len(), (NONE, 0));
    // Whether a state register's value is an address on the stack, by its
    // number.
    let mut stack: Vec<bool> = vec![];
    let mut replaced = 0;
    for blk in blocks {
        // The number of each state register's current value, once used.
        let mut current = [NONE; NUM_STATE as usize];
        let first_root = vtypes.len() as Root;
        let resolve = |v: V, of: &[(Root, u32)], current: &mut [Root], stack: &mut Vec<bool>| {
            if v >= NUM_STATE {
                return match of[v as usize] {
                    (NONE, _) => (v, 0),
                    at => at,
                };
            }
            let root = &mut current[v as usize];
            if *root == NONE {
                *root = first_root + stack.len() as Root;
                stack.push(v == ESP || v == EBP && frame);
            }
            (*root, 0)
        };
        let on_stack =
            |root: Root, stack: &[bool]| root >= first_root && stack[(root - first_root) as usize];
        memory.forget();
        for inst in &mut blk.insts {
            let mut learned: Option<Known> = None;
            match &inst.op {
                Op::Bin(op @ (BinOp::I32Add | BinOp::I32Sub), x, y) => {
                    let d = inst.dst.filter(|&d| d >= NUM_STATE);
                    if let (Some(d), Some(c)) = (d, values.constant(*y)) {
                        let (r, o) = resolve(*x, of, &mut current, &mut stack);
                        let o = if *op == BinOp::I32Add {
                            o.wrapping_add(c as u32)
                        } else {
                            o.wrapping_sub(c as u32)
                        };
                        of[d as usize] = (r, o);
                    }
                }
                Op::Load { addr, mem } if mem.space != Space::Native && ty(*addr) == Ty::I32 => {
                    let (addr, mem) = (*addr, *mem);
                    if mem.atomic {
                        memory.forget();
                    } else if let Some(d) = inst.dst {
                        let (r, o) = resolve(addr, of, &mut current, &mut stack);
                        let on_stack = on_stack(r, &stack);
                        let off = o.wrapping_add(mem.offset);
                        let (size, signed) = (mem.size, mem.signed && mem.size < 4);
                        let hit = memory.find(r, off, size);
                        let hit = hit.map(|k| reuse(k, ty(k.val), ty(d), signed));
                        if parallel && !on_stack && !matches!(hit, Some(Some(_))) {
                            memory.load_in_order();
                        }
                        match hit {
                            Some(Some(op)) => {
                                inst.op = op;
                                replaced += 1;
                            }
                            Some(None) => {}
                            None if fits(size, ty(d)) => {
                                learned = Some(Known {
                                    root: r,
                                    off,
                                    size,
                                    signed,
                                    val: d,
                                    stored: false,
                                    stack: on_stack,
                                })
                            }
                            None => {}
                        }
                    }
                }
                Op::Store { addr, val, mem } | Op::StoreIf { addr, val, mem, .. }
                    if mem.space != Space::Native =>
                {
                    let plain = matches!(inst.op, Op::Store { .. });
                    if mem.atomic || ty(*addr) != Ty::I32 {
                        memory.forget();
                    } else {
                        let (r, o) = resolve(*addr, of, &mut current, &mut stack);
                        let off = o.wrapping_add(mem.offset);
                        let size = mem.size;
                        memory.store(r, off, size);
                        if plain && fits(size, ty(*val)) {
                            learned = Some(Known {
                                root: r,
                                off,
                                size,
                                signed: false,
                                val: *val,
                                stored: true,
                                stack: on_stack(r, &stack),
                            });
                        }
                    }
                }
                Op::AtomicRmw { .. }
                | Op::AtomicCmpxchg { .. }
                | Op::MemCopy { .. }
                | Op::MemFill { .. }
                | Op::MemFillPattern { .. }
                | Op::Fence
                | Op::SmcBarrier(_) => memory.forget(),
                _ => {}
            }
            if let Some(d) = inst.dst.filter(|&d| d < NUM_STATE) {
                // Values held in the register are gone; addresses computed
                // from it keep the number of its old value.
                current[d as usize] = NONE;
                memory.define(d);
            }
            if let Some(k) = learned {
                memory.learn(k);
            }
        }
    }
    replaced
}

/// The operation that gives a load of type `ty` the value `k` holds, of type
/// `have`; `None` when they differ in a way not worth bridging.
fn reuse(k: &Known, have: Ty, ty: Ty, signed: bool) -> Option<Op> {
    if k.size < 4 {
        if ty != Ty::I32 || have != Ty::I32 {
            return None;
        }
        if !k.stored {
            // A narrow load extended the same way already.
            return (k.signed == signed).then_some(Op::Copy(k.val));
        }
        // A narrow store keeps the low bytes of a 32-bit value.
        return match (k.size, signed) {
            (1, true) => Some(Op::Un(UnOp::I32Extend8S, k.val)),
            (2, true) => Some(Op::Un(UnOp::I32Extend16S, k.val)),
            _ => None,
        };
    }
    let op = match (have, ty) {
        (a, b) if a == b => Op::Copy(k.val),
        (Ty::I32, Ty::F32) => Op::Un(UnOp::F32ReinterpretI32, k.val),
        (Ty::F32, Ty::I32) => Op::Un(UnOp::I32ReinterpretF32, k.val),
        (Ty::I64, Ty::F64) => Op::Un(UnOp::F64ReinterpretI64, k.val),
        (Ty::F64, Ty::I64) => Op::Un(UnOp::I64ReinterpretF64, k.val),
        _ => return None,
    };
    Some(op)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// eax = [ecx]; `op`; edx = [ecx]: whether the second load is replaced.
    fn forwards_across(op: Op) -> bool {
        forwards(false, op) == 1
    }

    /// How many loads after the first are replaced.
    fn forwards(parallel: bool, op: Op) -> usize {
        let mut f = Function::new(0x1000);
        f.parallel = parallel;
        let load = |dst: V| Inst {
            dst: Some(dst),
            op: Op::Load {
                addr: ECX,
                mem: Mem::guest(4),
            },
            eip: 0x1000,
        };
        let between = Inst {
            dst: matches!(op, Op::Load { .. } | Op::Copy(_)).then_some(EBX),
            op,
            eip: 0x1000,
        };
        f.new_block(0x1000);
        f.blocks[0].insts = vec![load(EAX), between, load(EDX)];
        f.blocks[0].term = Term::Ret(EAX);
        crate::opt::forward_memory(&mut f)
    }

    #[test]
    fn whatever_writes_a_range_or_is_atomic_forces_the_reload() {
        let (dst, val, len, addr) = (EDI, EBX, ESI, EDI);
        let mem = Mem {
            atomic: true,
            ..Mem::guest(4)
        };
        for op in [
            Op::MemCopy { dst, src: EBX, len },
            Op::MemFill { dst, val, len },
            Op::MemFillPattern {
                dst,
                val,
                len,
                size: 4,
            },
            Op::AtomicRmw {
                op: RmwOp::Add,
                addr,
                val,
                mem,
            },
            Op::AtomicCmpxchg {
                addr,
                expected: EBX,
                new: ESI,
                mem,
            },
            Op::Store { addr, val, mem },
            Op::StoreIf {
                cond: ESI,
                addr,
                val,
                mem: Mem::guest(4),
            },
            Op::SmcBarrier(EBX),
            Op::Fence,
        ] {
            assert!(!forwards_across(op.clone()), "{op:?}");
        }
        assert!(forwards_across(Op::Store {
            addr: CPU,
            val,
            mem: Mem::native(4, 0),
        }));
    }

    /// A sequence number read before and after what it protects is one that
    /// another processor may have changed in between.
    #[test]
    fn loads_stay_in_order_when_threads_run_in_parallel() {
        let load = |addr: V| {
            let space = if addr == ESP {
                Space::Trusted
            } else {
                Space::Guest
            };
            let mem = Mem {
                space,
                ..Mem::guest(4)
            };
            Op::Load { addr, mem }
        };
        assert_eq!(forwards(false, load(ESI)), 1);
        assert_eq!(forwards(true, load(ESI)), 0);
        // The stack belongs to the thread, and what is not a load does not matter.
        assert_eq!(forwards(true, load(ESP)), 1);
        assert_eq!(forwards(true, Op::Copy(ESI)), 1);
        // The same value again is no older than itself.
        assert_eq!(forwards(true, load(ECX)), 2);
    }

    /// `f`: [`frame` - 4]; [esi]; [`frame` - 4]
    fn stack_loads(prologue: &[(V, Op)]) -> usize {
        let mut f = Function::new(0x1000);
        f.parallel = true;
        f.new_block(0x1000);
        let trusted = Mem {
            space: Space::Trusted,
            ..Mem::guest(4)
        };
        let load = |addr, mem| Op::Load { addr, mem };
        let body = [
            (EAX, load(EBP, trusted)),
            (EBX, load(ESI, Mem::guest(4))),
            (EDX, load(EBP, trusted)),
        ];
        f.blocks[0].insts = prologue
            .iter()
            .cloned()
            .chain(body)
            .map(|(dst, op)| Inst {
                dst: Some(dst),
                op,
                eip: 0x1000,
            })
            .collect();
        f.blocks[0].term = Term::Ret(EAX);
        crate::opt::forward_memory(&mut f)
    }

    #[test]
    fn ebp_is_the_stack_only_as_a_frame_pointer() {
        let trusted = Mem {
            space: Space::Trusted,
            ..Mem::guest(4)
        };
        let from_stack = Op::Load {
            addr: ESP,
            mem: trusted,
        };
        let from_heap = Op::Load {
            addr: ECX,
            mem: Mem::guest(4),
        };
        assert_eq!(stack_loads(&[(EBP, Op::Copy(ESP))]), 1);
        assert_eq!(stack_loads(&[]), 0);
        assert_eq!(stack_loads(&[(EBP, from_stack.clone())]), 0);
        assert_eq!(stack_loads(&[(EBP, Op::Copy(ECX))]), 0);
        assert_eq!(stack_loads(&[(EBP, from_stack), (EBP, Op::Copy(ESP))]), 1);
        assert_eq!(stack_loads(&[(EBP, from_heap), (EBP, Op::Copy(ESP))]), 0);
    }

    #[test]
    fn ranges_overlap_modulo_the_address_space() {
        assert!(overlaps(0xffff_fffe, 4, 0, 1));
        assert!(overlaps(0, 1, 0xffff_fffe, 4));
        assert!(overlaps(4, 4, 0, 8));
        assert!(!overlaps(0, 4, 4, 4));
        assert!(!overlaps(0xffff_fffc, 4, 0, 4));
    }

    /// What `Memory` stands for: a list, searched for everything.
    #[derive(Default)]
    struct List(Vec<Known>);

    impl List {
        fn find(&self, root: Root, off: u32, size: u8) -> Option<V> {
            let same = |k: &&Known| (k.root, k.off, k.size) == (root, off, size);
            self.0.iter().find(same).map(|k| k.val)
        }

        fn store(&mut self, root: Root, off: u32, size: u8) {
            self.0
                .retain(|k| k.root == root && !overlaps(k.off, k.size, off, size));
        }
    }

    #[test]
    fn the_index_knows_what_a_list_would() {
        let mut seed = 1u32;
        let mut random = |n: u32| {
            seed = seed.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            (seed >> 8) % n
        };
        let (mut memory, mut list) = (Memory::default(), List::default());
        let (mut found, mut indexed) = (0, 0);
        for step in 0..200_000 {
            // Some stretches have many values of one root and few stores
            // through others.
            let calm = step / 1000 % 2 == 0;
            let root = 100
                + if random(if calm { 500 } else { 4 }) == 0 {
                    random(3)
                } else {
                    0
                };
            let off = random(2000).wrapping_sub(20);
            let size = 1 << random(5);
            let val = if random(4) == 0 {
                random(NUM_STATE)
            } else {
                200
            };
            match random(if calm { 2000 } else { 200 }) {
                0 => {
                    memory.forget();
                    list.0.clear();
                    continue;
                }
                6..=10 => {
                    memory.load_in_order();
                    list.0.retain(|k| k.stack);
                    continue;
                }
                1..=5 => {
                    memory.define(val % NUM_STATE);
                    list.0.retain(|k| k.val != val % NUM_STATE);
                    continue;
                }
                kind => {
                    let known = memory.find(root, off, size).map(|k| k.val);
                    assert_eq!(known, list.find(root, off, size), "step {step}");
                    found += known.is_some() as u32;
                    indexed += memory.indexed as u32;
                    if kind % 2 == 0 {
                        memory.store(root, off, size);
                        list.store(root, off, size);
                    } else if known.is_some() {
                        continue;
                    }
                }
            }
            let k = Known {
                root,
                off,
                size,
                signed: false,
                val,
                stored: true,
                stack: root == 100,
            };
            memory.learn(k);
            list.0.push(k);
        }
        assert!(found > 1000 && indexed > 10_000 && indexed < 190_000);
    }

    /// `mov [ebx + 4 * i], eax` and as many loads from there.
    #[test]
    fn the_work_grows_with_the_block() {
        let looked_at = |stores: u32| {
            let mut f = Function::new(0x1000);
            f.new_block(0x1000);
            for i in 0..2 * stores {
                let mem = Mem {
                    offset: 4 * (i % stores),
                    ..Mem::guest(4)
                };
                let (addr, val) = (EBX, EAX);
                let (dst, op) = if i < stores {
                    (None, Op::Store { addr, val, mem })
                } else {
                    (Some(f.new_vreg(Ty::I32)), Op::Load { addr, mem })
                };
                f.blocks[0].insts.push(Inst { dst, op, eip: 0 });
            }
            let mut a = Addresses::default();
            let mut values = Values::default();
            values.collect(&f);
            let replaced = forward_memory(&mut f, &values, &mut a);
            assert_eq!(replaced, stores as usize);
            a.memory.looked_at
        };
        let (once, twice) = (looked_at(50_000), looked_at(100_000));
        assert!(once < 2_000_000, "{once}");
        assert!(twice < 2 * once + once / 10, "{once}, then {twice}");
    }
}
