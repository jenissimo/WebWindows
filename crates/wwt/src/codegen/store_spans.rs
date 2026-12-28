//! For a block that records its code writes: which bytes each store looks up
//! in the store map. The first of the stores at constant distances from each
//! other (a call's arguments, a structure's fields, a matrix) does it for all
//! of them. The host, which takes the marks back when it looks at the pages,
//! runs within a block only for a fault, and the block then does not go on.
//!
//! With other processors the last of the stores does it, once all are made.
//! The host has to look at all code the guest can write after a fault then.
//! What tells another processor that the code is ready can be a `lock`ed
//! operation: none shares a lookup with one, or across one.

use super::registers::Vreg;
use crate::ir::*;

/// How many bytes one lookup covers: no more than a page, so that they touch
/// at most the next one.
const RECORD_SPAN: i32 = 0x1000;

/// Stores that share a lookup.
struct Group {
    /// The store that does the lookup.
    by: usize,
    /// The address of the first: a distance from the root (see `Known`).
    at: u32,
    /// What the lookup covers, relative to that address.
    lo: i32,
    hi: i32,
    /// The root's next group, as index + 1.
    next: u32,
}

/// What is known of a register in the block being read: as a root, which
/// other registers and stores are at constant distances from, and as such a
/// register.
#[derive(Clone, Copy)]
struct Known {
    /// The block it is about (see `StoreSpans::block`).
    block: u32,
    /// When the register got a value that is not a sum of its old one:
    /// distances from it found earlier are void.
    since: u32,
    /// How far it has moved from the value it had then. Distances are from
    /// that value, so that a move does not change them.
    moved: u32,
    /// The groups of stores around it since then, in the order of their
    /// first stores.
    first_group: u32,
    last_group: u32,
    /// The register is at distance `off` from `root`, as found at `at`.
    /// `NO_ROOT`: from none.
    root: V,
    off: u32,
    at: u32,
}

const NO_ROOT: V = V::MAX;

const NOTHING: Known = Known {
    block: 0,
    since: 0,
    moved: 0,
    first_group: 0,
    last_group: 0,
    root: NO_ROOT,
    off: 0,
    at: 0,
};

/// Reads one block after the other. A block can have as many groups and sums
/// as it has instructions, so they are only found through their root.
#[derive(Default)]
pub struct StoreSpans {
    /// The bytes each instruction looks up, relative to its own address.
    spans: Vec<Option<(i32, i32)>>,
    groups: Vec<Group>,
    known: Vec<Known>,
    /// Counts blocks and, within one, definitions.
    block: u32,
    now: u32,
    /// How many groups were looked at.
    #[cfg(test)]
    looked_at: usize,
}

impl StoreSpans {
    /// What instruction `k` of the block read last looks up, if it does.
    pub fn of(&self, k: usize) -> Option<(i32, i32)> {
        self.spans[k]
    }

    /// `last`: the last of the stores that share a lookup does it.
    pub fn read(&mut self, blk: &Block, vregs: &[Vreg], last: bool) {
        self.spans.clear();
        self.spans.resize(blk.insts.len(), None);
        self.groups.clear();
        self.block += 1;
        self.now = 0;
        if self.known.len() < vregs.len() {
            self.known.resize(vregs.len(), NOTHING);
        }
        let const_of = |v: V| vregs[v as usize].value;
        for (k, inst) in blk.insts.iter().enumerate() {
            let publishes = last
                && matches!(
                    inst.op,
                    Op::AtomicRmw { .. } | Op::AtomicCmpxchg { .. } | Op::Fence
                );
            if publishes {
                self.block += 1;
            }
            match &inst.op {
                Op::Store { addr, mem, .. }
                | Op::AtomicRmw { addr, mem, .. }
                | Op::AtomicCmpxchg { addr, mem, .. }
                    if mem.space != Space::Native =>
                {
                    self.store(k, *addr, mem, last);
                }
                // It may not happen, so no other store can rely on it.
                Op::StoreIf { mem, .. } => self.spans[k] = Some((0, mem.size as i32 - 1)),
                _ => {}
            }
            if publishes {
                self.block += 1;
            }
            let Some(d) = inst.dst else { continue };
            let sum = match inst.op {
                Op::Copy(x) => Some((x, 0)),
                Op::Bin(BinOp::I32Add, x, y) => match (const_of(x), const_of(y)) {
                    (_, Some(c)) => Some((x, c)),
                    (Some(c), _) => Some((y, c)),
                    _ => None,
                },
                Op::Bin(BinOp::I32Sub, x, y) => const_of(y).map(|c| (x, c.wrapping_neg())),
                _ => None,
            };
            self.define(d, sum);
        }
    }

    fn known(&mut self, v: V) -> &mut Known {
        let known = &mut self.known[v as usize];
        if known.block != self.block {
            *known = Known {
                block: self.block,
                ..NOTHING
            };
        }
        known
    }

    /// The root `v` is at a constant distance from, and that distance.
    fn resolve(&mut self, v: V) -> (V, u32) {
        let Known {
            root,
            off,
            at,
            moved,
            ..
        } = *self.known(v);
        if root != NO_ROOT && at >= self.known(root).since {
            (root, off)
        } else {
            (v, moved)
        }
    }

    fn store(&mut self, k: usize, addr: V, mem: &Mem, last_does_it: bool) {
        let (root, off) = self.resolve(addr);
        let at = off.wrapping_add(mem.offset);
        let last = mem.size as i32 - 1;
        let mut next = self.known(root).first_group;
        while next != 0 {
            #[cfg(test)]
            {
                self.looked_at += 1;
            }
            let g = &mut self.groups[next as usize - 1];
            next = g.next;
            let from = at.wrapping_sub(g.at) as i32;
            if from.unsigned_abs() >= RECORD_SPAN as u32 {
                continue;
            }
            let (lo, hi) = (g.lo.min(from), g.hi.max(from + last));
            if hi - lo < RECORD_SPAN {
                (g.lo, g.hi) = (lo, hi);
                if last_does_it {
                    self.spans[g.by] = None;
                    g.by = k;
                    self.spans[k] = Some((lo - from, hi - from));
                } else {
                    self.spans[g.by] = Some((lo, hi));
                }
                return;
            }
        }
        self.spans[k] = Some((0, last));
        self.groups.push(Group {
            by: k,
            at,
            lo: 0,
            hi: last,
            next: 0,
        });
        let new = self.groups.len() as u32;
        let known = self.known(root);
        match std::mem::replace(&mut known.last_group, new) {
            0 => known.first_group = new,
            before => self.groups[before as usize - 1].next = new,
        }
    }

    /// Register `d` gets a value: a register plus a constant, or anything.
    fn define(&mut self, d: V, sum: Option<(V, u32)>) {
        let sum = sum.map(|(v, c)| {
            let (root, off) = self.resolve(v);
            (root, off.wrapping_add(c))
        });
        match sum {
            // The root itself moved (a push).
            Some((root, off)) if root == d => {
                let known = self.known(d);
                known.moved = off;
                known.root = NO_ROOT;
            }
            _ => {
                self.now += 1;
                let (root, off) = sum.unwrap_or((NO_ROOT, 0));
                self.known[d as usize] = Known {
                    block: self.block,
                    since: self.now,
                    root,
                    off,
                    at: self.now,
                    ..NOTHING
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Registers, WriteBacks};
    use super::*;

    fn read(f: &Function, last: bool) -> StoreSpans {
        let mut regs = Registers::default();
        regs.read(f);
        let write_backs = WriteBacks {
            last: |_| 0,
            checks: false,
        };
        regs.assign(f, &[], write_backs);
        let mut spans = StoreSpans::default();
        spans.read(&f.blocks[0], &regs.vregs, last);
        spans
    }

    fn push(f: &mut Function, dst: Option<V>, op: Op) {
        let eip = f.entry;
        f.blocks[0].insts.push(Inst { dst, op, eip });
    }

    fn constant(f: &mut Function, c: u32) -> V {
        let v = f.new_vreg(Ty::I32);
        push(f, Some(v), Op::Const(c.into()));
        v
    }

    fn store(f: &mut Function, addr: V, offset: u32) {
        let mem = Mem {
            offset,
            ..Mem::guest(4)
        };
        push(
            f,
            None,
            Op::Store {
                addr,
                val: EAX,
                mem,
            },
        );
    }

    #[test]
    fn stores_around_a_moving_register_share_a_lookup_until_it_is_replaced() {
        let mut f = Function::new(0x1000);
        f.new_block(0x1000);
        let four = constant(&mut f, 4);
        store(&mut f, ESP, 8);
        push(&mut f, Some(ESP), Op::Bin(BinOp::I32Sub, ESP, four));
        store(&mut f, ESP, 0);
        push(&mut f, Some(ECX), Op::Copy(ESP));
        push(&mut f, Some(ESP), Op::Bin(BinOp::I32Add, ESP, four));
        store(&mut f, ECX, 4);
        push(&mut f, Some(ESP), Op::Copy(EDX));
        store(&mut f, ESP, 8);
        let spans = read(&f, false).spans;
        assert_eq!(spans[1], Some((-12, 3)));
        assert_eq!(spans[8], Some((0, 3)));
        assert_eq!(spans.iter().flatten().count(), 2);
        // The same bytes, seen from the last store of the three.
        let spans = read(&f, true).spans;
        assert_eq!(spans[6], Some((-4, 11)));
        assert_eq!(spans[8], Some((0, 3)));
        assert_eq!(spans.iter().flatten().count(), 2);
    }

    #[test]
    fn a_locked_operation_shares_no_lookup_when_threads_run_in_parallel() {
        let mut f = Function::new(0x1000);
        f.new_block(0x1000);
        store(&mut f, ECX, 0);
        let (addr, val, mem) = (ECX, EAX, Mem::guest(4));
        let op = RmwOp::Xchg;
        push(&mut f, Some(EAX), Op::AtomicRmw { op, addr, val, mem });
        store(&mut f, ECX, 4);
        assert_eq!(read(&f, false).spans, [Some((0, 7)), None, None]);
        assert_eq!(read(&f, true).spans, [Some((0, 3)); 3]);
    }

    /// Code that sets up static data: every address is a root of its own.
    #[test]
    fn the_work_grows_with_the_block() {
        let looked_at = |stores: u32| {
            let mut f = Function::new(0x1000);
            f.new_block(0x1000);
            for i in 0..stores {
                let addr = constant(&mut f, 0x40_0000 + 4 * i);
                store(&mut f, addr, 0);
                store(&mut f, addr, 4);
            }
            read(&f, false).looked_at
        };
        assert_eq!(looked_at(100_000), 100_000);
        assert_eq!(looked_at(200_000), 200_000);
    }
}
