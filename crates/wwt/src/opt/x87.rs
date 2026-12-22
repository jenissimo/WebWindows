//! x87 registers live in the CPU struct, addressed through the stack top
//! (`lift::fpu`): each instruction loads its operands from there and stores
//! its result back, and pushes and pops rewrite the tag word. Within a block
//! the stack top is the block's starting top plus a known amount, so
//! accesses to the same register are known for what they are.

use super::simplify::Values;
use crate::abi::cpu;
use crate::ir::*;

/// Where a value stands relative to the x87 stack top at the start of the
/// block, `B` (0..=7).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum TopRel {
    /// `(B + k) & 7`
    Top(i32),
    /// `B + k`, not yet masked
    Raw(i32),
    /// `((B + k) & 7) << 3`, the offset of st(k) in the register file
    Off(i32),
    /// The CPU struct pointer plus `Off(k)`: st(k)'s address
    Slot(i32),
}

/// The `TopRel` of each vreg, with the number of the block it is for.
#[derive(Default)]
pub(super) struct TopTable {
    block: u32,
    rel: Vec<(u32, TopRel)>,
}

/// Follows values relative to the block's starting stack top through a block,
/// one instruction at a time (`step` after the instruction's operands were read).
pub(super) struct TopTrack<'c> {
    table: &'c mut TopTable,
    top: Option<TopRel>,
    values: &'c Values,
}

/// Temporary `v`'s constant value as an i32.
pub(super) fn i32_const(values: &Values, v: V) -> Option<i32> {
    values.constant(v).map(|c| c as i32)
}

impl<'c> TopTrack<'c> {
    /// Starts a block of a function with `vregs` vregs.
    pub fn new(table: &'c mut TopTable, vregs: usize, values: &'c Values) -> Self {
        table.block += 1;
        if table.rel.len() < vregs {
            table.rel.resize(vregs, (0, TopRel::Top(0)));
        }
        TopTrack {
            table,
            top: Some(TopRel::Top(0)),
            values,
        }
    }

    pub fn get(&self, v: V) -> Option<TopRel> {
        if v == FPU_TOP {
            return self.top;
        }
        let (block, rel) = self.table.rel[v as usize];
        (block == self.table.block).then_some(rel)
    }

    pub fn step(&mut self, inst: &Inst) {
        let r = match &inst.op {
            Op::Copy(a) => self.get(*a),
            Op::Bin(op, a, bv) => {
                let c = || i32_const(self.values, *bv);
                match (op, self.get(*a)) {
                    (BinOp::I32Add, Some(TopRel::Top(k) | TopRel::Raw(k))) => {
                        c().map(|n| TopRel::Raw(k + n))
                    }
                    (BinOp::I32Sub, Some(TopRel::Top(k) | TopRel::Raw(k))) => {
                        c().map(|n| TopRel::Raw(k - n))
                    }
                    (BinOp::I32And, Some(TopRel::Top(k) | TopRel::Raw(k))) => {
                        (c() == Some(7)).then_some(TopRel::Top(k))
                    }
                    (BinOp::I32Shl, Some(TopRel::Top(k))) => {
                        (c() == Some(3)).then_some(TopRel::Off(k))
                    }
                    (BinOp::I32Add | BinOp::I64Add, _) if *a == CPU => match self.get(*bv) {
                        Some(TopRel::Off(k)) => Some(TopRel::Slot(k)),
                        _ => None,
                    },
                    (BinOp::I32Add | BinOp::I64Add, Some(TopRel::Off(k))) if *bv == CPU => {
                        Some(TopRel::Slot(k))
                    }
                    _ => None,
                }
            }
            Op::Un(UnOp::I64ExtendI32U, a) => self.get(*a).filter(|r| matches!(r, TopRel::Off(_))),
            _ => None,
        };
        match inst.dst {
            Some(FPU_TOP) => {
                self.top = match inst.op {
                    Op::Copy(_) => r.filter(|r| matches!(r, TopRel::Top(_))),
                    _ => None,
                }
            }
            Some(d) => {
                if let Some(r) = r {
                    self.table.rel[d as usize] = (self.table.block, r);
                }
            }
            None => {}
        }
    }
}

/// A load of a register the block already loaded or stored becomes a copy of
/// that value, and a store that a later store to the same register replaces,
/// with nothing in between that reads it or can fault (so a fault still sees
/// every register as the instructions before it left them), is removed. The
/// exact-integer shadow beside each register (`FPU_I64`, addressed through
/// the stack top like the registers) likewise.
pub(super) fn forward_x87(f: &mut Function, values: &Values, table: &mut TopTable) {
    for b in 0..f.blocks.len() {
        // Registers are known by their address, an offset into the CPU struct.
        let known = f.blocks[b].insts.iter().any(|i| {
            matches!(i.op, Op::Bin(BinOp::I32Add | BinOp::I64Add, x, y) if x == CPU || y == CPU)
        });
        if known {
            forward_block(f, b, TopTrack::new(table, f.vtypes.len(), values));
        }
    }
}

fn forward_block(f: &mut Function, b: usize, mut track: TopTrack) {
    const ST_END: u32 = cpu::FPU_ST + 64;
    const I64_END: u32 = cpu::FPU_I64 + 64;
    // Register file slots 0..8 (st(k) for k mod 8) and the exact-integer
    // shadows 8..16 beside them.
    const SHADOW: usize = 8;
    const SLOTS: usize = 16;
    // The value each slot holds (as of the last load or store of it) and the
    // last store to it that nothing has read or depended on since.
    let mut known: [Option<V>; SLOTS] = [None; SLOTS];
    let mut pending: [Option<usize>; SLOTS] = [None; SLOTS];
    let mut dead = vec![];
    for i in 0..f.blocks[b].insts.len() {
        let inst = &f.blocks[b].insts[i];
        // The slot a native access touches: Some(Some(s)) a known slot,
        // Some(None) somewhere in the x87 area, None elsewhere.
        let slot_of = |addr: V, mem: &Mem, track: &TopTrack| -> Option<Option<usize>> {
            if mem.space != Space::Native {
                return None;
            }
            if let Some(TopRel::Slot(k)) = track.get(addr) {
                let k = k.rem_euclid(8) as usize;
                return Some(match (mem.offset, mem.size) {
                    (cpu::FPU_ST, 8) => Some(k),
                    (cpu::FPU_I64, 8) => Some(SHADOW + k),
                    _ => None,
                });
            }
            if addr != CPU {
                return Some(None);
            }
            let (lo, hi) = (mem.offset, mem.offset + mem.size as u32);
            let overlaps = |a: u32, b: u32| lo < b && a < hi;
            (overlaps(cpu::FPU_ST, ST_END) || overlaps(cpu::FPU_I64, I64_END)).then_some(None)
        };
        let mut replace = None;
        match &inst.op {
            Op::Load { addr, mem } => match slot_of(*addr, mem, &track) {
                Some(Some(s)) => {
                    match known[s] {
                        Some(v) => replace = Some(Op::Copy(v)),
                        None => known[s] = inst.dst,
                    }
                    pending[s] = None;
                }
                Some(None) => {
                    known = [None; SLOTS];
                    pending = [None; SLOTS];
                }
                None => {}
            },
            Op::Store { addr, val, mem } => match slot_of(*addr, mem, &track) {
                Some(Some(s)) => {
                    dead.extend(pending[s]);
                    pending[s] = Some(i);
                    known[s] = Some(*val);
                }
                Some(None) => {
                    known = [None; SLOTS];
                    pending = [None; SLOTS];
                }
                None => {}
            },
            // Helpers may read or write the CPU struct.
            Op::CallHelper(..) => {
                known = [None; SLOTS];
                pending = [None; SLOTS];
            }
            _ => {}
        }
        if f.faults_precisely(&inst.op) || matches!(&inst.op, Op::Bin(op, ..) if op.can_trap()) {
            pending = [None; SLOTS];
        }
        track.step(inst);
        if let Some(op) = replace {
            f.blocks[b].insts[i].op = op;
        }
    }
    if !dead.is_empty() {
        dead.sort_unstable();
        let mut dead = dead.into_iter().peekable();
        let mut i = 0;
        f.blocks[b].insts.retain(|_| {
            i += 1;
            dead.next_if_eq(&(i - 1)).is_none()
        });
    }
}
