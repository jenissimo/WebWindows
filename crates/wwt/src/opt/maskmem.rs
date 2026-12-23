//! Keeps the x87 tag word and exact-integer mask in memory.
//!
//! As state registers they are written back before each call and read again
//! after it, and stay live through code that never touches the x87 stack: an
//! interpreter's loop with a few floating-point cases pays for them at every
//! call. Here a block reads a mask when it first needs it and stores each
//! change; what the block knows of the masks still needs no memory.
//!
//! Code generation does this rather than the optimizer: a body inlined
//! afterwards would keep the masks in registers.

use super::operands::{change_reads, change_term_reads, reads};
use crate::ir::*;

const MASKS: [V; 2] = [FPU_TAG, FPU_I64_VALID];

fn mask(v: V) -> Option<usize> {
    MASKS.iter().position(|&m| m == v)
}

/// Whether `f` makes calls and uses the x87 stack.
pub(crate) fn applies(f: &Function) -> bool {
    let calls = |b: &Block| matches!(b.term, Term::Call { .. });
    let x87 = |i: &Inst| reads(&i.op, &mut [0; 3]).contains(&FPU_TOP);
    f.blocks.iter().any(calls) && f.blocks.iter().flat_map(|b| &b.insts).any(x87)
}

pub(crate) fn masks_to_memory(f: &mut Function) {
    let mem = MASKS.map(|m| {
        let (offset, _) = f.state_home(m).expect("a state register");
        Mem::native(state_home_size(m, f.mode) as u8, offset)
    });
    for b in 0..f.blocks.len() {
        let mut known: [Option<V>; 2] = [None; 2];
        let mut out = Vec::with_capacity(f.blocks[b].insts.len());
        let mut term = std::mem::replace(&mut f.blocks[b].term, Term::None);
        let read = |v: &mut V,
                    known: &mut [Option<V>; 2],
                    out: &mut Vec<Inst>,
                    vtypes: &mut Vec<Ty>,
                    eip| {
            let Some(m) = mask(*v) else { return };
            *v = *known[m].get_or_insert_with(|| {
                vtypes.push(Ty::I32);
                let t = vtypes.len() as V - 1;
                out.push(Inst {
                    dst: Some(t),
                    op: Op::Load {
                        addr: CPU,
                        mem: mem[m],
                    },
                    eip,
                });
                t
            });
        };
        for mut inst in std::mem::take(&mut f.blocks[b].insts) {
            let eip = inst.eip;
            change_reads(&mut inst.op, |v| {
                read(v, &mut known, &mut out, &mut f.vtypes, eip)
            });
            let Some(m) = inst.dst.and_then(mask) else {
                out.push(inst);
                continue;
            };
            f.vtypes.push(Ty::I32);
            let t = f.vtypes.len() as V - 1;
            inst.dst = Some(t);
            out.push(inst);
            out.push(Inst {
                dst: None,
                op: Op::Store {
                    addr: CPU,
                    val: t,
                    mem: mem[m],
                },
                eip,
            });
            known[m] = Some(t);
        }
        let eip = out.last().map_or(f.blocks[b].addr, |i| i.eip);
        change_term_reads(&mut term, |v| {
            read(v, &mut known, &mut out, &mut f.vtypes, eip)
        });
        f.blocks[b].insts = out;
        f.blocks[b].term = term;
    }
}
