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
    known: Vec<Known>,
}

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

/// Reuses guest loads and stores within each block (see the module docs).
/// Returns how many loads were replaced.
pub(super) fn forward_memory(f: &mut Function, values: &Values, a: &mut Addresses) -> usize {
    if f.mode != Mode::X86 {
        return 0;
    }
    let Function { blocks, vtypes, .. } = f;
    let ty = |v: V| vtypes[v as usize];
    let Addresses { of, known } = a;
    reset(of, vtypes.len(), (NONE, 0));
    let mut roots = vtypes.len() as Root;
    let mut replaced = 0;
    for blk in blocks {
        // The number of each state register's current value, once used.
        let mut current = [NONE; NUM_STATE as usize];
        let mut resolve = |v: V, of: &[(Root, u32)], current: &mut [Root]| -> (Root, u32) {
            if v >= NUM_STATE {
                return match of[v as usize] {
                    (NONE, _) => (v, 0),
                    at => at,
                };
            }
            let root = &mut current[v as usize];
            if *root == NONE {
                *root = roots;
                roots += 1;
            }
            (*root, 0)
        };
        known.clear();
        // State registers that hold a known value.
        let mut holding: StateMask = 0;
        for inst in &mut blk.insts {
            let mut learned: Option<Known> = None;
            match &inst.op {
                Op::Bin(op @ (BinOp::I32Add | BinOp::I32Sub), x, y) => {
                    let d = inst.dst.filter(|&d| d >= NUM_STATE);
                    if let (Some(d), Some(c)) = (d, values.constant(*y)) {
                        let (r, o) = resolve(*x, of, &mut current);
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
                        known.clear();
                    } else if let Some(d) = inst.dst {
                        let (r, o) = resolve(addr, of, &mut current);
                        let off = o.wrapping_add(mem.offset);
                        let (size, signed) = (mem.size, mem.signed && mem.size < 4);
                        let hit = known
                            .iter()
                            .rev()
                            .find(|k| k.root == r && k.off == off && k.size == size);
                        match hit.map(|k| reuse(k, ty(k.val), ty(d), signed)) {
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
                        known.clear();
                    } else {
                        let (r, o) = resolve(*addr, of, &mut current);
                        let off = o.wrapping_add(mem.offset);
                        let size = mem.size;
                        known.retain(|k| k.root == r && !overlaps(k.off, k.size, off, size));
                        if plain && fits(size, ty(*val)) {
                            learned = Some(Known {
                                root: r,
                                off,
                                size,
                                signed: false,
                                val: *val,
                                stored: true,
                            });
                        }
                    }
                }
                Op::AtomicRmw { .. }
                | Op::AtomicCmpxchg { .. }
                | Op::MemCopy { .. }
                | Op::MemFill { .. }
                | Op::MemFillPattern { .. }
                | Op::SmcBarrier(_) => known.clear(),
                _ => {}
            }
            if let Some(d) = inst.dst.filter(|&d| d < NUM_STATE) {
                // Values held in the register are gone; addresses computed
                // from it keep the number of its old value.
                current[d as usize] = NONE;
                if holding & state_bit(d) != 0 {
                    holding &= !state_bit(d);
                    known.retain(|k| k.val != d);
                }
            }
            if let Some(k) = learned {
                holding |= state_bit(k.val);
                known.push(k);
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
    use super::overlaps;
    use crate::ir::*;

    /// eax = [ecx]; `op`; edx = [ecx]: whether the second load is replaced.
    fn forwards_across(op: Op) -> bool {
        let mut f = Function::new(0x1000);
        let load = |dst: V| Inst {
            dst: Some(dst),
            op: Op::Load {
                addr: ECX,
                mem: Mem::guest(4),
            },
            eip: 0x1000,
        };
        let between = Inst {
            dst: None,
            op,
            eip: 0x1000,
        };
        f.new_block(0x1000);
        f.blocks[0].insts = vec![load(EAX), between, load(EDX)];
        f.blocks[0].term = Term::Ret(EAX);
        crate::opt::forward_memory(&mut f) == 1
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
        ] {
            assert!(!forwards_across(op.clone()), "{op:?}");
        }
        assert!(forwards_across(Op::Store {
            addr: CPU,
            val,
            mem: Mem::native(4, 0),
        }));
    }

    #[test]
    fn ranges_overlap_modulo_the_address_space() {
        assert!(overlaps(0xffff_fffe, 4, 0, 1));
        assert!(overlaps(0, 1, 0xffff_fffe, 4));
        assert!(overlaps(4, 4, 0, 8));
        assert!(!overlaps(0, 4, 4, 4));
        assert!(!overlaps(0xffff_fffc, 4, 0, 4));
    }
}
