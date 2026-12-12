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

use std::collections::HashMap;

use crate::ir::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Root {
    /// A temporary not computed from a constant offset of another address.
    Temp(V),
    /// A state register's value between two definitions in a block.
    State { v: V, block: BlockId, version: u32 },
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
pub fn forward_memory(f: &mut Function) -> usize {
    if f.mode != Mode::X86 {
        return 0;
    }
    let mut consts: HashMap<V, u32> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let (Some(d), Op::Const(c)) = (inst.dst, &inst.op) {
                if d >= NUM_STATE && f.ty(d) == Ty::I32 {
                    consts.insert(d, *c as u32);
                }
            }
        }
    }
    // Temporaries as root + offset, filled in block order.
    let mut addr_of: HashMap<V, (Root, u32)> = HashMap::new();
    let mut replaced = 0;
    for bi in 0..f.blocks.len() {
        let mut version = [0u32; NUM_STATE as usize];
        let mut known: Vec<Known> = vec![];
        let insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut out = Vec::with_capacity(insts.len());
        let resolve = |v: V, addr_of: &HashMap<V, (Root, u32)>, version: &[u32]| -> (Root, u32) {
            if v < NUM_STATE {
                (
                    Root::State {
                        v,
                        block: bi as BlockId,
                        version: version[v as usize],
                    },
                    0,
                )
            } else {
                addr_of.get(&v).copied().unwrap_or((Root::Temp(v), 0))
            }
        };
        for mut inst in insts {
            let mut learned: Option<Known> = None;
            match &inst.op {
                Op::Bin(op @ (BinOp::I32Add | BinOp::I32Sub), x, y) => {
                    if let (Some(d), Some(&c)) = (inst.dst, consts.get(y)) {
                        if d >= NUM_STATE {
                            let (r, o) = resolve(*x, &addr_of, &version);
                            let o = if *op == BinOp::I32Add {
                                o.wrapping_add(c)
                            } else {
                                o.wrapping_sub(c)
                            };
                            addr_of.insert(d, (r, o));
                        }
                    }
                }
                Op::Load { addr, mem } if mem.space != Space::Native && f.ty(*addr) == Ty::I32 => {
                    let (addr, mem) = (*addr, *mem);
                    if mem.atomic {
                        known.clear();
                    } else if let Some(d) = inst.dst {
                        let (r, o) = resolve(addr, &addr_of, &version);
                        let off = o.wrapping_add(mem.offset);
                        let (size, signed) = (mem.size, mem.signed && mem.size < 4);
                        let ty = f.ty(d);
                        let hit = known
                            .iter()
                            .rev()
                            .find(|k| k.root == r && k.off == off && k.size == size)
                            .copied();
                        match hit.and_then(|k| reuse(f, k, ty, signed)) {
                            Some(op) => {
                                inst.op = op;
                                replaced += 1;
                            }
                            None if fits(size, ty) && hit.is_none() => {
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
                    if mem.atomic || f.ty(*addr) != Ty::I32 {
                        known.clear();
                    } else {
                        let (r, o) = resolve(*addr, &addr_of, &version);
                        let off = o.wrapping_add(mem.offset);
                        let size = mem.size;
                        known.retain(|k| k.root == r && !overlaps(k.off, k.size, off, size));
                        if plain && fits(size, f.ty(*val)) {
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
                | Op::SmcBarrier(_) => known.clear(),
                _ => {}
            }
            if let Some(d) = inst.dst {
                if d < NUM_STATE {
                    // Values held in the register are gone; addresses
                    // computed from it keep their old version.
                    version[d as usize] += 1;
                    known.retain(|k| k.val != d);
                }
            }
            known.extend(learned);
            out.push(inst);
        }
        f.blocks[bi].insts = out;
    }
    replaced
}

/// The operation that gives a load of type `ty` the value `k` holds; `None`
/// when they differ in a way not worth bridging.
fn reuse(f: &Function, k: Known, ty: Ty, signed: bool) -> Option<Op> {
    let have = f.ty(k.val);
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

    #[test]
    fn ranges_overlap_modulo_the_address_space() {
        assert!(overlaps(0xffff_fffe, 4, 0, 1));
        assert!(overlaps(0, 1, 0xffff_fffe, 4));
        assert!(overlaps(4, 4, 0, 8));
        assert!(!overlaps(0, 4, 4, 4));
        assert!(!overlaps(0xffff_fffc, 4, 0, 4));
    }
}
