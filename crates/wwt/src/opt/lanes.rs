//! Scalar SSE operations keep the upper lanes of their destination. The
//! lifter computes on whole vectors and then puts the low lane into the old
//! value with a shuffle. Where both have only zeros above that lane, the
//! shuffle gives what was computed, bit for bit. `movss` and `movsd` from
//! memory leave such zeros, and so do sums and products of what they loaded.

use super::reset;
use crate::ir::*;

/// How many low bytes of a vector may be other than zero: any of them.
const ANY: u8 = 16;

/// Replaces shuffles that give one of their operands. `low` is scratch.
/// Returns how many.
///
/// What is known of a temporary holds everywhere, as it has one definition;
/// what is known of a state vreg ends with the block.
pub(super) fn drop_merges(f: &mut Function, low: &mut Vec<u8>) -> usize {
    reset(low, f.vtypes.len(), ANY);
    let mut dropped = 0;
    for block in &mut f.blocks {
        low[..NUM_STATE as usize].fill(ANY);
        for inst in &mut block.insts {
            let Some(d) = inst.dst else { continue };
            if f.vtypes[d as usize] != Ty::V128 {
                continue;
            }
            if let Op::Vec(VecOp::Shuffle(picks), args) = &inst.op {
                let same = args.iter().find(|&&v| gives(picks, args, v, low));
                if let Some(&v) = same {
                    inst.op = Op::Copy(v);
                    dropped += 1;
                }
            }
            low[d as usize] = low_bytes(&inst.op, low);
        }
    }
    dropped
}

/// Whether the shuffle of `args` gives `v` itself.
fn gives(picks: &[u8; 16], args: &[V], v: V, low: &[u8]) -> bool {
    (0..16).zip(picks).all(|(k, &pick)| {
        let (from, byte) = (args[pick as usize / 16], pick % 16);
        (from == v && byte == k) || (byte >= low[from as usize] && k >= low[v as usize])
    })
}

/// How many low bytes of the vector `op` makes may be other than zero.
fn low_bytes(op: &Op, low: &[u8]) -> u8 {
    let of = |v: V| low[v as usize];
    match op {
        Op::Copy(v) => of(*v),
        Op::Select { t, f, .. } => of(*t).max(of(*f)),
        // The rest is zero-extended.
        Op::Load { mem, .. } if mem.size < ANY => mem.size,
        Op::Vec(op, args) => match op {
            VecOp::Zero => 0,
            VecOp::Shuffle(picks) => {
                let zero = |&pick: &u8| pick % 16 >= of(args[pick as usize / 16]);
                let last = picks.iter().rposition(|pick| !zero(pick));
                last.map_or(0, |k| k as u8 + 1)
            }
            VecOp::Replace(Lane::I32 | Lane::F32, k) => of(args[0]).max(4 * (k + 1)),
            VecOp::Replace(Lane::I64 | Lane::F64, k) => of(args[0]).max(8 * (k + 1)),
            VecOp::Bin(op) => low_bytes_of_bin(*op, args, of(args[0]), of(args[1])),
            VecOp::Un(op) => low_bytes_of_un(*op, of(args[0])),
            _ => ANY,
        },
        _ => ANY,
    }
}

/// The same for an operation on lanes. It counts whole lanes, and only those
/// operations that make +0 of two of them.
fn low_bytes_of_bin(op: VBin, args: &[V], a: u8, b: u8) -> u8 {
    use VBin::*;
    match op {
        V128Xor if args[0] == args[1] => 0,
        V128And => a.min(b),
        V128AndNot => a,
        V128Or | V128Xor => a.max(b),
        I32x4Add | I32x4Sub | F32x4Add | F32x4Sub | F32x4Mul | F32x4Pmin | F32x4Pmax | F32x4Ne
        | F32x4Lt => a.max(b).next_multiple_of(4),
        I64x2Add | I64x2Sub | F64x2Add | F64x2Sub | F64x2Mul | F64x2Pmin | F64x2Pmax | F64x2Ne
        | F64x2Lt => a.max(b).next_multiple_of(8),
        // 0 / 0 is NaN, and 0 == 0 is all ones.
        _ => ANY,
    }
}

fn low_bytes_of_un(op: VUn, a: u8) -> u8 {
    match op {
        VUn::F32x4Sqrt | VUn::F32x4ConvertI32x4S | VUn::I32x4TruncSatF32x4S => {
            a.next_multiple_of(4)
        }
        VUn::F64x2Sqrt => a.next_multiple_of(8),
        // Two lanes become half or twice as wide.
        VUn::F32x4DemoteF64x2Zero | VUn::I32x4TruncSatF64x2SZero => a.next_multiple_of(8) / 2,
        VUn::F64x2PromoteLowF32x4 | VUn::F64x2ConvertLowI32x4S => {
            (a.min(8).next_multiple_of(4)) * 2
        }
        _ => ANY,
    }
}
