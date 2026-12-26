//! Operand access without allocating, for the loops that visit every
//! instruction.

use crate::ir::*;

/// The registers `op` reads, in the order of `Op::uses`; `buf` holds them
/// when the operation does not keep them as a list itself.
#[inline(always)]
pub(crate) fn reads<'a>(op: &'a Op, buf: &'a mut [V; 3]) -> &'a [V] {
    let n = match op {
        Op::Const(_) | Op::Cond(_) | Op::Eflags | Op::Fence | Op::CheckFetch { .. } => 0,
        Op::Copy(a) | Op::Un(_, a) | Op::SmcBarrier(a) | Op::Load { addr: a, .. } => {
            buf[0] = *a;
            1
        }
        Op::Bin(_, a, b)
        | Op::Store {
            addr: a, val: b, ..
        }
        | Op::AtomicRmw {
            addr: a, val: b, ..
        }
        | Op::RoundPc {
            single: a,
            value: b,
        }
        | Op::Math { a, b, .. }
        | Op::FaultIf {
            cond: a, info: b, ..
        } => {
            buf[0] = *a;
            buf[1] = *b;
            2
        }
        Op::Select {
            cond: a,
            t: b,
            f: c,
        }
        | Op::StoreIf {
            cond: a,
            addr: b,
            val: c,
            ..
        }
        | Op::AtomicCmpxchg {
            addr: a,
            expected: b,
            new: c,
            ..
        }
        | Op::MemCopy {
            dst: a,
            src: b,
            len: c,
        }
        | Op::MemFill {
            dst: a,
            val: b,
            len: c,
        }
        | Op::MemFillPattern {
            dst: a,
            val: b,
            len: c,
            ..
        } => {
            *buf = [*a, *b, *c];
            3
        }
        Op::CallHelper(_, args) | Op::Vec(_, args) => return args,
    };
    &buf[..n]
}

/// Applies `change` to every register `op` reads, in the order of `Op::uses`.
#[inline(always)]
pub(crate) fn change_reads(op: &mut Op, mut change: impl FnMut(&mut V)) {
    match op {
        Op::Const(_) | Op::Cond(_) | Op::Eflags | Op::Fence | Op::CheckFetch { .. } => {}
        Op::Copy(a) | Op::Un(_, a) | Op::SmcBarrier(a) | Op::Load { addr: a, .. } => change(a),
        Op::Bin(_, a, b)
        | Op::Store {
            addr: a, val: b, ..
        }
        | Op::AtomicRmw {
            addr: a, val: b, ..
        }
        | Op::RoundPc {
            single: a,
            value: b,
        }
        | Op::Math { a, b, .. }
        | Op::FaultIf {
            cond: a, info: b, ..
        } => {
            change(a);
            change(b);
        }
        Op::Select {
            cond: a,
            t: b,
            f: c,
        }
        | Op::StoreIf {
            cond: a,
            addr: b,
            val: c,
            ..
        }
        | Op::AtomicCmpxchg {
            addr: a,
            expected: b,
            new: c,
            ..
        }
        | Op::MemCopy {
            dst: a,
            src: b,
            len: c,
        }
        | Op::MemFill {
            dst: a,
            val: b,
            len: c,
        }
        | Op::MemFillPattern {
            dst: a,
            val: b,
            len: c,
            ..
        } => {
            change(a);
            change(b);
            change(c);
        }
        Op::CallHelper(_, args) | Op::Vec(_, args) => args.iter_mut().for_each(change),
    }
}

/// Applies `change` to every register `term` reads.
pub(crate) fn change_term_reads(term: &mut Term, mut change: impl FnMut(&mut V)) {
    match term {
        Term::Branch { cond: v, .. }
        | Term::Call {
            target: CallTarget::Indirect(v),
            ..
        }
        | Term::Ret(v)
        | Term::JmpInd(v, _) => change(v),
        Term::Switch {
            index, fallback, ..
        } => {
            change(index);
            change(fallback);
        }
        _ => {}
    }
}
