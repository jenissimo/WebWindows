//! Demanded bits: which bits of each 32-bit value anything reads. A value
//! merged into a register that keeps only part of it (`fnstsw ax` into eax,
//! a byte into al), or ORed into the x87 status word whose condition bits
//! the next comparison replaces, keeps its operands alive in plain
//! liveness. Here the merge reads only the bits its result is read for, so
//! an `or` whose other operand cannot set any of them, or an `and` with a
//! constant covering them all, becomes a copy, and what fed only the side
//! that was dropped dies in the next dead-code pass.
//!
//! Exits, calls, preemption points and faults that write state back read
//! all of it, as in liveness (`super::analyze`).

use crate::ir::*;

use super::{call_preserved, preempt_points, term_sync, StateMask, ALL_STATE, FAULT_SYNC};

const ALL: u32 = u32::MAX;
const NS: usize = NUM_STATE as usize;

/// Every bit up to the highest of `d`: what an add, subtract or multiply
/// needs of its operands for those bits of its result.
fn low_closure(d: u32) -> u32 {
    if d == 0 {
        0
    } else {
        ALL >> d.leading_zeros()
    }
}

fn is_bool(op: BinOp) -> bool {
    use BinOp::*;
    matches!(
        op,
        I32Eq | I32Ne | I32LtS | I32LtU | I32GtS | I32GtU | I32LeS | I32LeU | I32GeS | I32GeU
            | I64Eq | I64Ne | I64LtS | I64LtU | I64GtS | I64GtU | I64LeS | I64LeU | I64GeS
            | I64GeU | F64Eq | F64Ne | F64Lt | F64Gt | F64Le | F64Ge | F32Eq | F32Lt | F32Le
    )
}

struct Facts {
    /// Constant value of single-definition 32-bit temporaries.
    konst: Vec<Option<u32>>,
    /// Bits that may be one, per single-definition 32-bit temporary (all
    /// for anything else).
    ones: Vec<u32>,
}

fn facts(f: &Function, order: &[BlockId]) -> Facts {
    let n = f.vtypes.len();
    let mut defs = vec![0u8; n];
    for b in &f.blocks {
        for i in &b.insts {
            if let Some(d) = i.dst {
                defs[d as usize] = defs[d as usize].saturating_add(1);
            }
        }
    }
    let tracked = |d: V| d >= NUM_STATE && defs[d as usize] == 1 && f.vtypes[d as usize] == Ty::I32;
    let mut konst = vec![None; n];
    let mut ones = vec![ALL; n];
    for &b in order {
        for i in &f.blocks[b as usize].insts {
            let Some(d) = i.dst else { continue };
            if !tracked(d) {
                continue;
            }
            let k = |v: V| konst[v as usize];
            let p = |v: V| ones[v as usize];
            let v = match &i.op {
                Op::Const(c) => *c as u32,
                Op::Copy(a) => p(*a),
                Op::Bin(BinOp::I32And, a, b) => p(*a) & p(*b),
                Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) => p(*a) | p(*b),
                Op::Bin(BinOp::I32Shl, a, b) => k(*b).map_or(ALL, |s| p(*a) << (s & 31)),
                Op::Bin(BinOp::I32ShrU, a, b) => k(*b).map_or(ALL, |s| p(*a) >> (s & 31)),
                Op::Bin(BinOp::I32Rotl, a, b) => k(*b).map_or(ALL, |s| p(*a).rotate_left(s & 31)),
                Op::Bin(op, ..) if is_bool(*op) => 1,
                Op::Un(UnOp::I32Eqz | UnOp::I64Eqz, _) => 1,
                Op::Select { t, f: e, .. } => p(*t) | p(*e),
                Op::Load { mem, .. } if mem.size < 4 && !mem.signed => (1u32 << (8 * mem.size)) - 1,
                _ => ALL,
            };
            ones[d as usize] = v;
            if let Op::Const(c) = i.op {
                konst[d as usize] = Some(c as u32);
            }
        }
    }
    Facts { konst, ones }
}

/// The operation `op` becomes when only the bits `d` of its result are
/// read, if it simplifies to a copy.
fn reduced(op: &Op, d: u32, x: &Facts) -> Option<V> {
    let k = |v: V| x.konst[v as usize];
    let p = |v: V| x.ones[v as usize];
    match *op {
        Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) if p(b) & d == 0 => Some(a),
        Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) if p(a) & d == 0 => Some(b),
        Op::Bin(BinOp::I32And, a, b) if k(b).is_some_and(|c| d & !c == 0) => Some(a),
        Op::Bin(BinOp::I32And, a, b) if k(a).is_some_and(|c| d & !c == 0) => Some(b),
        _ => None,
    }
}

/// Calls `read(v, bits)` for what `op` reads of each operand when the bits
/// `d` of its 32-bit result are read.
fn operand_demand(op: &Op, d: u32, x: &Facts, mut read: impl FnMut(V, u32)) {
    let k = |v: V| x.konst[v as usize];
    match *op {
        Op::Copy(a) => read(a, d),
        Op::Bin(BinOp::I32And, a, b) => {
            read(a, k(b).map_or(d, |c| d & c));
            read(b, k(a).map_or(d, |c| d & c));
        }
        Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) => {
            read(a, d);
            read(b, d);
        }
        Op::Bin(BinOp::I32Add | BinOp::I32Sub | BinOp::I32Mul, a, b) => {
            read(a, low_closure(d));
            read(b, low_closure(d));
        }
        Op::Bin(op @ (BinOp::I32Shl | BinOp::I32ShrU | BinOp::I32ShrS | BinOp::I32Rotl | BinOp::I32Rotr), a, b) => {
            let need = match k(b).map(|s| s & 31) {
                None => ALL,
                Some(s) => match op {
                    BinOp::I32Shl => d >> s,
                    BinOp::I32ShrU => d << s,
                    BinOp::I32ShrS if s > 0 && d >> (32 - s) != 0 => d << s | 1 << 31,
                    BinOp::I32ShrS => d << s,
                    BinOp::I32Rotl => d.rotate_right(s),
                    _ => d.rotate_left(s),
                },
            };
            read(a, need);
            read(b, 31);
        }
        Op::Select { cond, t, f } => {
            read(cond, ALL);
            read(t, d);
            read(f, d);
        }
        _ => {
            for u in op.uses() {
                read(u, ALL);
            }
        }
    }
}

/// What a block's terminator and successors read of the state at its end.
fn term_demand(f: &Function, b: usize, d_in: &[[u32; NS]], preempt: &[bool]) -> [u32; NS] {
    let blk = &f.blocks[b];
    let mut out = [0u32; NS];
    let full = |out: &mut [u32; NS], mask: StateMask| {
        for (s, o) in out.iter_mut().enumerate() {
            if mask >> s & 1 != 0 {
                *o = ALL;
            }
        }
    };
    match &blk.term {
        Term::Call { cont, .. } => {
            let keep = call_preserved(f);
            for (s, o) in out.iter_mut().enumerate() {
                if keep >> s & 1 != 0 {
                    *o |= d_in[*cont as usize][s];
                }
            }
            full(&mut out, term_sync(f, b as BlockId));
        }
        t => {
            for s in t.successors() {
                for (o, i) in out.iter_mut().zip(&d_in[s as usize]) {
                    *o |= *i;
                }
            }
            if t.syncs() {
                full(&mut out, term_sync(f, b as BlockId));
            } else if preempt[b] {
                full(&mut out, ALL_STATE);
            }
        }
    }
    out
}

/// One backward pass over block `b`: grows the temporaries' demand in
/// `temp`, returns what the block reads of the state on entry, and with
/// `rewrite` replaces the operations that reduce to copies.
fn walk(
    f: &mut Function,
    b: usize,
    d_in: &[[u32; NS]],
    preempt: &[bool],
    x: &Facts,
    temp: &mut [u32],
    rewrite: bool,
) -> [u32; NS] {
    let mut st = term_demand(f, b, d_in, preempt);
    let read = |st: &mut [u32; NS], temp: &mut [u32], v: V, bits: u32| {
        if v < NUM_STATE {
            st[v as usize] |= bits;
        } else {
            temp[v as usize] |= bits;
        }
    };
    for u in f.blocks[b].term.uses() {
        read(&mut st, temp, u, ALL);
    }
    for k in (0..f.blocks[b].insts.len()).rev() {
        let inst = &f.blocks[b].insts[k];
        let precise = f.faults_precisely(&inst.op);
        let smc = matches!(inst.op, Op::SmcBarrier(_));
        let pure = !inst.op.has_side_effects() && !inst.op.may_fault();
        let mut d = match inst.dst {
            Some(v) if v < NUM_STATE => std::mem::take(&mut st[v as usize]),
            Some(v) => temp[v as usize],
            None => ALL,
        };
        if let Some(v) = inst.dst {
            if f.vtypes[v as usize] != Ty::I32 && d != 0 {
                d = ALL;
            }
        }
        if !(pure && d == 0) {
            let i32_result = inst.dst.is_some_and(|v| f.vtypes[v as usize] == Ty::I32);
            let reduce = if i32_result && pure { reduced(&inst.op, d, x) } else { None };
            match reduce {
                Some(a) => {
                    read(&mut st, temp, a, d);
                    if rewrite {
                        f.blocks[b].insts[k].op = Op::Copy(a);
                    }
                }
                None if i32_result && pure => {
                    operand_demand(&inst.op, d, x, |v, bits| read(&mut st, temp, v, bits))
                }
                None => {
                    for u in inst.op.uses() {
                        read(&mut st, temp, u, ALL);
                    }
                }
            }
        }
        if precise {
            let mask = if smc { ALL_STATE } else { FAULT_SYNC };
            for (s, o) in st.iter_mut().enumerate() {
                if mask >> s & 1 != 0 {
                    *o = ALL;
                }
            }
        }
    }
    st
}

/// Replaces operations whose result is read only in bits they do not
/// change with a copy of their operand (see the module comment).
pub fn demanded_bits(f: &mut Function) {
    let order = f.rpo();
    let x = facts(f, &order);
    let preempt = preempt_points(f);
    let n = f.blocks.len();
    let mut d_in = vec![[0u32; NS]; n];
    let mut temp = vec![0u32; f.vtypes.len()];
    loop {
        let mut changed = false;
        for &b in order.iter().rev() {
            let before: u64 = temp.iter().map(|&t| t.count_ones() as u64).sum();
            let st = walk(f, b as usize, &d_in, &preempt, &x, &mut temp, false);
            let after: u64 = temp.iter().map(|&t| t.count_ones() as u64).sum();
            if st != d_in[b as usize] || after != before {
                d_in[b as usize] = st;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for &b in &order {
        walk(f, b as usize, &d_in, &preempt, &x, &mut temp, true);
    }
}
