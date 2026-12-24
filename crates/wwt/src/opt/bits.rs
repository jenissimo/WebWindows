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

use super::cfg::Cfg;
use super::copies::each;
use super::operands::reads;
use super::{call_preserved, fault_sync, reset, StateMask, ALL_STATE, STATE_BITS};

const ALL: u32 = u32::MAX;
/// In Demand::found: no bit of the result is read, not even by a loop's
/// next round.
const NOTHING: V = V::MAX;

/// Every bit up to the highest of `d`: what an add, subtract or multiply
/// needs of its operands for those bits of its result.
fn low_closure(d: impl Into<u64>) -> u32 {
    let d = d.into();
    if d == 0 {
        0
    } else {
        (u64::MAX >> d.leading_zeros()) as u32
    }
}

fn is_bool(op: BinOp) -> bool {
    use BinOp::*;
    matches!(
        op,
        I32Eq
            | I32Ne
            | I32LtS
            | I32LtU
            | I32GtS
            | I32GtU
            | I32LeS
            | I32LeU
            | I32GeS
            | I32GeU
            | I64Eq
            | I64Ne
            | I64LtS
            | I64LtU
            | I64GtS
            | I64GtU
            | I64LeS
            | I64LeU
            | I64GeS
            | I64GeU
            | F64Eq
            | F64Ne
            | F64Lt
            | F64Gt
            | F64Le
            | F64Ge
            | F32Eq
            | F32Lt
            | F32Le
    )
}

/// What is known of a single-definition 32-bit temporary.
#[derive(Clone, Copy)]
struct Fact {
    /// Bits that may be one: all for anything else.
    ones: u32,
    /// `ones` is its constant value.
    konst: bool,
}

impl Fact {
    fn konst(self) -> Option<u32> {
        self.konst.then_some(self.ones)
    }
}

/// Fills in `Demand::facts` and `Demand::def`. Whether an operation can turn
/// out to be reducible (see `reduced`).
fn facts(f: &Function, cfg: &Cfg, defs: &[u8], out: &mut Demand) -> bool {
    let unknown = Fact {
        ones: ALL,
        konst: false,
    };
    let (facts, def) = (&mut out.facts, &mut out.def);
    reset(facts, f.vtypes.len(), unknown);
    reset(def, f.vtypes.len(), (0, 0));
    for (state, ones) in [(FPU_TOP, 7), (FPU_TAG, 0xff), (FPU_I64_VALID, 0xff)] {
        facts[state as usize].ones = ones;
    }
    let mut reducible = false;
    for &b in &cfg.order {
        for (k, i) in f.blocks[b as usize].insts.iter().enumerate() {
            let at = k as u32;
            let k = |v: V| facts[v as usize].konst();
            let p = |v: V| facts[v as usize].ones;
            match i.op {
                Op::Bin(BinOp::I32And, a, b) => reducible |= k(a).is_some() || k(b).is_some(),
                Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) => {
                    reducible |= p(a) != ALL || p(b) != ALL
                }
                // inc and dec keep the carry: in a loop its value feeds only itself.
                Op::CallHelper(..) => reducible = true,
                _ => {}
            }
            let Some(d) = i.dst.filter(|&d| d >= NUM_STATE) else {
                continue;
            };
            def[d as usize] = (b, at);
            if defs[d as usize] != 1 || f.vtypes[d as usize] != Ty::I32 {
                continue;
            }
            let ones = match &i.op {
                Op::Const(c) => *c as u32,
                Op::Copy(a) => p(*a),
                Op::Bin(BinOp::I32And, a, b) => p(*a) & p(*b),
                Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) => p(*a) | p(*b),
                Op::Bin(BinOp::I32Shl, a, b) => match k(*b) {
                    Some(s) => p(*a) << (s & 31),
                    // `1 << top`: by at most the largest amount.
                    None if p(*b) < 32 => low_closure((p(*a) as u64) << p(*b)),
                    None => ALL,
                },
                Op::Bin(BinOp::I32ShrU, a, b) => k(*b).map_or(ALL, |s| p(*a) >> (s & 31)),
                Op::Bin(BinOp::I32Rotl, a, b) => k(*b).map_or(ALL, |s| p(*a).rotate_left(s & 31)),
                Op::Bin(op, ..) if is_bool(*op) => 1,
                Op::Un(UnOp::I32Eqz | UnOp::I64Eqz, _) => 1,
                Op::Select { t, f: e, .. } => p(*t) | p(*e),
                Op::Load { mem, .. } if mem.size < 4 && !mem.signed => (1u32 << (8 * mem.size)) - 1,
                _ => ALL,
            };
            facts[d as usize] = Fact {
                ones,
                konst: matches!(i.op, Op::Const(_)),
            };
        }
    }
    reducible
}

/// The operation `op` becomes when only the bits `d` of its result are
/// read, if it simplifies to a copy.
fn reduced(op: &Op, d: u32, facts: &[Fact]) -> Option<V> {
    let k = |v: V| facts[v as usize].konst();
    let p = |v: V| facts[v as usize].ones;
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
fn operand_demand(op: &Op, d: u32, facts: &[Fact], mut read: impl FnMut(V, u32)) {
    let k = |v: V| facts[v as usize].konst();
    let p = |v: V| facts[v as usize].ones;
    match *op {
        Op::Copy(a) => read(a, d),
        // Nothing reads what one operand has where the other is zero. The zero is
        // then read itself, so only one of them can go by the other; a constant is
        // the one that stays.
        Op::Bin(BinOp::I32And, a, b) => {
            let by_b = k(b).is_some() || k(a).is_none() && p(a) == ALL;
            let (a, b) = if by_b { (a, b) } else { (b, a) };
            read(a, d & p(b));
            read(b, d);
        }
        Op::Bin(BinOp::I32Or | BinOp::I32Xor, a, b) => {
            read(a, d);
            read(b, d);
        }
        Op::Bin(BinOp::I32Add | BinOp::I32Sub | BinOp::I32Mul, a, b) => {
            read(a, low_closure(d));
            read(b, low_closure(d));
        }
        Op::Bin(
            op
            @ (BinOp::I32Shl | BinOp::I32ShrU | BinOp::I32ShrS | BinOp::I32Rotl | BinOp::I32Rotr),
            a,
            b,
        ) => {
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
            let mut buf = [0; 3];
            for &u in reads(op, &mut buf) {
                read(u, ALL);
            }
        }
    }
}

/// The bits read of each state vreg.
#[derive(Clone, Copy)]
struct StateDemand {
    /// State vregs of which every bit is read.
    whole: StateMask,
    /// Those of which only `bits` are.
    part: StateMask,
    bits: [u32; NUM_STATE as usize],
}

impl StateDemand {
    const NONE: StateDemand = StateDemand {
        whole: 0,
        part: 0,
        bits: [0; NUM_STATE as usize],
    };

    fn read_whole(&mut self, mask: StateMask) {
        self.whole |= mask & STATE_BITS;
        self.part &= !mask;
    }

    fn read(&mut self, s: usize, bits: u32) {
        let mask = 1 << s;
        if self.whole & mask != 0 || bits == 0 {
            return;
        }
        let all = bits
            | if self.part & mask != 0 {
                self.bits[s]
            } else {
                0
            };
        if all == ALL {
            self.read_whole(mask);
        } else {
            self.part |= mask;
            self.bits[s] = all;
        }
    }

    /// The bits read of `s`, which none of are before its definition.
    fn define(&mut self, s: usize) -> u32 {
        let mask = 1 << s;
        let d = if self.whole & mask != 0 {
            ALL
        } else if self.part & mask != 0 {
            self.bits[s]
        } else {
            0
        };
        self.whole &= !mask;
        self.part &= !mask;
        d
    }

    /// Adds what `other` reads of the state vregs in `mask`.
    fn add(&mut self, other: &StateDemand, mask: StateMask) {
        self.read_whole(other.whole & mask);
        for s in each(other.part & mask) {
            self.read(s, other.bits[s]);
        }
    }

    fn same(&self, other: &StateDemand) -> bool {
        self.whole == other.whole
            && self.part == other.part
            && each(self.part).all(|s| self.bits[s] == other.bits[s])
    }
}

#[derive(Default)]
pub(super) struct Demand {
    facts: Vec<Fact>,
    /// The block and index of each temporary's (last) definition.
    def: Vec<(BlockId, u32)>,
    /// What each block reads of the state at its start.
    state: Vec<StateDemand>,
    /// The bits read of each temporary anywhere.
    temp: Vec<u32>,
    /// Reachable blocks to visit, by position.
    pending: Vec<bool>,
    /// Where a visit of a block found an operation that reduces to a copy:
    /// the visit, the block, the index and the operand.
    found: Vec<(u32, BlockId, u32, V)>,
    /// The last visit of each block.
    visit: Vec<u32>,
}

/// What a block's terminator and successors read of the state at its end.
fn term_demand(f: &Function, cfg: &Cfg, b: BlockId, state: &[StateDemand]) -> StateDemand {
    let mut out = StateDemand::NONE;
    let term = &f.blocks[b as usize].term;
    let pass = match term {
        Term::Call { .. } => call_preserved(f),
        _ => !0,
    };
    if term.syncs() {
        out.read_whole(cfg.sync(f, b));
    } else if cfg.preempt[b as usize] {
        out.read_whole(fault_sync(f));
    }
    for &s in cfg.succs(b) {
        out.add(&state[s as usize], pass);
    }
    out
}

/// One backward pass over the block at position `at`: grows the temporaries'
/// demand and records what reduces to a copy. Whether a block at `at` or
/// after it has to be visited again.
fn walk(f: &Function, cfg: &Cfg, defs: &[u8], x: &mut Demand, at: usize, visit: u32) -> bool {
    let b = cfg.order[at];
    let mut again = false;
    let mut st = term_demand(f, cfg, b, &x.state);
    let Demand {
        facts,
        def,
        temp,
        pending,
        found,
        ..
    } = x;
    x.visit[b as usize] = visit;
    // Demand of a temporary defined earlier in this block is still to be
    // passed on by this visit; its other definitions are visited again.
    let mut read = |st: &mut StateDemand, temp: &mut [u32], v: V, bits: u32, k: usize| {
        if v < NUM_STATE {
            st.read(v as usize, bits);
            return;
        }
        let slot = &mut temp[v as usize];
        if bits & !*slot == 0 {
            return;
        }
        *slot |= bits;
        let (block, index) = def[v as usize];
        match defs[v as usize] {
            0 => {}
            1 if block == b && (index as usize) < k => {}
            1 => {
                let to = cfg.pos[block as usize] as usize;
                if let Some(p) = pending.get_mut(to) {
                    *p = true;
                    again |= to >= at;
                }
            }
            _ => {
                pending.fill(true);
                again = true;
            }
        }
    };
    let insts = &f.blocks[b as usize].insts;
    for u in f.blocks[b as usize].term.uses() {
        read(&mut st, temp, u, ALL, insts.len());
    }
    for (k, inst) in insts.iter().enumerate().rev() {
        let pure = !inst.op.has_side_effects() && !inst.op.may_fault();
        let mut d = match inst.dst {
            Some(v) if v < NUM_STATE => st.define(v as usize),
            Some(v) => temp[v as usize],
            None => ALL,
        };
        let i32_result = inst.dst.is_some_and(|v| f.vtypes[v as usize] == Ty::I32);
        if pure && d == 0 {
            if i32_result && !matches!(inst.op, Op::Const(_)) {
                found.push((visit, b, k as u32, NOTHING));
            }
            continue;
        }
        if inst.dst.is_some() && !i32_result && d != 0 {
            d = ALL;
        }
        if i32_result && pure {
            if let Some(a) = reduced(&inst.op, d, facts) {
                read(&mut st, temp, a, d, k);
                found.push((visit, b, k as u32, a));
            } else {
                operand_demand(&inst.op, d, facts, |v, bits| {
                    read(&mut st, temp, v, bits, k)
                });
            }
            continue;
        }
        let mut buf = [0; 3];
        for &u in reads(&inst.op, &mut buf) {
            read(&mut st, temp, u, ALL, k);
        }
        if f.faults_precisely(&inst.op) {
            let smc = matches!(inst.op, Op::SmcBarrier(_));
            st.read_whole(if smc { ALL_STATE } else { fault_sync(f) });
        }
    }
    if !st.same(&x.state[b as usize]) {
        x.state[b as usize] = st;
        for &p in cfg.preds(b) {
            if let Some(q) = x.pending.get_mut(cfg.pos[p as usize] as usize) {
                *q = true;
                again |= cfg.pos[p as usize] as usize >= at;
            }
        }
    }
    again
}

/// Replaces operations whose result is read only in bits they do not
/// change with a copy of their operand (see the module comment). `defs`
/// counts the definitions of each vreg, up to 2.
pub(super) fn demanded_bits(f: &mut Function, cfg: &Cfg, defs: &[u8], x: &mut Demand) {
    if !facts(f, cfg, defs, x) {
        return;
    }
    reset(&mut x.state, f.blocks.len(), StateDemand::NONE);
    reset(&mut x.temp, f.vtypes.len(), 0);
    reset(&mut x.pending, cfg.order.len(), true);
    reset(&mut x.visit, f.blocks.len(), 0);
    x.found.clear();
    let mut visit = 0;
    let mut again = true;
    while again {
        again = false;
        for at in (0..cfg.order.len()).rev() {
            if std::mem::take(&mut x.pending[at]) {
                visit += 1;
                again |= walk(f, cfg, defs, x, at, visit);
            }
        }
    }
    // Nothing a block depends on changed after its last visit.
    for &(visit, b, k, a) in &x.found {
        if x.visit[b as usize] == visit {
            f.blocks[b as usize].insts[k as usize].op = match a {
                NOTHING => Op::Const(0),
                a => Op::Copy(a),
            };
        }
    }
}
