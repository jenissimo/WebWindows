//! Branches on the result of one floating-point comparison.
//!
//! x87 code branches on a comparison through the status word: `fcom` sets
//! C0, C2 and C3, `fnstsw ax` copies the word into AX, and `test ah, 5` /
//! `jp` (or `sahf` / `jae`, or `test ah, 0x41` / `jne`) reads two of those
//! bits back through the flags. Lifted faithfully that is a few dozen
//! operations between the comparison and the branch, yet the branch only
//! depends on which of the four outcomes (less, greater, equal, unordered)
//! the comparison had. For a branch whose condition depends, within its
//! block, on nothing else that matters, the condition is evaluated for each
//! outcome with the unknown inputs left unknown bit by bit; when every
//! outcome gives a known answer the branch reads one direct comparison
//! instead. The status word and AX are still written as before (dead code
//! elimination removes what nothing reads).

use super::reset;
use crate::ir::*;

/// i32 bits, some unknown: `k` has a bit set for each known bit, `v` holds
/// their values (zero where unknown).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Kb {
    k: u32,
    v: u32,
}

impl Kb {
    const UNKNOWN: Kb = Kb { k: 0, v: 0 };
    /// 0 or 1, unknown which.
    const BOOL: Kb = Kb { k: !1, v: 0 };

    fn known(v: u32) -> Kb {
        Kb { k: !0, v }
    }
    fn zeros(self) -> u32 {
        self.k & !self.v
    }
    fn ones(self) -> u32 {
        self.k & self.v
    }
    fn value(self) -> Option<u32> {
        (self.k == !0).then_some(self.v)
    }
}

fn and(a: Kb, b: Kb) -> Kb {
    let ones = a.ones() & b.ones();
    Kb {
        k: a.zeros() | b.zeros() | ones,
        v: ones,
    }
}

fn or(a: Kb, b: Kb) -> Kb {
    let ones = a.ones() | b.ones();
    Kb {
        k: (a.zeros() & b.zeros()) | ones,
        v: ones,
    }
}

fn xor(a: Kb, b: Kb) -> Kb {
    let k = a.k & b.k;
    Kb {
        k,
        v: (a.v ^ b.v) & k,
    }
}

/// Whether `a == b` is known.
fn eq(a: Kb, b: Kb) -> Kb {
    if (a.k & b.k & (a.v ^ b.v)) != 0 {
        Kb::known(0)
    } else if let (Some(x), Some(y)) = (a.value(), b.value()) {
        Kb::known((x == y) as u32)
    } else {
        Kb::BOOL
    }
}

/// `a == 0`.
fn is_zero(a: Kb) -> Kb {
    match a.value() {
        Some(x) => Kb::known((x == 0) as u32),
        None if a.ones() != 0 => Kb::known(0),
        None => Kb::BOOL,
    }
}

/// The comparison outcomes, as bits of a truth set.
const LT: u8 = 1;
const GT: u8 = 2;
const EQ: u8 = 4;
const UN: u8 = 8;
const OUTCOMES: [u8; 4] = [LT, GT, EQ, UN];

/// The outcomes for which `op a, b` holds.
fn holds(op: BinOp) -> Option<u8> {
    Some(match op {
        BinOp::F64Lt => LT,
        BinOp::F64Gt => GT,
        BinOp::F64Eq => EQ,
        BinOp::F64Le => LT | EQ,
        BinOp::F64Ge => GT | EQ,
        BinOp::F64Ne => LT | GT | UN,
        _ => return None,
    })
}

/// Whether `op` compares f64 values.
pub(super) fn is_compare(op: BinOp) -> bool {
    holds(op).is_some()
}

/// `set` with the operands swapped (`a < b` is `b > a`).
fn swapped(set: u8) -> u8 {
    (set & (EQ | UN)) | ((set & LT) << 1) | ((set & GT) >> 1)
}

/// How deep the evaluation follows operands.
const MAX_DEPTH: u32 = 40;
/// Below this many operations a condition is left alone.
const MIN_OPS: u32 = 4;

/// What the block being looked at defines, and what is known of it.
#[derive(Default)]
pub(super) struct Tables {
    /// For each state vreg, the indexes of its definitions in the block.
    state: Vec<Vec<u32>>,
    /// For each temporary, the block that defines it (as counted by `block`)
    /// and its index.
    temp: Vec<(u32, u32)>,
    block: u32,
    /// The instructions `compares` has been to.
    seen: Vec<bool>,
    /// The value of each instruction's result, with the outcome it is for
    /// (as counted by `outcome`).
    memo: Vec<(u32, Kb)>,
    outcome: u32,
}

struct Scope<'a> {
    f: &'a Function,
    insts: &'a [Inst],
    t: &'a mut Tables,
}

impl<'a> Scope<'a> {
    fn new(f: &'a Function, insts: &'a [Inst], t: &'a mut Tables) -> Scope<'a> {
        t.state.resize(NUM_STATE as usize, vec![]);
        t.state.iter_mut().for_each(Vec::clear);
        if t.temp.len() < f.vtypes.len() {
            t.temp.resize(f.vtypes.len(), (0, 0));
        }
        if t.memo.len() < insts.len() {
            t.memo.resize(insts.len(), (0, Kb::UNKNOWN));
        }
        reset(&mut t.seen, insts.len(), false);
        t.block += 1;
        for (i, inst) in insts.iter().enumerate() {
            match inst.dst {
                Some(d) if d < NUM_STATE => t.state[d as usize].push(i as u32),
                Some(d) => t.temp[d as usize] = (t.block, i as u32),
                None => {}
            }
        }
        Scope { f, insts, t }
    }

    /// The instruction of the block that gave `v` its value at `pos`.
    fn def(&self, v: V, pos: usize) -> Option<usize> {
        let i = if v < NUM_STATE {
            let defs = &self.t.state[v as usize];
            let n = defs.partition_point(|&i| (i as usize) < pos);
            defs[n.checked_sub(1)?]
        } else {
            let (block, i) = self.t.temp[v as usize];
            (block == self.t.block && (i as usize) < pos).then_some(i)?
        };
        Some(i as usize)
    }

    fn i32(&self, v: V) -> bool {
        self.f.vtypes[v as usize] == Ty::I32
    }

    /// Whether every comparison the value of `v` at `pos` depends on
    /// compares the same two temporaries (recorded in `found`), counting the
    /// operations on the way in `ops`.
    fn compares(
        &mut self,
        v: V,
        pos: usize,
        depth: u32,
        found: &mut Option<(V, V)>,
        ops: &mut u32,
    ) -> bool {
        if depth > MAX_DEPTH {
            return true;
        }
        let Some(i) = self.def(v, pos) else {
            return true;
        };
        if std::mem::replace(&mut self.t.seen[i], true) {
            return true;
        }
        let insts = self.insts;
        let op = &insts[i].op;
        if let Op::Bin(b, x, y) = op {
            if holds(*b).is_some() {
                if *x < NUM_STATE || *y < NUM_STATE {
                    return false;
                }
                return match *found {
                    None => {
                        *found = Some((*x, *y));
                        true
                    }
                    Some((p, q)) => (p, q) == (*x, *y) || (p, q) == (*y, *x),
                };
            }
        }
        if !self.i32(v) {
            return true;
        }
        *ops += 1;
        let mut ok = true;
        match op {
            Op::Copy(a) | Op::Un(_, a) => ok &= self.compares(*a, i, depth + 1, found, ops),
            Op::Bin(_, a, b) => {
                ok &= self.compares(*a, i, depth + 1, found, ops);
                ok &= self.compares(*b, i, depth + 1, found, ops);
            }
            Op::Select { cond, t, f } => {
                ok &= self.compares(*cond, i, depth + 1, found, ops);
                ok &= self.compares(*t, i, depth + 1, found, ops);
                ok &= self.compares(*f, i, depth + 1, found, ops);
            }
            _ => {}
        }
        ok
    }

    /// The value of `v` at `pos` when comparing `pair` had `outcome`.
    fn eval(&mut self, v: V, pos: usize, pair: (V, V), outcome: u8, depth: u32) -> Kb {
        if depth > MAX_DEPTH || !self.i32(v) {
            return Kb::UNKNOWN;
        }
        let Some(i) = self.def(v, pos) else {
            return Kb::UNKNOWN;
        };
        let (of, known) = self.t.memo[i];
        if of == self.t.outcome {
            return known;
        }
        let r = self.eval_inst(i, pair, outcome, depth);
        self.t.memo[i] = (self.t.outcome, r);
        r
    }

    fn eval_inst(&mut self, i: usize, pair: (V, V), outcome: u8, depth: u32) -> Kb {
        let insts = self.insts;
        let mut e = |x: V| self.eval(x, i, pair, outcome, depth + 1);
        match &insts[i].op {
            Op::Const(c) => Kb::known(*c as u32),
            Op::Copy(a) => e(*a),
            Op::Bin(b, x, y) if holds(*b).is_some() => {
                let set = holds(*b).unwrap();
                let set = if (*x, *y) == pair {
                    set
                } else if (*y, *x) == pair {
                    swapped(set)
                } else {
                    return Kb::UNKNOWN;
                };
                Kb::known((set & outcome != 0) as u32)
            }
            Op::Bin(b, x, y) => {
                let (a, c) = (e(*x), e(*y));
                match b {
                    BinOp::I32And => and(a, c),
                    BinOp::I32Or => or(a, c),
                    BinOp::I32Xor => xor(a, c),
                    BinOp::I32Shl | BinOp::I32ShrU | BinOp::I32ShrS => match c.value() {
                        Some(s) => {
                            let s = s & 31;
                            match b {
                                BinOp::I32Shl => Kb {
                                    k: (a.k << s) | ((1u32 << s) - 1),
                                    v: a.v << s,
                                },
                                BinOp::I32ShrU => Kb {
                                    k: (a.k >> s) | !(u32::MAX >> s),
                                    v: a.v >> s,
                                },
                                _ => Kb {
                                    k: ((a.k as i32) >> s) as u32,
                                    v: ((a.v as i32) >> s) as u32,
                                },
                            }
                        }
                        None => Kb::UNKNOWN,
                    },
                    BinOp::I32Eq => eq(a, c),
                    BinOp::I32Ne => is_zero(eq(a, c)),
                    _ => match (a.value(), c.value()) {
                        (Some(x), Some(y)) => super::fold_bin(*b, x as u64, y as u64)
                            .map_or(Kb::UNKNOWN, |r| Kb::known(r as u32)),
                        _ => Kb::UNKNOWN,
                    },
                }
            }
            Op::Un(UnOp::I32Eqz, a) => is_zero(e(*a)),
            Op::Un(UnOp::I32Popcnt, a) => {
                let a = e(*a);
                match a.value() {
                    Some(x) => Kb::known(x.count_ones()),
                    None => Kb { k: !63, v: 0 },
                }
            }
            Op::Select { cond, t, f } => {
                let c = e(*cond);
                if c.ones() != 0 {
                    e(*t)
                } else if c.value() == Some(0) {
                    e(*f)
                } else {
                    let (t, f) = (e(*t), e(*f));
                    let k = t.k & f.k & !(t.v ^ f.v);
                    Kb { k, v: t.v & k }
                }
            }
            _ => Kb::UNKNOWN,
        }
    }

    /// The outcomes for which the branch on `cond` (read at the end of the
    /// block) is taken, and the compared pair; `None` unless every outcome
    /// decides it.
    fn truth(&mut self, cond: V) -> Option<(u8, (V, V))> {
        let end = self.insts.len();
        let mut found = None;
        let mut ops = 0;
        if !self.compares(cond, end, 0, &mut found, &mut ops) || ops < MIN_OPS {
            return None;
        }
        let pair = found?;
        let mut set = 0;
        for o in OUTCOMES {
            self.t.outcome += 1;
            match self.eval(cond, end, pair, o, 0).value() {
                Some(0) => {}
                Some(_) => set |= o,
                None => return None,
            }
        }
        Some((set, pair))
    }
}

/// Rewrites block branches whose condition is decided by one comparison.
pub(super) fn fuse_fcmp(f: &mut Function, tables: &mut Tables) -> usize {
    let mut fused = 0;
    for b in 0..f.blocks.len() {
        let Term::Branch { cond, .. } = f.blocks[b].term else {
            continue;
        };
        let compares = |i: &Inst| matches!(i.op, Op::Bin(op, ..) if is_compare(op));
        if !f.blocks[b].insts.iter().any(compares) {
            continue;
        }
        let decided = Scope::new(f, &f.blocks[b].insts, tables).truth(cond);
        let Some((set, (x, y))) = decided else {
            continue;
        };
        // One or two comparisons, ORed, possibly negated.
        use BinOp::{F64Eq, F64Ge, F64Gt, F64Le, F64Lt, F64Ne};
        let (p, q, negate) = match set {
            0 | 15 => (None, None, set == 0),
            1 => (Some(F64Lt), None, false),
            2 => (Some(F64Gt), None, false),
            3 => (Some(F64Lt), Some(F64Gt), false),
            4 => (Some(F64Eq), None, false),
            5 => (Some(F64Le), None, false),
            6 => (Some(F64Ge), None, false),
            7 => (Some(F64Le), Some(F64Gt), false),
            8 => (Some(F64Le), Some(F64Gt), true),
            9 => (Some(F64Ge), None, true),
            10 => (Some(F64Le), None, true),
            11 => (Some(F64Ne), None, false),
            12 => (Some(F64Lt), Some(F64Gt), true),
            13 => (Some(F64Gt), None, true),
            _ => (Some(F64Lt), None, true),
        };
        let eip = f.blocks[b].insts.last().map_or(f.blocks[b].addr, |i| i.eip);
        let emit = |f: &mut Function, op: Op| {
            let d = f.new_vreg(Ty::I32);
            f.blocks[b].insts.push(Inst {
                dst: Some(d),
                op,
                eip,
            });
            d
        };
        let new = match p {
            // Decided whatever the outcome: a constant (`negate` set for 0).
            None => emit(f, Op::Const(!negate as u64)),
            Some(p) => {
                let mut v = emit(f, Op::Bin(p, x, y));
                if let Some(q) = q {
                    let w = emit(f, Op::Bin(q, x, y));
                    v = emit(f, Op::Bin(BinOp::I32Or, v, w));
                }
                if negate {
                    v = emit(f, Op::Un(UnOp::I32Eqz, v));
                }
                v
            }
        };
        if let Term::Branch { cond, .. } = &mut f.blocks[b].term {
            *cond = new;
        }
        fused += 1;
    }
    fused
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every truth set maps to comparisons that hold for exactly its outcomes.
    #[test]
    fn emitted_comparisons_match_their_sets() {
        let table: [(u8, &[BinOp], bool); 14] = [
            (1, &[BinOp::F64Lt], false),
            (2, &[BinOp::F64Gt], false),
            (3, &[BinOp::F64Lt, BinOp::F64Gt], false),
            (4, &[BinOp::F64Eq], false),
            (5, &[BinOp::F64Le], false),
            (6, &[BinOp::F64Ge], false),
            (7, &[BinOp::F64Le, BinOp::F64Gt], false),
            (8, &[BinOp::F64Le, BinOp::F64Gt], true),
            (9, &[BinOp::F64Ge], true),
            (10, &[BinOp::F64Le], true),
            (11, &[BinOp::F64Ne], false),
            (12, &[BinOp::F64Lt, BinOp::F64Gt], true),
            (13, &[BinOp::F64Gt], true),
            (14, &[BinOp::F64Lt], true),
        ];
        for (set, ops, negate) in table {
            let mut got = ops.iter().fold(0, |s, &op| s | holds(op).unwrap());
            if negate {
                got = !got & 15;
            }
            assert_eq!(got, set, "set {set}");
        }
    }

    #[test]
    fn swapping_exchanges_less_and_greater() {
        assert_eq!(swapped(LT), GT);
        assert_eq!(swapped(GT | EQ), LT | EQ);
        assert_eq!(swapped(UN | LT), UN | GT);
    }

    #[test]
    fn known_bits_follow_masks_and_shifts() {
        let x = Kb::UNKNOWN;
        let m = and(x, Kb::known(0xb8ff));
        assert_eq!(m.zeros() & 0x4700, 0x4700);
        let s = or(m, Kb::known(0x100));
        assert_eq!(s.ones() & 0x100, 0x100);
        let sh = Kb {
            k: (s.k >> 8) | !(u32::MAX >> 8),
            v: s.v >> 8,
        };
        assert_eq!(and(sh, Kb::known(5)).value(), Some(1));
    }
}
