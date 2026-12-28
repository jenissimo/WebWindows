//! Constant folding, copy propagation and algebraic identities.
//!
//! Temporaries (vregs above [`NUM_STATE`]) have a single definition, so their
//! constants and copies of other temporaries hold function-wide; copies of
//! state vregs hold until the state vreg is redefined within the block.

use super::operands::{change_reads, change_term_reads};
use super::{fold_bin, fold_un, reset, state_bit, StateMask};
use crate::ir::*;

const NONE: V = V::MAX;

/// Where a vreg's constant value holds.
const NOWHERE: u8 = 0;
const IN_BLOCK: u8 = 1;
const EVERYWHERE: u8 = 2;

/// The vregs a vreg is a copy of, or `NONE`.
#[derive(Clone, Copy)]
struct Copies {
    /// For a temporary, the temporary its definition copied when the pass
    /// started.
    everywhere: V,
    in_block: V,
}

/// What is known of each vreg's value.
#[derive(Default)]
pub(super) struct Values {
    copies: Vec<Copies>,
    /// How often the source of an `in_block` copy, if a state vreg, had been
    /// written: the copy holds until the next write.
    version: Vec<u32>,
    known: Vec<u8>,
    /// Set where `known` says so.
    constant: Vec<u64>,
    /// The temporary a vreg is the 64-bit extension of: function-wide for a
    /// temporary, within the block for a state vreg.
    extended: Vec<V>,
    /// Vregs with facts that end with the block.
    touched: Vec<V>,
    /// Temporaries the pass made constants of.
    folded: Vec<V>,
}

/// What [`simplify`] met or did.
#[derive(Default)]
pub(super) struct Seen {
    /// Branches became jumps.
    pub jumps: bool,
    /// State vregs read by instructions.
    pub reads: StateMask,
    /// Additions to the CPU struct pointer.
    pub cpu_offsets: bool,
    /// Comparisons of f64 values.
    pub f64_compares: bool,
    /// Shuffles of vectors.
    pub shuffles: bool,
}

impl Values {
    /// The constant temporary `v` is defined as.
    pub fn constant(&self, v: V) -> Option<u64> {
        match self.known.get(v as usize) {
            Some(&EVERYWHERE) => Some(self.constant[v as usize]),
            _ => None,
        }
    }

    /// Finds what holds function-wide.
    pub fn collect(&mut self, f: &Function) {
        let n = f.vtypes.len();
        let none = Copies {
            everywhere: NONE,
            in_block: NONE,
        };
        reset(&mut self.copies, n, none);
        reset(&mut self.known, n, NOWHERE);
        reset(&mut self.extended, n, NONE);
        if self.constant.len() < n {
            self.constant.resize(n, 0);
            self.version.resize(n, 0);
        }
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            let Some(d) = inst.dst.filter(|&d| d >= NUM_STATE) else {
                continue;
            };
            let d = d as usize;
            match inst.op {
                Op::Const(c) => {
                    self.known[d] = EVERYWHERE;
                    self.constant[d] = c;
                }
                Op::Copy(s) if s >= NUM_STATE => self.copies[d].everywhere = s,
                Op::Un(UnOp::I64ExtendI32U | UnOp::I64ExtendI32S, s) if s >= NUM_STATE => {
                    self.extended[d] = s;
                }
                _ => {}
            }
        }
    }
}

#[inline(always)]
fn resolve(
    mut v: V,
    copies: &[Copies],
    version: &[u32],
    versions: &[u32; NUM_STATE as usize],
) -> V {
    let mut c = copies[v as usize];
    let mut n = 0;
    while c.everywhere != NONE {
        v = c.everywhere;
        c = copies[v as usize];
        n += 1;
        if n > 64 {
            break;
        }
    }
    let s = c.in_block;
    if s == NONE || s < NUM_STATE && version[v as usize] != versions[s as usize] {
        v
    } else {
        s
    }
}

/// Simplifies every block, without removing the blocks that became
/// unreachable.
pub(super) fn simplify(f: &mut Function, values: &mut Values) -> Seen {
    values.collect(f);
    let Values {
        copies,
        version,
        known,
        constant,
        extended,
        touched,
        folded,
    } = values;
    let mut seen = Seen::default();
    let mut versions = [0u32; NUM_STATE as usize];
    for blk in &mut f.blocks {
        let mut no_ops = false;
        for inst in &mut blk.insts {
            change_reads(&mut inst.op, |u| {
                *u = resolve(*u, copies, version, &versions);
                seen.reads |= state_bit(*u);
            });
            let cst = |v: V| (known[v as usize] != NOWHERE).then(|| constant[v as usize]);
            // A copy's source, before folding turns it into a constant.
            let source = match inst.op {
                Op::Copy(s) => s,
                _ => NONE,
            };
            // Fold.
            let new = match &inst.op {
                Op::Bin(op, a, b) => {
                    seen.cpu_offsets |=
                        matches!(op, BinOp::I32Add | BinOp::I64Add) && (*a == CPU || *b == CPU);
                    seen.f64_compares |= super::fcmp::is_compare(*op);
                    match (cst(*a), cst(*b)) {
                        (Some(x), Some(y)) => fold_bin(*op, x, y).map(Op::Const),
                        (ca, cb) => simplify_bin(*op, *a, *b, ca, cb),
                    }
                }
                Op::Un(op, a) => match cst(*a).and_then(|x| fold_un(*op, x)) {
                    Some(c) => Some(Op::Const(c)),
                    // wrap(extend(x)) is x.
                    None if *op == UnOp::I32WrapI64 && extended[*a as usize] != NONE => {
                        Some(Op::Copy(extended[*a as usize]))
                    }
                    None => None,
                },
                Op::Select { cond, t, f: fv } => match cst(*cond) {
                    Some(c) => Some(Op::Copy(if c as u32 != 0 { *t } else { *fv })),
                    None if t == fv => Some(Op::Copy(*t)),
                    None => None,
                },
                Op::Copy(s) => cst(*s).map(Op::Const),
                Op::Vec(VecOp::Shuffle(_), _) => {
                    seen.shuffles = true;
                    None
                }
                _ => None,
            };
            if let Some(op) = new {
                inst.op = op;
            }
            let Some(d) = inst.dst else {
                continue;
            };
            // What the block now knows of `d`.
            let (mut copy, mut at, mut value, mut ext) = (NONE, 0, None, NONE);
            match inst.op {
                // `v = v` (alignment no-ops such as `lea esi, [esi+0]`)
                // changes nothing; kept, it would make a state vreg look
                // written.
                Op::Copy(s) if s == d => {
                    no_ops = true;
                    continue;
                }
                Op::Copy(s) => {
                    copy = s;
                    at = versions.get(s as usize).copied().unwrap_or(0);
                    value = cst(s);
                }
                Op::Const(c) => {
                    value = Some(c);
                    if d < NUM_STATE && source != NONE && source >= NUM_STATE {
                        copy = source;
                    }
                    if d >= NUM_STATE && known[d as usize] != EVERYWHERE {
                        folded.push(d);
                    }
                }
                Op::Un(UnOp::I64ExtendI32U | UnOp::I64ExtendI32S, x) if x >= NUM_STATE => ext = x,
                _ => {}
            }
            let i = d as usize;
            if d < NUM_STATE {
                versions[i] += 1;
                extended[i] = ext;
            } else {
                ext = NONE;
            }
            copies[i].in_block = copy;
            if copy != NONE {
                version[i] = at;
            }
            if known[i] != EVERYWHERE {
                known[i] = NOWHERE;
                if let Some(c) = value {
                    known[i] = IN_BLOCK;
                    constant[i] = c;
                }
            }
            if copy != NONE || value.is_some() || ext != NONE {
                touched.push(d);
            }
        }
        change_term_reads(&mut blk.term, |u| {
            *u = resolve(*u, copies, version, &versions);
        });
        // A branch with one target, or on a constant, becomes a jump.
        if let Term::Branch { cond, t, f } = blk.term {
            let to = if t == f {
                Some(t)
            } else if known[cond as usize] != NOWHERE {
                Some(if constant[cond as usize] as u32 != 0 {
                    t
                } else {
                    f
                })
            } else {
                None
            };
            if let Some(to) = to {
                blk.term = Term::Jump(to);
                seen.jumps = true;
            }
        }
        for d in touched.drain(..) {
            let i = d as usize;
            copies[i].in_block = NONE;
            if known[i] == IN_BLOCK {
                known[i] = NOWHERE;
            }
            if d < NUM_STATE {
                extended[i] = NONE;
            }
        }
        if no_ops {
            blk.insts
                .retain(|i| !matches!(i.op, Op::Copy(s) if Some(s) == i.dst));
        }
    }
    for d in folded.drain(..) {
        known[d as usize] = EVERYWHERE;
    }
    seen
}

fn simplify_bin(op: BinOp, a: V, b: V, ca: Option<u64>, cb: Option<u64>) -> Option<Op> {
    use BinOp::*;
    let ca32 = ca.map(|c| c as u32);
    let cb32 = cb.map(|c| c as u32);
    match (op, ca32, cb32) {
        (
            I32Add | I32Sub | I32Or | I32Xor | I32Shl | I32ShrU | I32ShrS | I32Rotl | I32Rotr,
            _,
            Some(0),
        ) => Some(Op::Copy(a)),
        (I32Add | I32Or | I32Xor, Some(0), _) => Some(Op::Copy(b)),
        (I32And, _, Some(u32::MAX)) => Some(Op::Copy(a)),
        (I32And, Some(u32::MAX), _) => Some(Op::Copy(b)),
        (I32And, _, Some(0)) | (I32And, Some(0), _) => Some(Op::Const(0)),
        (I32Mul, _, Some(1)) => Some(Op::Copy(a)),
        (I32Mul, Some(1), _) => Some(Op::Copy(b)),
        (I32Sub | I32Xor, _, _) if a == b => Some(Op::Const(0)),
        (I32And | I32Or, _, _) if a == b => Some(Op::Copy(a)),
        (I32Eq | I32LeU | I32GeU | I32LeS | I32GeS, _, _) if a == b => Some(Op::Const(1)),
        (I32Ne | I32LtU | I32GtU | I32LtS | I32GtS, _, _) if a == b => Some(Op::Const(0)),
        (I32LtU, _, Some(0)) => Some(Op::Const(0)),
        (I32GeU, _, Some(0)) => Some(Op::Const(1)),
        (I64Or | I64Xor | I64Shl | I64ShrU | I64ShrS | I64Add | I64Sub, _, Some(0))
            if cb == Some(0) =>
        {
            Some(Op::Copy(a))
        }
        (I64Add | I64Or | I64Xor, _, _) if ca == Some(0) => Some(Op::Copy(b)),
        (I64And, _, _) if cb == Some(u64::MAX) => Some(Op::Copy(a)),
        (I64And, _, _) if cb == Some(0) || ca == Some(0) => Some(Op::Const(0)),
        (I64Sub | I64Xor, _, _) if a == b => Some(Op::Const(0)),
        _ => None,
    }
}
