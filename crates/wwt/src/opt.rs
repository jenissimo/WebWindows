//! Layer 5 — Optimize.
//!
//! * [`lower_flags`]: replaces `Cond`/`Eflags` reads with direct expressions
//!   when the flag kind is known statically (fusing compare-and-branch), and
//!   with a generic helper call otherwise.
//! * [`simplify`]: constant folding, copy propagation and algebraic
//!   identities.
//! * [`dce`]: whole-function liveness and dead-code elimination, which is
//!   what removes flag computations nobody reads.
//! * [`narrow`]: signed narrow loads and 32-bit multiplies where x86
//!   semantics were spelled out with extensions and 64-bit products.
//!
//! [`analyze`] computes the facts code generation needs: which state vregs
//! are dirty (differ from the CPU struct) at each point and which are live.

use std::collections::HashMap;
use std::rc::Rc;

use crate::abi::flags as fl;
use crate::flags::{self, E};
use crate::ir::*;

mod bits;
mod cfg;
mod copies;
mod fcmp;
mod live;
mod memfwd;
mod narrow;
pub(crate) mod operands;
mod simplify;
mod x87;
mod x87mask;

/// Tables the passes fill per function, kept for the next function on the
/// same thread.
#[derive(Default)]
struct Scratch {
    cfg: cfg::Cfg,
    live: live::Liveness,
    values: simplify::Values,
    tops: x87::TopTable,
    masks: x87mask::Masks,
    copies: copies::StateCopies,
    branches: fcmp::Tables,
    demand: bits::Demand,
    addresses: memfwd::Addresses,
    defs: narrow::Defs,
    /// Instructions of a block being rebuilt.
    insts: Vec<Inst>,
    /// Flag formulas, by condition (none: all flags), kind and mode.
    formulas: HashMap<(Option<Cc>, u32, bool), Rc<E>>,
}

fn with_scratch<R>(run: impl FnOnce(&mut Scratch) -> R) -> R {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = Default::default();
    }
    SCRATCH.with(|s| run(&mut s.borrow_mut()))
}

/// Makes `v` hold `n` times `x`.
fn reset<T: Clone>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

// ---- Flag lowering ---------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Not yet reached by the analysis.
    Top,
    Known(u32),
    Unknown,
}

fn meet(a: Kind, b: Kind) -> Kind {
    match (a, b) {
        (Kind::Top, x) | (x, Kind::Top) => x,
        (Kind::Known(x), Kind::Known(y)) if x == y => Kind::Known(x),
        _ => Kind::Unknown,
    }
}

/// The kind of the flags a block leaves; `None`: the one it was entered with.
fn block_kind_out(b: &Block) -> Option<Kind> {
    if b.term.clobbers_state() {
        return Some(Kind::Unknown);
    }
    let last = b.insts.iter().rev().find(|i| i.dst == Some(FK))?;
    Some(kind_of(&last.op))
}

/// The kind of the flags after `op` writes `FK`.
fn kind_of(op: &Op) -> Kind {
    match op {
        Op::Const(c) => Kind::Known(*c as u32),
        _ => Kind::Unknown,
    }
}

/// Lowers `Cond` and `Eflags` to explicit operations.
pub fn lower_flags(f: &mut Function) {
    let reads = |b: &Block| {
        b.insts
            .iter()
            .any(|i| matches!(i.op, Op::Cond(_) | Op::Eflags))
    };
    if f.blocks.iter().any(reads) {
        with_scratch(|s| {
            s.cfg.build_order(f);
            for (b, kind) in flag_kinds(f, &s.cfg).into_iter().enumerate() {
                if reads(&f.blocks[b]) {
                    lower_block_flags(f, b, kind, s);
                }
            }
        });
    }
}

/// The kind of the flags on entry to each block.
fn flag_kinds(f: &Function, cfg: &cfg::Cfg) -> Vec<Kind> {
    let after: Vec<Option<Kind>> = f.blocks.iter().map(block_kind_out).collect();
    let mut kin = vec![Kind::Top; f.blocks.len()];
    kin[0] = Kind::Unknown;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.order {
            let out = after[b as usize].unwrap_or(kin[b as usize]);
            for &s in cfg.succs(b) {
                let m = meet(kin[s as usize], out);
                if m != kin[s as usize] {
                    kin[s as usize] = m;
                    changed = true;
                }
            }
        }
    }
    kin
}

fn lower_block_flags(f: &mut Function, b: usize, mut k: Kind, s: &mut Scratch) {
    let x64 = f.mode == Mode::X64;
    let (h_eflags, h_cond) = if x64 {
        (Helper::Eflags64, Helper::EvalCond64)
    } else {
        (Helper::Eflags, Helper::EvalCond)
    };
    let insts = std::mem::take(&mut f.blocks[b].insts);
    // Collected apart from the function, which then keeps no spare room.
    let out = &mut s.insts;
    // The formula for a condition, or all flags, of flags of kind `kind`.
    let formulas = &mut s.formulas;
    let mut formula = |cc: Option<Cc>, kind: u32| {
        let e = formulas.entry((cc, kind, x64)).or_insert_with(|| {
            let e = match cc {
                Some(cc) => flags::cond(cc, kind),
                None => flags::eflags(kind),
            };
            Rc::new(if x64 { flags::for_x64(e, kind) } else { e })
        });
        e.clone()
    };
    for inst in insts {
        let cc = match inst.op {
            Op::Cond(cc) if inst.dst.is_some() => Some(cc),
            Op::Eflags if inst.dst.is_some() => None,
            _ => {
                if inst.dst == Some(FK) {
                    k = kind_of(&inst.op);
                }
                out.push(inst);
                continue;
            }
        };
        let op = match (k, cc) {
            (Kind::Known(kind), _) => Op::Copy(emit_expr(f, out, &formula(cc, kind), inst.eip)),
            (_, Some(cc)) => {
                let c = f.new_vreg(Ty::I32);
                out.push(Inst {
                    dst: Some(c),
                    op: Op::Const(cc as u64),
                    eip: inst.eip,
                });
                Op::CallHelper(h_cond, vec![c, FK, FR, FA, FB, FC])
            }
            (_, None) => Op::CallHelper(h_eflags, vec![FK, FR, FA, FB, FC]),
        };
        out.push(Inst { op, ..inst });
    }
    f.blocks[b].insts.reserve_exact(out.len());
    f.blocks[b].insts.append(out);
}

fn emit_expr(f: &mut Function, out: &mut Vec<Inst>, e: &E, eip: u64) -> V {
    let push = |f: &mut Function, op: Op, out: &mut Vec<Inst>| {
        let ty = match &op {
            Op::Bin(b, _, _) => b.result_ty(),
            Op::Un(u, _) => u.result_ty(),
            _ => Ty::I32,
        };
        let v = f.new_vreg(ty);
        out.push(Inst {
            dst: Some(v),
            op,
            eip,
        });
        v
    };
    match e {
        E::Fr => FR,
        E::Fa => FA,
        E::Fb => FB,
        E::Fc => FC,
        E::K(c) => push(f, Op::Const(*c as u64), out),
        E::K64(c) => {
            let v = f.new_vreg(Ty::I64);
            out.push(Inst {
                dst: Some(v),
                op: Op::Const(*c),
                eip,
            });
            v
        }
        E::Bin(op, a, b) => {
            let a = emit_expr(f, out, a, eip);
            let b = emit_expr(f, out, b, eip);
            push(f, Op::Bin(*op, a, b), out)
        }
        E::Un(op, a) => {
            let a = emit_expr(f, out, a, eip);
            push(f, Op::Un(*op, a), out)
        }
    }
}

// ---- Simplification ----------------------------------------------------------

pub(crate) fn fold_bin(op: BinOp, a: u64, b: u64) -> Option<u64> {
    use BinOp::*;
    let (x, y) = (a as u32, b as u32);
    let r32 = |v: u32| Some(v as u64);
    match op {
        I32Add => r32(x.wrapping_add(y)),
        I32Sub => r32(x.wrapping_sub(y)),
        I32Mul => r32(x.wrapping_mul(y)),
        I32And => r32(x & y),
        I32Or => r32(x | y),
        I32Xor => r32(x ^ y),
        I32Shl => r32(x.wrapping_shl(y)),
        I32ShrU => r32(x.wrapping_shr(y)),
        I32ShrS => r32((x as i32).wrapping_shr(y) as u32),
        I32Rotl => r32(x.rotate_left(y & 31)),
        I32Rotr => r32(x.rotate_right(y & 31)),
        I32Eq => r32((x == y) as u32),
        I32Ne => r32((x != y) as u32),
        I32LtS => r32(((x as i32) < (y as i32)) as u32),
        I32LtU => r32((x < y) as u32),
        I32GtS => r32(((x as i32) > (y as i32)) as u32),
        I32GtU => r32((x > y) as u32),
        I32LeS => r32(((x as i32) <= (y as i32)) as u32),
        I32LeU => r32((x <= y) as u32),
        I32GeS => r32(((x as i32) >= (y as i32)) as u32),
        I32GeU => r32((x >= y) as u32),
        I32DivU if y != 0 => r32(x / y),
        I32RemU if y != 0 => r32(x % y),
        I64Add => Some(a.wrapping_add(b)),
        I64Sub => Some(a.wrapping_sub(b)),
        I64Mul => Some(a.wrapping_mul(b)),
        I64And => Some(a & b),
        I64Or => Some(a | b),
        I64Xor => Some(a ^ b),
        I64Shl => Some(a.wrapping_shl(b as u32)),
        I64ShrU => Some(a.wrapping_shr(b as u32)),
        I64ShrS => Some((a as i64).wrapping_shr(b as u32) as u64),
        I64Eq => Some((a == b) as u64),
        I64Ne => Some((a != b) as u64),
        I64LtS => Some(((a as i64) < (b as i64)) as u64),
        I64LtU => Some((a < b) as u64),
        I64GtS => Some(((a as i64) > (b as i64)) as u64),
        I64GtU => Some((a > b) as u64),
        I64LeS => Some(((a as i64) <= (b as i64)) as u64),
        I64LeU => Some((a <= b) as u64),
        I64GeS => Some(((a as i64) >= (b as i64)) as u64),
        I64GeU => Some((a >= b) as u64),
        I64Rotl => Some(a.rotate_left(b as u32 & 63)),
        I64Rotr => Some(a.rotate_right(b as u32 & 63)),
        I64DivU if b != 0 => Some(a / b),
        I64RemU if b != 0 => Some(a % b),
        _ => None,
    }
}

pub(crate) fn fold_un(op: UnOp, a: u64) -> Option<u64> {
    use UnOp::*;
    let x = a as u32;
    Some(match op {
        I32Eqz => (x == 0) as u64,
        I32Clz => x.leading_zeros() as u64,
        I32Ctz => x.trailing_zeros() as u64,
        I32Popcnt => x.count_ones() as u64,
        I32Extend8S => (x as u8 as i8 as i32 as u32) as u64,
        I32Extend16S => (x as u16 as i16 as i32 as u32) as u64,
        I64Eqz => (a == 0) as u64,
        I64ExtendI32S => x as i32 as i64 as u64,
        I64ExtendI32U => x as u64,
        I32WrapI64 => (a as u32) as u64,
        I64Clz => a.leading_zeros() as u64,
        I64Ctz => a.trailing_zeros() as u64,
        I64Popcnt => a.count_ones() as u64,
        I64Extend8S => a as u8 as i8 as i64 as u64,
        I64Extend16S => a as u16 as i16 as i64 as u64,
        I64Extend32S => a as u32 as i32 as i64 as u64,
        _ => return None,
    })
}

/// Constant folding and copy propagation. Temporaries (vregs above
/// [`NUM_STATE`]) have a single definition, so their constants and copies of
/// other temporaries hold function-wide; copies of state vregs hold until the
/// state vreg is redefined within the block.
pub fn simplify(f: &mut Function) {
    with_scratch(|s| {
        simplify::simplify(f, &mut s.values);
    });
    f.remove_unreachable();
}

// ---- Analysis -----------------------------------------------------------------

/// State vregs as a bit mask.
pub type StateMask = u64;

pub fn state_bit(v: V) -> StateMask {
    if v < NUM_STATE {
        1u64 << v
    } else {
        0
    }
}

/// State written back at fault points: everything except the lazy flag
/// state, whose precision at faults we do not guarantee.
pub const FAULT_SYNC: StateMask =
    !(1u64 << FK | 1u64 << FR | 1u64 << FA | 1u64 << FB | 1u64 << FC | 1u64 << CPU);
pub const ALL_STATE: StateMask = !(1u64 << CPU);
/// The bits a state vreg can have.
const STATE_BITS: StateMask = (1u64 << NUM_STATE) - 1;

/// The import slot `v` was loaded from, when block `b` loads it from a
/// constant address (`call [slot]`, `jmp [slot]`).
pub fn slot_of(f: &Function, b: BlockId, v: V) -> Option<u64> {
    let insts = &f.blocks[b as usize].insts;
    let load = insts.iter().rev().find(|i| i.dst == Some(v))?;
    let Op::Load { addr, mem } = &load.op else {
        return None;
    };
    let base = insts.iter().rev().find(|i| i.dst == Some(*addr))?;
    match base.op {
        Op::Const(c) if mem.size == 4 => Some((c as u32).wrapping_add(mem.offset) as u64),
        // x86-64 import slots hold 8 bytes.
        Op::Const(c) if mem.size == 8 => Some(c.wrapping_add(mem.offset as u64)),
        _ => None,
    }
}

/// State written back at the terminator of block `b`, when it writes back
/// state (see `CallAbi`).
pub fn term_sync(f: &Function, b: BlockId) -> StateMask {
    let flags_dead = match &f.blocks[b as usize].term {
        Term::Ret(_) => f.abi.flags_dead_at_ret,
        Term::Call {
            target: CallTarget::Direct(t),
            ..
        } => !f.abi.direct_callee_reads_flags(*t),
        Term::Call {
            target: CallTarget::Indirect(v),
            ..
        } => !f.abi.indirect_callee_reads_flags(slot_of(f, b, *v)),
        // A jump to another function's code: it continues there, and
        // returns to this function's caller. (An exit to the function's own
        // entry is a re-entry at a loop header, see `osr`, where the flags
        // may be live.)
        Term::Exit(t) => *t != f.entry && !f.abi.direct_callee_reads_flags(*t),
        // A tail jump through an import slot (an import stub): the import
        // neither reads the flags (see `indirect_callee_reads_flags`) nor
        // keeps them for its caller (system DLLs follow the C calling
        // convention). Other indirect jumps may stay within the function.
        Term::JmpInd(v) => {
            slot_of(f, b, *v).is_some_and(|s| !f.abi.indirect_callee_reads_flags(Some(s)))
        }
        _ => false,
    };
    if flags_dead {
        FAULT_SYNC
    } else {
        ALL_STATE
    }
}

/// State a call leaves unchanged, which keeps its value across the call
/// instead of being reloaded (see `CallAbi::callee_saved`).
pub fn call_preserved(f: &Function) -> StateMask {
    if f.abi.callee_saved {
        1u64 << EBX | 1u64 << ESI | 1u64 << EDI | 1u64 << EBP
    } else {
        0
    }
}

/// A dense bit set.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BitSet(Words);

/// Sets of most functions fit in place.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Words {
    Few([u64; 2]),
    Many(Box<[u64]>),
}

impl BitSet {
    fn of(words: &[u64]) -> BitSet {
        BitSet(match *words {
            [] => Words::Few([0, 0]),
            [a] => Words::Few([a, 0]),
            [a, b] => Words::Few([a, b]),
            _ => Words::Many(words.into()),
        })
    }
    pub fn contains(&self, i: usize) -> bool {
        let words: &[u64] = match &self.0 {
            Words::Few(w) => w,
            Words::Many(w) => w,
        };
        words[i / 64] >> (i % 64) & 1 != 0
    }
}

/// Facts for code generation.
pub struct Analysis {
    /// Dirty state vregs on entry to each block.
    pub dirty_in: Vec<StateMask>,
    /// Dirty state vregs at the end of each block (before the terminator).
    pub dirty_end: Vec<StateMask>,
    /// Vregs that are live across block boundaries, densely numbered.
    pub dense: Vec<u32>,
    pub global: Vec<V>,
    pub live_in: Vec<BitSet>,
    /// Blocks at whose end all dirty state is live: see `preempt_points`.
    pub preempt: Vec<bool>,
}

impl Analysis {
    pub fn is_live_in(&self, b: BlockId, v: V) -> bool {
        let d = self.dense[v as usize];
        d != u32::MAX && self.live_in[b as usize].contains(d as usize)
    }
    /// State vregs live on entry to a block.
    pub fn state_live_in(&self, b: BlockId) -> StateMask {
        let mut m = 0;
        for v in 0..NUM_STATE {
            if self.is_live_in(b, v) {
                m |= 1u64 << v;
            }
        }
        m
    }
}

/// Dirty state vregs before each instruction of a block, plus at the end.
pub fn dirty_trace(b: &Block, dirty_in: StateMask) -> Vec<StateMask> {
    let mut d = dirty_in;
    let mut out = Vec::with_capacity(b.insts.len() + 1);
    for inst in &b.insts {
        out.push(d);
        if let Some(v) = inst.dst {
            d |= state_bit(v) & ALL_STATE;
        }
    }
    out.push(d);
    out
}

/// Blocks whose edges may get a preemption check in code generation
/// (`codegen::preempt_check`): a thread that has used up its time slice
/// writes its state back there and later resumes at the edge's target, so
/// all dirty state must still be in its vregs at the block's end. These are
/// blocks with a retreating edge in reverse postorder (loop back edges),
/// and in an irreducible function also blocks with an edge into a block
/// with several predecessors, since making it reducible turns edges into
/// loop entries into back edges.
pub fn preempt_points(f: &Function) -> Vec<bool> {
    with_scratch(|s| {
        s.cfg.build(f);
        s.cfg.preempt.clone()
    })
}

pub fn analyze(f: &Function) -> Analysis {
    with_scratch(|s| {
        s.cfg.build(f);
        live::analyze(f, &s.cfg, &mut s.live)
    })
}

/// Removes instructions whose results are never used. Repeats until stable.
pub fn dce(f: &mut Function) -> usize {
    with_scratch(|s| {
        s.cfg.build(f);
        live::dce(f, &s.cfg, &mut s.live)
    })
}

/// Folds `addr + const` into the memory operand's offset when the constant
/// is small, saving an add per access. Only when the base is a temporary
/// (single definition), so that it is still valid at the access.
pub fn fold_address_offsets(f: &mut Function) {
    with_scratch(|s| {
        s.values.collect(f);
        narrow::fold_address_offsets(f, Some(&s.values), &mut s.defs);
    });
}

/// Peepholes that do the same work with narrower WebAssembly:
///
/// * an 8- or 16-bit load whose only use is a sign extension (`movsx`)
///   becomes a signed load;
/// * the low half of a 64-bit product of two extended 32-bit values
///   (`imul`, which computes the full product for its flags) becomes a
///   32-bit multiply; the 64-bit one dies if the flags are unused.
pub fn narrow(f: &mut Function) {
    with_scratch(|s| {
        narrow::fold_address_offsets(f, None, &mut s.defs);
        narrow::narrow(f, &mut s.defs);
    });
}

/// Forwards x87 registers within each block (see the `x87` module).
pub fn forward_x87(f: &mut Function) {
    with_scratch(|s| {
        s.values.collect(f);
        x87::forward_x87(f, &s.values, &mut s.tops);
    });
}

/// Applies a block's updates of the x87 tag and exact-integer masks at once
/// (see the `x87mask` module). Returns how many runs of updates it replaced.
pub fn coalesce_x87_masks(f: &mut Function) -> usize {
    with_scratch(|s| {
        s.values.collect(f);
        x87mask::coalesce_x87_masks(f, &s.values, &mut s.tops, &mut s.masks)
    })
}

/// Reads temporaries instead of the state vregs that hold copies of them
/// (see the `copies` module).
pub fn propagate_state_copies(f: &mut Function) {
    with_scratch(|s| {
        s.cfg.build(f);
        copies::propagate(f, &s.cfg, &mut s.copies, false);
    });
}

/// Replaces operations that change only bits nothing reads (see the `bits`
/// module).
pub fn demanded_bits(f: &mut Function) {
    with_scratch(|s| {
        s.cfg.build(f);
        s.copies.count_defs(f);
        bits::demanded_bits(f, &s.cfg, &s.copies.defs, &mut s.demand);
    });
}

/// Reuses guest loads and stores within each block (see the `memfwd`
/// module). Returns how many loads were replaced.
pub fn forward_memory(f: &mut Function) -> usize {
    with_scratch(|s| {
        s.values.collect(f);
        memfwd::forward_memory(f, &s.values, &mut s.addresses)
    })
}

/// Branches on one floating-point comparison instead of the x87 status word
/// it was copied into (see the `fcmp` module). Returns how many.
pub fn fuse_fcmp(f: &mut Function) -> usize {
    with_scratch(|s| fcmp::fuse_fcmp(f, &mut s.branches))
}

/// Runs the standard pipeline.
pub fn optimize(f: &mut Function, level: u32) {
    lower_flags(f);
    if level == 0 {
        dce(f);
        return;
    }
    with_scratch(|s| s.optimize(f));
}

impl Scratch {
    /// The pipeline after `lower_flags`: each pass as its function above
    /// does it, on tables the passes before it left when those still hold,
    /// and only where `simplify` saw something for it to do.
    fn optimize(&mut self, f: &mut Function) {
        let seen = self.simplify(f, true);
        let x87 = seen.reads & state_bit(FPU_TOP) != 0;
        if x87 && seen.cpu_offsets {
            x87::forward_x87(f, &self.values, &mut self.tops);
        }
        live::dce(f, &self.cfg, &mut self.live);
        if x87 {
            x87mask::coalesce_x87_masks(f, &self.values, &mut self.tops, &mut self.masks);
        }
        let seen = self.simplify(f, false);
        copies::propagate(f, &self.cfg, &mut self.copies, true);
        if seen.f64_compares {
            fcmp::fuse_fcmp(f, &mut self.branches);
            // What it adds has one definition each.
            self.copies.defs.resize(f.vtypes.len(), 1);
        }
        bits::demanded_bits(f, &self.cfg, &self.copies.defs, &mut self.demand);
        self.simplify(f, false);
        if memfwd::forward_memory(f, &self.values, &mut self.addresses) > 0 {
            self.simplify(f, false);
        }
        narrow::fold_address_offsets(f, Some(&self.values), &mut self.defs);
        narrow::narrow(f, &mut self.defs);
        live::dce(f, &self.cfg, &mut self.live);
        f.blocks.shrink_to_fit();
        f.vtypes.shrink_to_fit();
    }

    /// `simplify`, keeping `cfg` up to date. `first`: it was for another
    /// function.
    fn simplify(&mut self, f: &mut Function, first: bool) -> simplify::Seen {
        let seen = simplify::simplify(f, &mut self.values);
        if first || seen.jumps {
            self.cfg.build_order(f);
            if self.cfg.order.len() < f.blocks.len() {
                f.remove_unreachable();
                self.cfg.build_order(f);
            }
            self.cfg.complete(f);
        }
        seen
    }
}

pub fn flag_kind_count() -> u32 {
    fl::NUM_OPS
}
