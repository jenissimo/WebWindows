//! A function's registers: how its code uses them, which local holds each
//! and which values stay on the WebAssembly stack instead.
//!
//! [`Registers::read`] visits every instruction once and keeps what the
//! passes here need of it, a [`Step`]; they go over the code several times.

use wasm_encoder::ValType;

use super::val_type;
use crate::ir::*;
use crate::opt::StateMask;

/// No local.
pub const UNASSIGNED: u32 = u32::MAX;
pub const NO_BLOCK: BlockId = BlockId::MAX;
/// In `Span::block`.
const SEVERAL: BlockId = BlockId::MAX - 1;
/// In `Step::dst`: it writes no register.
const NOTHING: V = V::MAX;
/// In `Vreg::deferred`: it is not.
pub const NOT_DEFERRED: u32 = u32::MAX;
/// In `Span::first_def`: the register has no shared local at this point.
const NOT_SHARING: u32 = u32::MAX;

// `Step::role`: how an instruction takes part in stackifying.
/// Its emission reads its operands once each, in order, with nothing
/// emitted before them.
const IN_ORDER: u8 = 1;
/// The same goes for its last operand, but for what is emitted before.
const LAST: u8 = 2;
/// It is pure: it can be emitted at its use.
const PURE: u8 = 4;
/// It has effects (a load, which may fault): it can be emitted at its use
/// if that emits nothing before reading it.
const EFFECTS: u8 = 8;
/// It is emitted at its use.
const DEFERRED: u8 = 16;
/// The use is the write-back at the block's end (see `Registers::sink`).
const SUNK: u8 = 32;
/// It neither writes state back nor faults.
const QUIET: u8 = 64;
/// It only copies a register or a constant.
const SINKS: u8 = 128;

/// An instruction or terminator as its registers.
#[derive(Clone, Copy)]
struct Step {
    /// The register it writes, or `NOTHING`.
    dst: V,
    /// Where its reads end in `Registers::reads`. They start where those of
    /// the step before end.
    end: u32,
    role: u8,
}

/// The places of a block's first and last step in `Registers::steps`; the
/// last is its terminator.
#[derive(Clone, Copy)]
struct Steps {
    first: u32,
    last: u32,
}

/// Where a register occurs. Places are those of steps.
#[derive(Clone, Copy)]
struct Span {
    /// The only block it occurs in, or `SEVERAL`.
    block: BlockId,
    /// The block with the last definition so far.
    def_block: BlockId,
    last_use: u32,
    /// Where a temporary gets a shared local, until that is released.
    first_def: u32,
    /// The last constant it is defined by.
    value: u32,
    is_const: bool,
    /// Definitions and uses: none, one, or more.
    defs: u8,
    uses: u8,
    /// Defined in several blocks.
    scattered: bool,
    /// Live across a block boundary.
    global: bool,
}

const UNSEEN: Span = Span {
    block: NO_BLOCK,
    def_block: NO_BLOCK,
    last_use: 0,
    first_def: NOT_SHARING,
    value: 0,
    is_const: false,
    defs: 0,
    uses: 0,
    scattered: false,
    global: false,
};

impl Span {
    fn occurs_in(&mut self, b: BlockId) {
        if self.block == NO_BLOCK {
            self.block = b;
        } else if self.block != b {
            self.block = SEVERAL;
        }
    }

    fn used(&mut self, b: BlockId, place: u32) {
        self.occurs_in(b);
        self.last_use = place;
        self.uses = self.uses.saturating_add(1);
    }

    /// Whether it is that of a temporary used once, in its block.
    fn used_once(&self, v: V) -> bool {
        v >= NUM_STATE && self.uses == 1 && !self.global
    }

    fn defined(&mut self, b: BlockId) {
        self.occurs_in(b);
        self.scattered |= self.defs != 0 && self.def_block != b;
        self.def_block = b;
        self.defs = self.defs.saturating_add(1);
    }
}

/// What code generation knows about a register.
#[derive(Clone, Copy)]
pub struct Vreg {
    pub local: u32,
    /// The block of a temporary with one definition, which dominates its
    /// uses; `NO_BLOCK` for the other registers.
    pub def_block: BlockId,
    /// The value, for those defined by an i32 constant.
    pub value: Option<u32>,
    /// Upper bound of those values that have one (masks, shifts,
    /// zero-extending loads), else u32::MAX.
    pub max: u32,
    /// The last of its entries in `Tables::alias` and in `Tables::facts`, as
    /// index + 1.
    pub alias: u32,
    pub fact: u32,
    /// When it was last defined (see `FnGen::now`), for registers whose
    /// definitions end what was known.
    pub since: u32,
    /// For one that is emitted at its use, the instruction in the block that
    /// defines it.
    pub deferred: u32,
    /// Live across a block boundary.
    pub global: bool,
    /// A temporary that one instruction uses, in its block.
    pub used_once: bool,
}

/// Kinds of instructions in a function.
#[derive(Clone, Copy, Default)]
pub struct Occurs {
    pub calls: bool,
    /// Stores of one value, and of a range.
    pub stores: bool,
    pub range_stores: bool,
    /// `Op::RoundPc`.
    pub rounds: bool,
}

/// The function's locals, as runs of one type.
#[derive(Default)]
pub struct Locals {
    pub runs: Vec<(u32, ValType)>,
    /// How many there are, without the parameter.
    count: u32,
}

impl Locals {
    /// Adds a local. The parameter is local 0.
    pub fn add(&mut self, t: ValType) -> u32 {
        match self.runs.last_mut() {
            Some((n, last)) if *last == t => *n += 1,
            _ => self.runs.push((1, t)),
        }
        self.count += 1;
        self.count
    }
}

#[derive(Default)]
pub struct Registers {
    /// After an empty one, the blocks' steps.
    steps: Vec<Step>,
    reads: Vec<V>,
    blocks: Vec<Steps>,
    spans: Vec<Span>,
    /// Reads of temporaries by blocks that did not define them before.
    exposed: Vec<(V, BlockId)>,
    pub occurs: Occurs,
    pub vregs: Vec<Vreg>,
    pub locals: Locals,
    /// Free locals of each `Ty`.
    pools: [Vec<u32>; 5],
    /// Temporaries whose last use is the current step, by first definition.
    done: Vec<(u32, V)>,
    /// For `Stackifier::claim`.
    unclaimed: Vec<Reads>,
    /// The state that is written back without a local, with the instruction
    /// that defines it, in the order of the blocks (see `sink`).
    sunk: Vec<(BlockId, V, u32)>,
}

/// What `Registers::assign` has to know about write-backs.
pub struct WriteBacks<F> {
    /// The state a block writes back at its end, of which nothing reads the
    /// locals after that.
    pub last: F,
    /// Whether every load and store can write state back, to fault. Without it
    /// a store to a page with code still can, but nobody relies on the
    /// registers then (see `Function::faults_precisely`).
    pub checks: bool,
}

impl Registers {
    /// Reads the code of `f`.
    pub fn read(&mut self, f: &Function) {
        self.steps.clear();
        self.steps.push(Step {
            dst: NOTHING,
            end: 0,
            role: 0,
        });
        self.reads.clear();
        self.blocks.clear();
        self.spans.clear();
        self.spans.resize(f.vtypes.len(), UNSEEN);
        self.exposed.clear();
        self.occurs = Occurs::default();
        for (b, block) in f.blocks.iter().enumerate() {
            let steps = self.read_block(b as BlockId, block);
            self.blocks.push(steps);
        }
    }

    /// Adapts what `read` found to `f`, the same function after
    /// `osr::add_reentry`: block 0 is new, as are those after the moved
    /// entry, which comes after the blocks there were.
    pub fn reenter(&mut self, f: &Function) {
        let moved = self.blocks.len() as BlockId;
        for span in &mut self.spans {
            for b in [&mut span.block, &mut span.def_block] {
                if *b == 0 {
                    *b = moved;
                }
            }
        }
        self.spans.resize(f.vtypes.len(), UNSEEN);
        self.blocks.push(self.blocks[0]);
        self.blocks[0] = self.read_block(0, &f.blocks[0]);
        for b in moved + 1..f.blocks.len() as BlockId {
            let steps = self.read_block(b, &f.blocks[b as usize]);
            self.blocks.push(steps);
        }
    }

    fn read_block(&mut self, b: BlockId, block: &Block) -> Steps {
        let Registers {
            steps,
            reads,
            spans,
            exposed,
            occurs,
            ..
        } = self;
        let first = steps.len() as u32;
        let mut read = |v: V, place: usize, spans: &mut [Span]| {
            let span = &mut spans[v as usize];
            span.used(b, place as u32);
            if v >= NUM_STATE && span.def_block != b {
                exposed.push((v, b));
            }
            reads.push(v);
            reads.len() as u32
        };
        let mut end = steps[steps.len() - 1].end;
        for inst in &block.insts {
            let place = steps.len();
            let mut buf = [0; 3];
            let (ops, role) = operands(&inst.op, &mut buf);
            for &v in ops {
                end = read(v, place, spans);
            }
            match inst.op {
                _ if role & (PURE | EFFECTS) != 0 => {}
                Op::MemCopy { .. } | Op::MemFill { .. } => occurs.range_stores = true,
                Op::Store { .. }
                | Op::StoreIf { .. }
                | Op::AtomicRmw { .. }
                | Op::AtomicCmpxchg { .. } => occurs.stores = true,
                Op::RoundPc { .. } => occurs.rounds = true,
                _ => {}
            }
            if let Some(d) = inst.dst {
                let span = &mut spans[d as usize];
                span.defined(b);
                if let Op::Const(c) = inst.op {
                    span.value = c as u32;
                    span.is_const = true;
                }
            }
            steps.push(Step {
                dst: inst.dst.unwrap_or(NOTHING),
                end,
                role,
            });
        }
        let last = steps.len();
        for v in block.term.uses() {
            end = read(v, last, spans);
        }
        steps.push(Step {
            dst: NOTHING,
            end,
            role: match block.term {
                Term::Branch { .. } => IN_ORDER,
                _ => 0,
            },
        });
        occurs.calls |= block.term.clobbers_state();
        Steps {
            first,
            last: last as u32,
        }
    }

    /// Reads of temporaries by blocks that did not define them before.
    pub fn exposed(&self) -> &[(V, BlockId)] {
        &self.exposed
    }

    /// The only block that defines `v`, if there is one.
    pub fn defined_in(&self, v: V) -> Option<BlockId> {
        let span = &self.spans[v as usize];
        (!span.scattered).then_some(span.def_block)
    }

    /// Gives every register a local and decides which instructions are
    /// emitted at their use. `global` are the registers live across a block
    /// boundary. Temporaries that live within one block share locals (per
    /// type) once their last use has passed; state and the other
    /// temporaries get dedicated ones.
    pub fn assign(
        &mut self,
        f: &Function,
        global: &[V],
        write_backs: WriteBacks<impl Fn(BlockId) -> StateMask>,
    ) {
        let Registers {
            steps,
            reads,
            blocks,
            spans,
            vregs,
            locals,
            pools,
            done,
            unclaimed,
            sunk,
            ..
        } = self;
        sunk.clear();
        locals.runs.clear();
        locals.count = 0;
        pools.iter_mut().for_each(Vec::clear);
        vregs.clear();
        vregs.reserve(spans.len());
        for &v in global {
            spans[v as usize].global = true;
        }
        for (v, (span, &ty)) in spans.iter().zip(&f.vtypes).enumerate() {
            let temporary = v as V >= NUM_STATE;
            let local = if v as V == CPU {
                0
            } else if span.block == NO_BLOCK || temporary && span.block != SEVERAL && !span.global {
                UNASSIGNED
            } else {
                locals.add(val_type(ty))
            };
            let def_block = if temporary && span.defs == 1 {
                span.def_block
            } else {
                NO_BLOCK
            };
            vregs.push(Vreg {
                local,
                def_block,
                value: (def_block != NO_BLOCK && ty == Ty::I32 && span.is_const)
                    .then_some(span.value),
                max: u32::MAX,
                alias: 0,
                fact: 0,
                since: 0,
                deferred: NOT_DEFERRED,
                global: span.global,
                used_once: span.used_once(v as V),
            });
        }
        for (id, b) in blocks.iter().enumerate() {
            let id = id as BlockId;
            let first_sunk = sunk.len();
            let last = (write_backs.last)(id);
            if last != 0 {
                sink(
                    steps,
                    reads,
                    spans,
                    (id, *b),
                    last,
                    write_backs.checks,
                    sunk,
                );
            }
            for place in b.first..=b.last {
                let before = steps[place as usize - 1].end as usize;
                let Step { dst, end, .. } = steps[place as usize];
                // A local whose last use is this instruction is free for its
                // result: operands are read first.
                for &v in &reads[before..end as usize] {
                    let span = &mut spans[v as usize];
                    if span.last_use == place && span.first_def != NOT_SHARING {
                        done.push((std::mem::replace(&mut span.first_def, NOT_SHARING), v));
                    }
                }
                // Free them in the order the temporaries were defined.
                if done.len() > 1 {
                    done.sort_unstable();
                }
                for (_, v) in done.drain(..) {
                    pools[f.vtypes[v as usize] as usize].push(vregs[v as usize].local);
                }
                if dst == NOTHING || vregs[dst as usize].local != UNASSIGNED {
                    continue;
                }
                let ty = f.vtypes[dst as usize];
                let pool = &mut pools[ty as usize];
                let local = pool.pop().unwrap_or_else(|| locals.add(val_type(ty)));
                vregs[dst as usize].local = local;
                let span = &mut spans[dst as usize];
                if span.last_use > place {
                    span.first_def = place;
                } else {
                    pool.push(local);
                }
            }
            for &(.., k) in &sunk[first_sunk..] {
                let place = (b.first + k) as usize;
                for &v in &reads[steps[place - 1].end as usize..steps[place].end as usize] {
                    if std::mem::replace(&mut spans[v as usize].first_def, NOT_SHARING)
                        != NOT_SHARING
                    {
                        pools[f.vtypes[v as usize] as usize].push(vregs[v as usize].local);
                    }
                }
            }
            let mut stack = Stackifier {
                steps: &mut *steps,
                reads: &*reads,
                spans: &*spans,
                vregs: &mut *vregs,
                unclaimed: &mut *unclaimed,
                first: b.first as usize,
                strict: f.protected,
            };
            for user in (b.first as usize..=b.last as usize).rev() {
                if stack.steps[user].role & DEFERRED == 0 {
                    stack.claim(user);
                }
            }
        }
    }

    /// Whether instruction `k` of block `b` is emitted at its use.
    pub fn is_deferred(&self, b: BlockId, k: usize) -> bool {
        self.steps[self.blocks[b as usize].first as usize + k].role & DEFERRED != 0
    }

    /// Whether block `b`'s write-back reads state where it was defined
    /// (`sunk`) or, after it, from its local again.
    pub fn write_back(&mut self, b: BlockId, sunk: bool) {
        let first = self.sunk.partition_point(|s| s.0 < b);
        for &(block, v, k) in &self.sunk[first..] {
            if block != b {
                break;
            }
            self.vregs[v as usize].deferred = if sunk { k } else { NOT_DEFERRED };
        }
    }
}

/// Finds the state among `rest` whose last definition in `block` only copies
/// a register or a constant. The write-back at the block's end takes it from
/// there, saving a local.set/local.get pair: V8 inlines by the length of a
/// function's code.
fn sink(
    steps: &mut [Step],
    reads: &[V],
    spans: &mut [Span],
    (block, b): (BlockId, Steps),
    mut rest: StateMask,
    checks: bool,
    sunk: &mut Vec<(BlockId, V, u32)>,
) {
    let state_bit = |v: V| if v < NUM_STATE { 1u64 << v } else { 0 };
    // The state defined after the current step.
    let mut defined = 0;
    let first = sunk.len();
    for place in (b.first as usize..=b.last as usize).rev() {
        if rest == 0 {
            break;
        }
        let Step { dst, end, role } = steps[place];
        let operands = &reads[steps[place - 1].end as usize..end as usize];
        if dst != NOTHING && dst < NUM_STATE {
            let bit = state_bit(dst);
            let source = match operands {
                _ if rest & bit == 0 || role & SINKS == 0 => false,
                [] => true,
                &[v] if v < NUM_STATE => defined & state_bit(v) == 0,
                &[v] => spans[v as usize].defs == 1 && !spans[v as usize].used_once(v),
                _ => false,
            };
            if source {
                steps[place].role |= DEFERRED | SUNK;
                sunk.push((block, dst, place as u32 - b.first));
                if let &[v] = operands {
                    spans[v as usize].last_use = b.last;
                }
            }
            rest &= !bit;
            defined |= bit;
        }
        if place != b.last as usize {
            if role & (PURE | QUIET) == 0 && (role & (EFFECTS | LAST) == 0 || checks) {
                rest = 0;
            }
        }
        for &v in operands {
            rest &= !state_bit(v);
        }
    }
    sunk[first..].reverse();
}

// A temporary used once, in the same block, by an instruction that reads
// its operands straight from locals in order, can stay on the WebAssembly
// stack: its instruction is emitted where the use reads it instead of
// before, saving a local.set/local.get pair. Over half of a module's
// instructions were local.get/set; fewer instructions compile faster and run
// faster before the engine optimizes them. The producers of a use's operands
// must be the instructions right before it, in operand order (so nothing is
// reordered), and a producer with effects (a load, which may fault) only
// when the use emits nothing before reading it.
struct Stackifier<'a> {
    steps: &'a mut [Step],
    reads: &'a [V],
    spans: &'a [Span],
    vregs: &'a mut [Vreg],
    /// Operands whose producers may be claimed yet, innermost last. Such an
    /// expression can be as long as the block.
    unclaimed: &'a mut Vec<Reads>,
    /// The block's first step.
    first: usize,
    /// What an expression that has to be pure is made of is pure as well. In
    /// protected mode a load inside a store's value would otherwise come after
    /// the store's page check, and use the same scratch locals.
    strict: bool,
}

/// A run of `Registers::reads`.
struct Reads {
    start: u32,
    end: u32,
    /// The roles of the producers that can be emitted there.
    accepts: u8,
}

impl Stackifier<'_> {
    /// Defers the producers of `user`'s operands, last operand first, among
    /// the instructions just before it, and likewise those of theirs.
    fn claim(&mut self, user: usize) {
        // The first of the instructions claimed so far.
        let mut cursor = user;
        self.operands_of(user, PURE | EFFECTS);
        while let Some(reads) = self.unclaimed.last_mut() {
            while cursor != self.first && self.steps[cursor - 1].role & SUNK != 0 {
                cursor -= 1;
            }
            if reads.start == reads.end || cursor == self.first {
                self.unclaimed.pop();
                continue;
            }
            let v = self.reads[reads.end as usize - 1];
            let producer = &mut self.steps[cursor - 1];
            if producer.dst != v
                || !self.spans[v as usize].used_once(v)
                || producer.role & DEFERRED != 0
                || producer.role & reads.accepts == 0
            {
                self.unclaimed.pop();
                continue;
            }
            producer.role |= DEFERRED;
            reads.end -= 1;
            cursor -= 1;
            let accepts = if self.strict {
                reads.accepts
            } else {
                PURE | EFFECTS
            };
            self.vregs[v as usize].deferred = (cursor - self.first) as u32;
            self.operands_of(cursor, accepts);
        }
    }

    /// Adds the operands of `user` that its emission reads in order, if
    /// producers of the kinds `allowed` can be emitted there.
    fn operands_of(&mut self, user: usize, allowed: u8) {
        let Step { end, role, .. } = self.steps[user];
        let (start, accepts) = if role & IN_ORDER != 0 {
            (self.steps[user - 1].end, PURE | EFFECTS)
        } else if role & LAST != 0 {
            (end - 1, PURE)
        } else {
            return;
        };
        self.unclaimed.push(Reads {
            start,
            end,
            accepts: accepts & allowed,
        });
    }
}

/// The operands of `op` in the order its emission reads them, if it reads
/// each once and nothing is emitted before them.
pub fn in_order<'a>(op: &'a Op, buf: &'a mut [V; 3]) -> Option<&'a [V]> {
    let (operands, role) = operands(op, buf);
    (role & IN_ORDER != 0).then_some(operands)
}

/// The registers `op` reads, those its emission reads in order in that
/// order, and its role in stackifying. `buf` holds them when the operation
/// does not keep them as a list itself.
#[inline(always)]
fn operands<'a>(op: &'a Op, buf: &'a mut [V; 3]) -> (&'a [V], u8) {
    let (n, role) = match op {
        Op::Const(_) => (0, PURE | SINKS),
        Op::Copy(a) => {
            buf[0] = *a;
            (1, IN_ORDER | PURE | SINKS)
        }
        Op::Un(_, a) => {
            buf[0] = *a;
            (1, IN_ORDER | PURE)
        }
        Op::Bin(op, a, b) => {
            buf[0] = *a;
            buf[1] = *b;
            let role = if op.can_trap() { EFFECTS } else { PURE };
            (2, IN_ORDER | role)
        }
        Op::Select { cond, t, f } => {
            *buf = [*t, *f, *cond];
            (3, IN_ORDER | PURE)
        }
        Op::Load { addr, mem } => {
            buf[0] = *addr;
            (1, if mem.atomic { 0 } else { EFFECTS })
        }
        // The value is read after the address checks.
        Op::Store { addr, val, mem } => {
            buf[0] = *addr;
            buf[1] = *val;
            (2, if mem.atomic && mem.size > 1 { 0 } else { LAST })
        }
        Op::SmcBarrier(a) => {
            buf[0] = *a;
            (1, 0)
        }
        Op::AtomicRmw {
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
            (2, 0)
        }
        Op::StoreIf {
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
            (3, 0)
        }
        Op::CallHelper(_, args) => return (args, 0),
        Op::Vec(_, args) => return (args, QUIET),
        Op::Cond(_) | Op::Eflags | Op::Fence | Op::CheckFetch { .. } => (0, 0),
    };
    (&buf[..n], role)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATE: StateMask = 1 << EAX | 1 << ECX | 1 << EDX;

    /// The state of block 0 that `code` leaves to the write-back at its end.
    fn sunk(checks: bool, code: impl FnOnce(&mut dyn FnMut(Option<V>, Op) -> V)) -> Vec<(V, u32)> {
        let mut f = Function::new(0x1000);
        f.new_block(0x1000);
        code(&mut |dst, op| {
            let dst = dst.unwrap_or_else(|| f.new_vreg(Ty::I32));
            f.blocks[0].insts.push(Inst {
                dst: (!matches!(op, Op::Store { .. })).then_some(dst),
                op,
                eip: 0x1000,
            });
            dst
        });
        f.blocks[0].term = Term::Exit(0x2000);
        let mut regs = Registers::default();
        regs.read(&f);
        let last = |_| STATE;
        regs.assign(&f, &[], WriteBacks { last, checks });
        for (k, inst) in f.blocks[0].insts.iter().enumerate() {
            let left = regs
                .sunk
                .contains(&(0, inst.dst.unwrap_or(NOTHING), k as u32));
            assert!(!left || regs.is_deferred(0, k));
        }
        regs.sunk.iter().map(|&(_, v, k)| (v, k)).collect()
    }

    #[test]
    fn the_last_write_back_takes_copies_from_their_source() {
        let mem = Mem::guest(4);
        let load = |addr| Op::Load { addr, mem };
        let sum = |v| Op::Bin(BinOp::I32Add, v, v);
        let code = |inst: &mut dyn FnMut(Option<V>, Op) -> V| {
            let t = inst(None, load(ESP));
            inst(Some(EAX), Op::Copy(t));
            inst(Some(ECX), Op::Const(5));
            inst(None, sum(t));
            inst(None, load(ESP));
        };
        assert_eq!(sunk(false, code), [(EAX, 1), (ECX, 2)]);
        // The load after them can fault and writes them back.
        assert_eq!(sunk(true, code), []);
        let read_later = |inst: &mut dyn FnMut(Option<V>, Op) -> V| {
            let t = inst(None, load(ESP));
            inst(Some(EAX), Op::Copy(t));
            inst(Some(ECX), Op::Copy(EAX));
            inst(None, sum(t));
        };
        assert_eq!(sunk(false, read_later), [(ECX, 2)]);
        let source_changes = |inst: &mut dyn FnMut(Option<V>, Op) -> V| {
            inst(Some(ECX), Op::Copy(EAX));
            inst(Some(EAX), Op::Const(1));
            inst(Some(EDX), sum(EAX));
        };
        assert_eq!(sunk(false, source_changes), []);
        // It would move the local, not save one.
        let used_once = |inst: &mut dyn FnMut(Option<V>, Op) -> V| {
            let t = inst(None, load(ESP));
            inst(Some(EAX), Op::Copy(t));
        };
        assert_eq!(sunk(false, used_once), []);
    }

    #[test]
    fn a_source_keeps_its_local_until_the_write_back() {
        let mut f = Function::new(0x1000);
        f.new_block(0x1000);
        let (t, u) = (f.new_vreg(Ty::I32), f.new_vreg(Ty::I32));
        let sum = |v| Op::Bin(BinOp::I32Add, v, v);
        for (dst, op) in [
            (t, sum(ESP)),
            (EAX, Op::Copy(t)),
            (ECX, sum(t)),
            (u, sum(ESP)),
            (EDX, sum(u)),
        ] {
            let (dst, eip) = (Some(dst), 0x1000);
            f.blocks[0].insts.push(Inst { dst, op, eip });
        }
        let mut regs = Registers::default();
        regs.read(&f);
        let local = |regs: &Registers, v: V| regs.vregs[v as usize].local;
        let (last, checks) = (|_| 0, false);
        regs.assign(&f, &[], WriteBacks { last, checks });
        assert_eq!(local(&regs, t), local(&regs, u));
        let last = |_| STATE;
        regs.read(&f);
        regs.assign(&f, &[], WriteBacks { last, checks });
        assert_ne!(local(&regs, t), local(&regs, u));
        assert_eq!(regs.vregs[EAX as usize].deferred, NOT_DEFERRED);
        regs.write_back(0, true);
        assert_eq!(regs.vregs[EAX as usize].deferred, 1);
        regs.write_back(0, false);
        assert_eq!(regs.vregs[EAX as usize].deferred, NOT_DEFERRED);
    }

    #[test]
    fn operands_are_those_the_operation_uses() {
        let mem = Mem::native(4, 0);
        let mut atomic = mem;
        atomic.atomic = true;
        for op in [
            Op::Const(7),
            Op::Copy(100),
            Op::Un(UnOp::I32Eqz, 100),
            Op::Bin(BinOp::I32Add, 100, 101),
            Op::Bin(BinOp::I32DivU, 100, 101),
            Op::Select {
                cond: 100,
                t: 101,
                f: 102,
            },
            Op::Load { addr: 100, mem },
            Op::Store {
                addr: 100,
                val: 101,
                mem,
            },
            Op::Store {
                addr: 100,
                val: 101,
                mem: atomic,
            },
            Op::StoreIf {
                cond: 100,
                addr: 101,
                val: 102,
                mem,
            },
            Op::AtomicRmw {
                op: RmwOp::Add,
                addr: 100,
                val: 101,
                mem: atomic,
            },
            Op::AtomicCmpxchg {
                addr: 100,
                expected: 101,
                new: 102,
                mem: atomic,
            },
            Op::MemCopy {
                dst: 100,
                src: 101,
                len: 102,
            },
            Op::MemFill {
                dst: 100,
                val: 101,
                len: 102,
            },
            Op::MemFillPattern {
                dst: 100,
                val: 101,
                len: 102,
                size: 2,
            },
            Op::CallHelper(Helper::EvalCond, vec![100, 101, 102, 103, 104]),
            Op::RoundPc {
                single: 100,
                value: 101,
            },
            Op::SmcBarrier(100),
            Op::CheckFetch { size: 5 },
            Op::FaultIf {
                cond: 100,
                code: 0,
                info: 101,
            },
        ] {
            let mut buf = [0; 3];
            let mut ours = operands(&op, &mut buf).0.to_vec();
            ours.sort_unstable();
            assert_eq!(ours, op.uses().into_iter().collect::<Vec<V>>(), "{op:?}");
        }
    }
}
