//! What functions may assume about the flags across calls and returns.
//!
//! Lazy flag state is written back before a call, in case the callee reads
//! it, and before a return, in case the caller does. That holds of almost
//! no compiled C, where leaving it out often saves the flag computations
//! themselves. Whether a function needs the flags on entry depends on the
//! functions it calls, so this takes all of a module's functions together:
//! [`Flow`] is the part of each that matters.

use std::collections::HashSet;

use crate::hash::IntMap;
use crate::ir::*;
use crate::opt;

const FLAGS: usize = FLAG_STATE.len();
const ALL_FLAGS: u32 = (1 << FLAGS) - 1;

fn flags_of(uses: Uses) -> u32 {
    uses.into_iter().map(flag).sum()
}

/// The bit of a lazy flag vreg, none for other vregs.
fn flag(v: V) -> u32 {
    let k = FLAG_STATE.iter().position(|&f| f == v);
    k.map_or(0, |k| 1 << k)
}

/// How the flags pass through the blocks of a function (lifted, with its
/// condition reads lowered).
#[derive(Default)]
pub struct Flow {
    /// By block: a set of `FLAGS` bits for the flags its start needs when its
    /// end needs none, then one for each flag, for what its start needs when
    /// its end needs that flag. The needs of several flags at the end add up.
    through: Vec<u32>,
    /// By block: what needs all flags at its end besides its successors.
    leaves: Vec<Leave>,
    /// The successors of block b: `successors[starts[b]..starts[b + 1]]`.
    /// None after calls, whose callee sets the flags.
    starts: Vec<u32>,
    successors: Vec<BlockId>,
    /// The blocks that can be reached, those before a block after it.
    postorder: Vec<BlockId>,
    /// The blocks calls continue at, with the function called, `None` for
    /// one that is not known.
    calls: Vec<(BlockId, Option<u32>)>,
    /// The functions left for.
    exits: Vec<u32>,
    /// Whether an indirect jump that is no import stub leaves the function.
    jumps_anywhere: bool,
}

/// Where a block leaves its function.
#[derive(Clone, Copy)]
enum Leave {
    /// Nowhere, or to code that does not read the flags.
    Quiet,
    /// To code that may read them.
    Reader,
    Return,
    /// To this function of the module.
    To(u32),
}

impl Flow {
    /// `index` has the module's functions by entry. `reading_slots` are the
    /// import slots of functions that read the flags.
    pub fn new(f: &Function, index: &IntMap<u64, u32>, reading_slots: &HashSet<u64>) -> Flow {
        let mut flow = Flow::default();
        // From the end: the flag an instruction sets, whether it reads its
        // operands even if that flag is not needed, and the flags it reads.
        let mut steps: Vec<(u32, bool, u32)> = vec![];
        for (b, block) in f.blocks.iter().enumerate() {
            steps.clear();
            for inst in block.insts.iter().rev() {
                let sets = inst.dst.map_or(0, flag);
                let reads = match inst.op {
                    // These name the flag state implicitly.
                    Op::Cond(_) | Op::Eflags => ALL_FLAGS,
                    _ => flags_of(inst.op.uses()),
                };
                if sets | reads != 0 {
                    let always = sets == 0 || inst.op.has_side_effects() || inst.op.may_fault();
                    steps.push((sets, always, reads));
                }
            }
            let at_end = flags_of(block.term.uses());
            let start_needs = |needed: u32| {
                let step = |needed: u32, &(sets, always, reads): &(u32, bool, u32)| {
                    let reads = if always || needed & sets != 0 {
                        reads
                    } else {
                        0
                    };
                    needed & !sets | reads
                };
                steps.iter().fold(needed | at_end, step)
            };
            let each = (0..FLAGS).map(|k| start_needs(1 << k) << (FLAGS * (k + 1)));
            flow.through
                .push(each.fold(start_needs(0), |all, one| all | one));

            flow.starts.push(flow.successors.len() as u32);
            if !matches!(block.term, Term::Call { .. }) {
                flow.successors.extend(block.term.successors());
            }
            let leave = flow.leave(f, b as BlockId, index, reading_slots);
            flow.leaves.push(leave);
        }
        flow.starts.push(flow.successors.len() as u32);
        flow.postorder = f.rpo();
        flow.postorder.reverse();
        flow.through.shrink_to_fit();
        flow.leaves.shrink_to_fit();
        flow.starts.shrink_to_fit();
        flow.successors.shrink_to_fit();
        flow
    }

    /// Where block `b` leaves (see `opt::term_sync`), noting the calls and
    /// jumps.
    fn leave(
        &mut self,
        f: &Function,
        b: BlockId,
        index: &IntMap<u64, u32>,
        reading_slots: &HashSet<u64>,
    ) -> Leave {
        let function = |entry: u64| index.get(&entry).copied();
        let import = |slot: u64| match reading_slots.contains(&slot) {
            true => Leave::Reader,
            false => Leave::Quiet,
        };
        match f.blocks[b as usize].term {
            Term::Ret(_) => Leave::Return,
            Term::Call {
                target: CallTarget::Direct(t),
                cont,
                ..
            } => {
                let callee = function(t);
                if callee.is_some() {
                    self.calls.push((cont, callee));
                }
                callee.map_or(Leave::Reader, Leave::To)
            }
            Term::Call {
                target: CallTarget::Indirect(v),
                cont,
                ..
            } => match opt::slot_of(f, b, v) {
                Some(slot) => import(slot),
                None => {
                    self.calls.push((cont, None));
                    Leave::Quiet
                }
            },
            Term::Exit(t) => {
                self.exits.extend(function(t));
                match function(t) {
                    Some(i) if t != f.entry => Leave::To(i),
                    _ => Leave::Reader,
                }
            }
            Term::JmpInd(v) => match opt::slot_of(f, b, v) {
                Some(slot) => import(slot),
                None => {
                    self.jumps_anywhere = true;
                    Leave::Reader
                }
            },
            // The flags are not precise at faults.
            Term::Fault { .. } => Leave::Quiet,
            ref term if term.syncs() => Leave::Reader,
            _ => Leave::Quiet,
        }
    }

    /// The flags needed at the start of each block, when the functions
    /// `needing` need them on entry and unless `dead_at_ret` returns do too.
    fn needed(&self, needing: &[bool], dead_at_ret: bool) -> Vec<u8> {
        let mut needed = vec![0u8; self.through.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &self.postorder {
                let b = b as usize;
                let read = match self.leaves[b] {
                    Leave::Quiet => false,
                    Leave::Reader => true,
                    Leave::Return => !dead_at_ret,
                    Leave::To(i) => needing[i as usize],
                };
                let mut at_end = if read { ALL_FLAGS } else { 0 };
                for &s in &self.successors[self.starts[b] as usize..self.starts[b + 1] as usize] {
                    at_end |= needed[s as usize] as u32;
                }
                let mut at_start = self.through[b];
                for k in (0..FLAGS).filter(|k| at_end >> k & 1 != 0) {
                    at_start |= self.through[b] >> (FLAGS * (k + 1));
                }
                let at_start = (at_start & ALL_FLAGS) as u8;
                changed |= needed[b] != at_start;
                needed[b] = at_start;
            }
        }
        needed
    }
}

/// By function: whether it needs the flags on entry, and whether nobody
/// reads those it returns with, so that it need not write them back.
///
/// A program's functions are called by the program itself or by system
/// code, which never reads the flags after a call. A DLL's are also called
/// by other modules, whose reads are not seen here: `outside` tells which
/// functions those can reach. They keep the flags they return with, as do
/// functions the module never calls itself.
///
/// Functions that need the flags are found from the optimistic start (none)
/// by adding those that do until nothing changes, so one that needs them
/// only through its own callees is found as well; returns likewise, from all
/// of them unread, until no caller reads the flags after a call to a
/// function assumed not to write them back.
pub fn prove(flows: &[Flow], outside: Option<&[bool]>) -> (Vec<bool>, Vec<bool>) {
    let n = flows.len();
    let mut callers: Vec<Vec<u32>> = vec![vec![]; n];
    for (i, flow) in flows.iter().enumerate() {
        let called = flow.calls.iter().filter_map(|&(_, callee)| callee);
        for callee in called.chain(flow.exits.iter().copied()) {
            callers[callee as usize].push(i as u32);
        }
    }
    let mut needing = vec![false; n];
    let mut dead_at_ret = vec![true; n];
    let mut needed: Vec<Vec<u8>> = vec![vec![]; n];
    let mut queued = vec![true; n];
    let mut work: Vec<usize> = (0..n).collect();
    loop {
        while let Some(i) = work.pop() {
            queued[i] = false;
            needed[i] = flows[i].needed(&needing, dead_at_ret[i]);
            if needed[i][0] != 0 && !needing[i] {
                needing[i] = true;
                for &c in &callers[i] {
                    if !std::mem::replace(&mut queued[c as usize], true) {
                        work.push(c as usize);
                    }
                }
            }
        }
        // Whose returns are observed: callees of calls whose continuation
        // needs the flags, and, through tail jumps, the functions those
        // leave through. (Calls and jumps through import slots reach other
        // modules, whose returns are not decided here.)
        let mut observed: Vec<bool> = match outside {
            None => vec![false; n],
            Some(outside) => {
                let uncalled = callers.iter().map(|c| c.is_empty());
                outside.iter().zip(uncalled).map(|(&o, u)| o || u).collect()
            }
        };
        let mut any = false;
        for (flow, needed) in flows.iter().zip(&needed) {
            for &(cont, callee) in &flow.calls {
                if needed[cont as usize] != 0 {
                    match callee {
                        Some(callee) => observed[callee as usize] = true,
                        None => any = true,
                    }
                }
            }
        }
        let mut stack: Vec<usize> = (0..n).filter(|&i| observed[i]).collect();
        while let Some(i) = stack.pop() {
            any |= flows[i].jumps_anywhere;
            for &j in &flows[i].exits {
                if !std::mem::replace(&mut observed[j as usize], true) {
                    stack.push(j as usize);
                }
            }
        }
        // A function whose returns now keep the flags may pass its
        // caller's on to its callees: look at it again.
        for i in 0..n {
            if (observed[i] || any) && dead_at_ret[i] {
                dead_at_ret[i] = false;
                queued[i] = true;
                work.push(i);
            }
        }
        if work.is_empty() {
            return (needing, dead_at_ret);
        }
    }
}
