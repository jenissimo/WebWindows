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

/// How the flags pass through the blocks of a function (lifted, with its
/// condition reads lowered).
#[derive(Default)]
pub struct Flow {
    /// By block.
    needs: Vec<FlagNeeds>,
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
    /// Whether an indirect jump that is no import stub leaves the function,
    /// and whether one does that is not known to call another.
    jumps: bool,
    jumps_anywhere: bool,
}

/// Where a block leaves its function.
#[derive(Clone, Copy)]
enum Leave {
    /// Nowhere, or to code that does not read the flags.
    Quiet,
    /// To code that may read them.
    Reader,
    /// To code that may read the flags the function set, but not those a
    /// callee returned: an address that may be in the function, or outside
    /// the module.
    Unknown,
    Return,
    /// To this function of the module.
    To(u32),
}

impl Flow {
    /// `index` has the module's functions by entry. `reading_slots` are the
    /// import slots of functions that read the flags.
    pub fn new(f: &Function, index: &IntMap<u64, u32>, reading_slots: &HashSet<u64>) -> Flow {
        debug_assert!(f.flags_lowered);
        let mut flow = Flow {
            needs: f.blocks.iter().map(|b| b.flag_needs).collect(),
            ..Flow::default()
        };
        for (b, block) in f.blocks.iter().enumerate() {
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
                callee.map_or(Leave::Unknown, Leave::To)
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
            Term::JmpInd(v, to) => match opt::slot_of(f, b, v) {
                Some(slot) => import(slot),
                None => {
                    self.jumps = true;
                    self.jumps_anywhere |= to == JumpTo::Anywhere;
                    match to {
                        JumpTo::Anywhere => Leave::Unknown,
                        JumpTo::Function => Leave::Quiet,
                    }
                }
            },
            // The flags are not precise at faults.
            Term::Fault { .. } => Leave::Quiet,
            // Past the end of the table.
            Term::Switch { .. } => Leave::Unknown,
            ref term if term.syncs() => Leave::Reader,
            _ => Leave::Quiet,
        }
    }

    /// The flags needed at the start of each block, when the functions
    /// `needing` need them on entry, with `unknown` code that is not known does
    /// too, and so do returns unless `dead_at_ret`.
    fn needed(&self, needing: &[bool], dead_at_ret: bool, unknown: bool) -> Vec<u8> {
        let mut needed = vec![0u8; self.needs.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &self.postorder {
                let b = b as usize;
                let read = match self.leaves[b] {
                    Leave::Quiet => false,
                    Leave::Reader => true,
                    Leave::Unknown => unknown,
                    Leave::Return => !dead_at_ret,
                    Leave::To(i) => needing[i as usize],
                };
                let mut at_end = if read { FlagNeeds::ALL } else { 0 };
                for &s in &self.successors[self.starts[b] as usize..self.starts[b + 1] as usize] {
                    at_end |= needed[s as usize];
                }
                let at_start = self.needs[b].at_start(at_end);
                changed |= needed[b] != at_start;
                needed[b] = at_start;
            }
        }
        needed
    }
}

/// Who may call a module's functions besides the code in it that names them.
#[derive(Default)]
pub struct Callers {
    /// Of a DLL, the entries that other modules know and may read the flags of.
    pub outside: Option<HashSet<u64>>,
    /// The entries a pointer may hold, any when `None`.
    pub pointed: Option<HashSet<u64>>,
}

/// By function (their `entries`): whether it needs the flags on entry, and
/// whether nobody reads those it returns with, so that it need not write them
/// back.
///
/// Code that is not known, at an address the program computes, does not read
/// the flags a callee returned with: a function called or left for expects none
/// (see `CallAbi`), and a jump table comes after the comparison it is for.
///
/// A program's functions are called by the program itself or by system
/// code, which never reads the flags after a call. A DLL's are also called
/// by other modules, whose reads are not seen here. Those that others know
/// keep the flags they return with. That includes those a callee of theirs
/// returned with, but where the callee is not known (a method of an object,
/// say), other modules do not expect any.
///
/// Functions that need the flags are found from the optimistic start (none)
/// by adding those that do until nothing changes, so one that needs them
/// only through its own callees is found as well; returns likewise, from all
/// of them unread, until no caller reads the flags after a call to a
/// function assumed not to write them back.
pub fn prove(
    flows: &[Flow],
    entries: impl Iterator<Item = u64>,
    callers: &Callers,
) -> (Vec<bool>, Vec<bool>) {
    let (mut outside, mut pointed) = (vec![], vec![]);
    for (i, entry) in entries.enumerate() {
        if callers.outside.as_ref().is_some_and(|o| o.contains(&entry)) {
            outside.push(i);
        }
        if callers.pointed.as_ref().is_none_or(|p| p.contains(&entry)) {
            pointed.push(i);
        }
    }
    let mut proof = Proof::new(flows, pointed);
    proof.settle(true);
    proof.observe(outside, false);
    proof.settle(false);
    (proof.needing, proof.dead_at_ret)
}

struct Proof<'a> {
    flows: &'a [Flow],
    /// By function, those that call or leave for it.
    callers: Vec<Vec<u32>>,
    /// Whether it needs the flags on entry, and whether it also does when code
    /// that is not known does not read them: then it may read those of the call
    /// before.
    needing: Vec<bool>,
    reading: Vec<bool>,
    dead_at_ret: Vec<bool>,
    /// By function and block, what is needed of the flags a callee returned.
    needed: Vec<Vec<u8>>,
    /// The functions a pointer may lead to, until those are observed.
    pointed: Vec<usize>,
    /// The functions to look at again.
    work: Vec<usize>,
    queued: Vec<bool>,
}

impl<'a> Proof<'a> {
    fn new(flows: &'a [Flow], pointed: Vec<usize>) -> Proof<'a> {
        let n = flows.len();
        let mut callers: Vec<Vec<u32>> = vec![vec![]; n];
        for (i, flow) in flows.iter().enumerate() {
            let called = flow.calls.iter().filter_map(|&(_, callee)| callee);
            for callee in called.chain(flow.exits.iter().copied()) {
                callers[callee as usize].push(i as u32);
            }
        }
        Proof {
            flows,
            callers,
            needing: vec![false; n],
            reading: vec![false; n],
            dead_at_ret: vec![true; n],
            needed: vec![vec![]; n],
            pointed,
            work: (0..n).collect(),
            queued: vec![true; n],
        }
    }

    fn queue(&mut self, i: usize) {
        if !std::mem::replace(&mut self.queued[i], true) {
            self.work.push(i);
        }
    }

    /// Looks at functions until nothing changes. `seen`: the returns that are
    /// read so far are so by code of the module, so functions that are not
    /// known may be meant too.
    fn settle(&mut self, seen: bool) {
        while !self.work.is_empty() {
            while let Some(i) = self.work.pop() {
                self.queued[i] = false;
                let flow = &self.flows[i];
                let dead_at_ret = self.dead_at_ret[i];
                self.needed[i] = flow.needed(&self.reading, dead_at_ret, false);
                let reading = self.needed[i][0] != 0;
                let needing = reading || flow.needed(&self.needing, dead_at_ret, true)[0] != 0;
                if reading && !self.reading[i] || needing && !self.needing[i] {
                    self.reading[i] |= reading;
                    self.needing[i] |= needing;
                    for k in 0..self.callers[i].len() {
                        self.queue(self.callers[i][k] as usize);
                    }
                }
            }
            // Calls whose continuation needs the flags. (Those through import
            // slots reach other modules, whose returns are not decided here.)
            let mut read = vec![];
            for (flow, needed) in self.flows.iter().zip(&self.needed) {
                for &(cont, callee) in &flow.calls {
                    if needed[cont as usize] != 0 {
                        match callee {
                            Some(callee) => read.push(callee as usize),
                            None if seen => read.append(&mut self.pointed),
                            None => {}
                        }
                    }
                }
            }
            self.observe(read, seen);
        }
    }

    /// Has the functions `read`, and those they leave for, return with the
    /// flags.
    fn observe(&mut self, mut read: Vec<usize>, seen: bool) {
        while let Some(i) = read.pop() {
            // It may pass its caller's flags on to its callees: look at it
            // again.
            if std::mem::replace(&mut self.dead_at_ret[i], false) {
                self.queue(i);
                let flow = &self.flows[i];
                if flow.jumps_anywhere || flow.jumps && seen {
                    read.append(&mut self.pointed);
                }
                read.extend(flow.exits.iter().map(|&j| j as usize));
            }
        }
    }
}
