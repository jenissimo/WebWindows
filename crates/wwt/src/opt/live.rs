//! Liveness, for code generation and dead-code elimination.
//!
//! The function is first reduced to one [`Step`] per instruction: the bits of
//! the registers it writes and reads, and whether it must stay or can fault.
//! The dataflow and the elimination rounds then work on the steps alone, and
//! the instructions are visited once more at the end, to drop the dead ones.
//!
//! State vregs and temporaries read in a block before that block defines them
//! are *global*: they have a bit in every block's live-in set. The bits of
//! all other temporaries come after those and are only set within a block.

use super::cfg::{Cfg, UNREACHED};
use super::operands::reads;
use super::{call_preserved, reset, state_bit, StateMask, ALL_STATE, FAULT_SYNC, STATE_BITS};
use crate::ir::*;

const NONE: u32 = u32::MAX;
/// On a register a step reads: its block does not define it before.
const EXPOSED: u32 = 1 << 31;

/// The operation has side effects, or no result: it stays.
const KEPT: u32 = 1;
/// The operation may raise a fault that writes state back.
const FAULTS: u32 = 2;
/// With `FAULTS`: the flags are written back too.
const ALL: u32 = 4;
/// The operation involves no global vreg and does not fault.
const LOCAL: u32 = 8;
/// Removed by an earlier round.
const DEAD: u32 = 16;
const FLAG_BITS: u32 = 5;

#[derive(Clone, Copy)]
struct Step {
    /// The bit of the vreg written, or `NONE`.
    dst: u32,
    /// Where its reads start in `Liveness::reads` (they end where the next
    /// step's start), above `FLAG_BITS` flags.
    at: u32,
}

impl Step {
    fn reads(self) -> usize {
        (self.at >> FLAG_BITS) as usize
    }
}

struct BlockInfo {
    /// Where the block's steps, reads and faulting steps start.
    step: u32,
    read: u32,
    fault: u32,
    /// State the block writes.
    written: StateMask,
    /// State its successors' live-in sets pass through the terminator.
    pass: u64,
    /// State live before the terminator whatever its successors need.
    at_end: u64,
    /// The bits of the vregs the terminator reads.
    term: [u32; 2],
}

/// What is live and which state is dirty in a function. Its buffers are
/// reused for the next one.
#[derive(Default)]
pub struct Liveness {
    steps: Vec<Step>,
    reads: Vec<u32>,
    /// For each faulting step, the state its block writes before it.
    faults: Vec<StateMask>,
    /// One per block, and one more for the ends.
    blocks: Vec<BlockInfo>,
    dirty_in: Vec<StateMask>,
    dirty_end: Vec<StateMask>,
    /// The bit of each global vreg, `NONE` for the others.
    bit: Vec<u32>,
    global: Vec<V>,
    /// How many exposed reads each global temporary has left.
    exposed: Vec<u32>,
    /// The global temporaries that had none left after an earlier round, so
    /// that a dataflow over what remains would take them for block-local.
    demoted: Vec<bool>,
    lost: Vec<u32>,
    /// The block that last defined each vreg.
    def_in: Vec<u32>,
    /// Words in a live-in set.
    words: usize,
    live_in: Vec<u64>,
    /// The set at the point being visited, with the block-local bits.
    live: Vec<u64>,
    /// What the dataflow has live there beyond `live` (see `sweep`).
    extra: Vec<u64>,
    pending: Vec<bool>,
}

fn has(set: &[u64], bit: u32) -> bool {
    set[(bit / 64) as usize] >> (bit % 64) & 1 != 0
}

fn add(set: &mut [u64], bit: u32) {
    set[(bit / 64) as usize] |= 1 << (bit % 64);
}

fn remove(set: &mut [u64], bit: u32) {
    set[(bit / 64) as usize] &= !(1 << (bit % 64));
}

impl Liveness {
    /// Finds the facts of `f`, which `cfg` describes.
    pub(crate) fn analyze(&mut self, f: &Function, cfg: &Cfg) {
        self.build(f, cfg);
        self.solve(cfg, |l, b, known| {
            if !known {
                l.flow(cfg, b);
            }
        });
    }

    /// Dirty state vregs on entry to `b`.
    pub fn dirty_in(&self, b: BlockId) -> StateMask {
        self.dirty_in[b as usize]
    }

    /// Dirty state vregs at the end of `b` (before the terminator).
    pub fn dirty_end(&self, b: BlockId) -> StateMask {
        self.dirty_end[b as usize]
    }

    /// The state vregs, and the temporaries that are live across blocks.
    pub fn global(&self) -> &[V] {
        &self.global
    }

    fn live_into(&self, b: BlockId) -> &[u64] {
        &self.live_in[b as usize * self.words..][..self.words]
    }

    pub fn is_live_in(&self, b: BlockId, v: V) -> bool {
        let bit = self.bit[v as usize];
        bit != NONE && has(self.live_into(b), bit)
    }

    /// State vregs live on entry to `b`.
    pub fn state_live_in(&self, b: BlockId) -> StateMask {
        self.live_into(b)[0] & STATE_BITS
    }

    /// Whether no temporary is live on entry to `b`.
    pub fn only_state_live_in(&self, b: BlockId) -> bool {
        let live = self.live_into(b);
        live[0] & !STATE_BITS == 0 && live[1..].iter().all(|&w| w == 0)
    }

    fn build(&mut self, f: &Function, cfg: &Cfg) {
        self.number(f);
        self.dirty(f, cfg);
        self.terminators(f, cfg);
    }

    /// Turns the instructions into steps and numbers the vregs.
    fn number(&mut self, f: &Function) {
        let Liveness {
            steps,
            reads: read,
            faults,
            blocks,
            bit,
            global,
            exposed,
            def_in,
            ..
        } = self;
        steps.clear();
        read.clear();
        faults.clear();
        blocks.clear();
        reset(bit, f.vtypes.len(), NONE);
        reset(def_in, f.vtypes.len(), NONE);
        global.clear();
        global.extend(0..NUM_STATE);
        reset(exposed, NUM_STATE as usize, 0);
        for v in 0..NUM_STATE {
            bit[v as usize] = v;
        }
        steps.reserve(f.blocks.iter().map(|b| b.insts.len()).sum::<usize>() + 1);
        for (b, blk) in f.blocks.iter().enumerate() {
            let b = b as u32;
            let mut name = |u: V, def_in: &[u32]| {
                if u < NUM_STATE || def_in[u as usize] == b {
                    return u;
                }
                let i = &mut bit[u as usize];
                if *i == NONE {
                    *i = global.len() as u32;
                    global.push(u);
                    exposed.push(0);
                }
                exposed[*i as usize] += 1;
                u | EXPOSED
            };
            let (step, first_read, fault) = (steps.len(), read.len(), faults.len());
            let mut written = 0;
            for inst in &blk.insts {
                let mut at = (read.len() as u32) << FLAG_BITS;
                let mut buf = [0; 3];
                for &u in reads(&inst.op, &mut buf) {
                    read.push(name(u, def_in));
                }
                if inst.dst.is_none() || inst.op.has_side_effects() {
                    at |= KEPT;
                    if f.faults_precisely(&inst.op) {
                        at |= FAULTS;
                        if matches!(inst.op, Op::SmcBarrier(_)) {
                            at |= ALL;
                        }
                        faults.push(written);
                    }
                }
                if let Some(d) = inst.dst {
                    def_in[d as usize] = b;
                    written |= state_bit(d) & ALL_STATE;
                }
                steps.push(Step {
                    dst: inst.dst.unwrap_or(NONE),
                    at,
                });
            }
            let mut term = [NONE; 2];
            for (t, u) in term.iter_mut().zip(blk.term.uses()) {
                *t = name(u, def_in);
            }
            blocks.push(BlockInfo {
                step: step as u32,
                read: first_read as u32,
                fault: fault as u32,
                written,
                pass: !0,
                at_end: 0,
                term,
            });
        }
        steps.push(Step {
            dst: NONE,
            at: (read.len() as u32) << FLAG_BITS,
        });
        blocks.push(BlockInfo {
            step: steps.len() as u32 - 1,
            read: read.len() as u32,
            fault: faults.len() as u32,
            written: 0,
            pass: 0,
            at_end: 0,
            term: [NONE; 2],
        });
        // Every vreg now has its class: from names to bits.
        self.words = global.len().div_ceil(64);
        let base = self.words as u32 * 64;
        let bit_of = |v: V| match bit[v as usize] {
            NONE => base + v,
            i => i,
        };
        for k in 0..steps.len() - 1 {
            let (from, to) = (steps[k].reads(), steps[k + 1].reads());
            let s = &mut steps[k];
            if s.dst != NONE {
                s.dst = bit_of(s.dst);
            }
            let mut local = s.dst >= base && s.at & FAULTS == 0;
            for u in &mut read[from..to] {
                let i = bit_of(*u & !EXPOSED);
                local &= i >= base;
                *u = i | *u & EXPOSED;
            }
            if local {
                s.at |= LOCAL;
            }
        }
        for b in &mut blocks[..f.blocks.len()] {
            for t in b.term.iter_mut().filter(|t| **t != NONE) {
                *t = bit_of(*t & !EXPOSED);
            }
        }
        reset(
            &mut self.live,
            self.words + f.vtypes.len().div_ceil(64) + 1,
            0,
        );
        reset(&mut self.extra, self.words, 0);
        reset(&mut self.demoted, global.len(), false);
        self.lost.clear();
    }

    /// State that differs from the CPU struct on some path.
    fn dirty(&mut self, f: &Function, cfg: &Cfg) {
        reset(&mut self.dirty_in, f.blocks.len(), 0);
        reset(&mut self.dirty_end, f.blocks.len(), 0);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &cfg.order {
                let end = self.dirty_in[b as usize] | self.blocks[b as usize].written;
                self.dirty_end[b as usize] = end;
                if f.blocks[b as usize].term.clobbers_state() {
                    continue;
                }
                for &s in cfg.succs(b) {
                    let into = &mut self.dirty_in[s as usize];
                    changed |= end & !*into != 0;
                    *into |= end;
                }
            }
        }
    }

    fn terminators(&mut self, f: &Function, cfg: &Cfg) {
        // State live after a call is reloaded, except what it preserves.
        let kept = call_preserved(f) | !STATE_BITS;
        for (b, blk) in f.blocks.iter().enumerate() {
            let info = &mut self.blocks[b];
            let dirty = self.dirty_end[b];
            let read = if blk.term.syncs() {
                dirty & cfg.sync(f, b as BlockId)
            } else if cfg.preempt[b] {
                dirty
            } else {
                0
            };
            info.at_end = read | 1 << CPU;
            info.pass = if matches!(blk.term, Term::Call { .. }) {
                kept
            } else {
                !0
            };
        }
    }

    /// Computes the least fixpoint of the blocks' live-in sets. `last` is
    /// called for each block, successors first, once the sets of all of its
    /// successors are final: it computes the block's own, given whether that
    /// is known already.
    fn solve(&mut self, cfg: &Cfg, mut last: impl FnMut(&mut Self, BlockId, bool)) {
        reset(&mut self.live_in, cfg.pos.len() * self.words, 0);
        reset(&mut self.pending, cfg.order.len(), false);
        let mut loops = cfg.loops.iter().peekable();
        let mut end = cfg.order.len();
        while end > 0 {
            let is_loop = loops.next_if(|l| l.1 as usize + 1 == end);
            let first = is_loop.map_or(end - 1, |l| l.0 as usize);
            if is_loop.is_some() {
                self.solve_loop(cfg, first, end);
            }
            for at in (first..end).rev() {
                last(self, cfg.order[at], is_loop.is_some());
            }
            end = first;
        }
    }

    /// The same for the blocks at `first..end` of the order, given the sets
    /// of those after them.
    fn solve_loop(&mut self, cfg: &Cfg, first: usize, end: usize) {
        self.pending[first..end].fill(true);
        // Successors first, and again as long as a loop's end needs more.
        let mut again = true;
        while again {
            again = false;
            for at in (first..end).rev() {
                if !std::mem::take(&mut self.pending[at]) || !self.flow(cfg, cfg.order[at]) {
                    continue;
                }
                for &p in cfg.preds(cfg.order[at]) {
                    let p = cfg.pos[p as usize];
                    if p != UNREACHED && p as usize >= first {
                        self.pending[p as usize] = true;
                        again |= p as usize >= at;
                    }
                }
            }
        }
    }

    /// The global vregs live at the end of `b`'s instructions.
    fn at_end(&mut self, cfg: &Cfg, b: BlockId) {
        let words = self.words;
        let live = &mut self.live[..words];
        live.fill(0);
        for &s in cfg.succs(b) {
            let from = &self.live_in[s as usize * words..][..words];
            for (l, &i) in live.iter_mut().zip(from) {
                *l |= i;
            }
        }
        let info = &self.blocks[b as usize];
        live[0] = live[0] & info.pass | info.at_end;
        for u in info.term {
            if u < words as u32 * 64 {
                add(live, u);
            }
        }
    }

    /// Recomputes `b`'s live-in set; whether it grew.
    fn flow(&mut self, cfg: &Cfg, b: BlockId) -> bool {
        self.at_end(cfg, b);
        let words = self.words;
        let base = words as u32 * 64;
        let live = &mut self.live[..words];
        let dirty_in = self.dirty_in[b as usize];
        let (info, next) = (&self.blocks[b as usize], &self.blocks[b as usize + 1]);
        let mut fault = next.fault as usize;
        let mut end = next.read as usize;
        for s in self.steps[info.step as usize..next.step as usize]
            .iter()
            .rev()
        {
            let from = s.reads();
            let to = std::mem::replace(&mut end, from);
            if s.at & (LOCAL | DEAD) != 0 {
                continue;
            }
            // Strong liveness: a pure operation whose result is dead does
            // not make its operands live (a shift by a variable count reads
            // the old flags, which matters only when its own flags are
            // read). Block-local results count as live here.
            if s.dst < base {
                if !has(live, s.dst) && s.at & KEPT == 0 && !self.demoted[s.dst as usize] {
                    continue;
                }
                remove(live, s.dst);
            }
            for &u in &self.reads[from..to] {
                let u = u & !EXPOSED;
                if u < base {
                    add(live, u);
                }
            }
            if s.at & FAULTS != 0 {
                fault -= 1;
                live[0] |= written_back(dirty_in | self.faults[fault], s.at);
            }
        }
        let known = &mut self.live_in[b as usize * words..][..words];
        let grew = known != live;
        if grew {
            known.copy_from_slice(live);
        }
        grew
    }

    /// Marks the instructions of `b` whose results nothing reads, given its
    /// successors' live-in sets, and computes its own. Returns how many it
    /// marked, and whether removing them can make others dead: they read a
    /// global vreg that the dataflow took for live because their block-local
    /// result was. Such vregs are in `extra`.
    fn sweep(&mut self, cfg: &Cfg, b: BlockId) -> (usize, bool) {
        self.at_end(cfg, b);
        let (words, b) = (self.words, b as usize);
        let base = words as u32 * 64;
        let (mut removed, mut again, mut any_extra) = (0, false, false);
        let (info, next) = (&self.blocks[b], &self.blocks[b + 1]);
        let (live, extra) = (&mut self.live[..], &mut self.extra[..]);
        for u in info.term {
            if u != NONE {
                add(live, u);
            }
        }
        let mut fault = next.fault as usize;
        let mut end = next.read as usize;
        for s in self.steps[info.step as usize..next.step as usize]
            .iter_mut()
            .rev()
        {
            let from = s.reads();
            let to = std::mem::replace(&mut end, from);
            if s.at & DEAD != 0 {
                continue;
            }
            let reads = &self.reads[from..to];
            if s.at & KEPT == 0 && !has(live, s.dst) {
                s.at |= DEAD;
                removed += 1;
                let local = s.dst >= base || self.demoted[s.dst as usize];
                let flows = local || any_extra && has(extra, s.dst);
                if any_extra && s.dst < base {
                    remove(extra, s.dst);
                }
                for &u in reads {
                    let i = u & !EXPOSED;
                    if flows && i < base {
                        again |= local && !self.demoted[i as usize];
                        any_extra = true;
                        add(extra, i);
                    }
                    if u & EXPOSED != 0 {
                        self.exposed[i as usize] -= 1;
                        if self.exposed[i as usize] == 0 {
                            self.lost.push(i);
                        }
                    }
                }
                continue;
            }
            if s.dst != NONE {
                remove(live, s.dst);
                if any_extra && s.dst < base {
                    remove(extra, s.dst);
                }
            }
            for &u in reads {
                add(live, u & !EXPOSED);
            }
            if s.at & FAULTS != 0 {
                fault -= 1;
                live[0] |= written_back(self.dirty_in[b] | self.faults[fault], s.at);
            }
        }
        let known = &mut self.live_in[b * words..][..words];
        known.copy_from_slice(&live[..words]);
        if any_extra {
            for (k, x) in known.iter_mut().zip(extra) {
                *k |= std::mem::take(x);
            }
        }
        (removed, again)
    }

    /// One round of elimination: marks what `sweep` finds dead anywhere, and
    /// returns the same as it.
    fn eliminate(&mut self, cfg: &Cfg) -> (usize, bool) {
        let (mut removed, mut again) = (0, false);
        let mut sweep = |l: &mut Self, b: BlockId| {
            let (n, more) = l.sweep(cfg, b);
            removed += n;
            again |= more;
        };
        self.solve(cfg, |l, b, _| sweep(l, b));
        for b in 0..cfg.pos.len() {
            if cfg.pos[b] == UNREACHED {
                sweep(self, b as BlockId);
                // The dataflow leaves these out.
                self.live_in[b * self.words..][..self.words].fill(0);
            }
        }
        for i in self.lost.drain(..) {
            self.demoted[i as usize] = true;
        }
        (removed, again)
    }
}

/// What a fault writes back of the state `dirty` at it.
fn written_back(dirty: StateMask, flags: u32) -> StateMask {
    dirty
        & if flags & ALL != 0 {
            ALL_STATE
        } else {
            FAULT_SYNC
        }
}

/// Removes instructions whose results are never used, in rounds, each on the
/// liveness of what the round before it left. A round changes neither what
/// state is dirty where it is written back (a write that reaches such a
/// point is live) nor, unless `Liveness::eliminate` says so, the liveness of
/// what remains.
pub(super) fn dce(f: &mut Function, cfg: &Cfg, l: &mut Liveness) -> usize {
    l.build(f, cfg);
    let mut removed = 0;
    loop {
        let (n, again) = l.eliminate(cfg);
        removed += n;
        if !again {
            break;
        }
    }
    // Lifted code loses about half of its instructions here, and the whole
    // module's functions are in memory at once: no block keeps spare room.
    for (blk, info) in f.blocks.iter_mut().zip(l.blocks.windows(2)) {
        let steps = &l.steps[info[0].step as usize..info[1].step as usize];
        let left = steps.iter().filter(|s| s.at & DEAD == 0).count();
        if left == steps.len() {
            blk.insts.shrink_to_fit();
            continue;
        }
        let all = std::mem::replace(&mut blk.insts, Vec::with_capacity(left));
        let kept = all.into_iter().zip(steps).filter(|(_, s)| s.at & DEAD == 0);
        blk.insts.extend(kept.map(|(inst, _)| inst));
    }
    removed
}
