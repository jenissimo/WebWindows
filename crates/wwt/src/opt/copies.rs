//! Across blocks, a use of a state vreg that on every path holds a copy of a
//! single-definition temporary (`esi = v777` in a dominating block, not
//! redefined since) reads the temporary instead. Code generation knows more
//! about temporaries (address aliases and checks, see
//! `codegen::check_covered`); the state vreg stays as it was for write-back.

use super::cfg::{Cfg, UNREACHED};
use super::operands::{change_reads, change_term_reads};
use super::{reset, state_bit, StateMask};
use crate::ir::*;

const NS: usize = NUM_STATE as usize;

struct BlockCopies {
    /// State vregs whose value at the block's end is not the one at its start.
    written: StateMask,
    /// Those whose last write copies a temporary, and where the temporaries
    /// are in `StateCopies::made`, in ascending order of the state vregs.
    copied: StateMask,
    made: u32,
    /// Those of `copied` whose temporary has a single definition.
    single: StateMask,
    /// State vregs known on entry to be copies; what of is in
    /// `StateCopies::held`.
    held: StateMask,
    /// Whether `held` was computed.
    reached: bool,
}

#[derive(Default)]
pub(super) struct StateCopies {
    /// How many definitions each vreg has, up to 2.
    pub defs: Vec<u8>,
    blocks: Vec<BlockCopies>,
    made: Vec<V>,
    /// `NUM_STATE` temporaries per block, set where the block's mask says so.
    held: Vec<V>,
    pending: Vec<bool>,
}

/// The state vregs of `mask`.
pub(super) fn each(mut mask: StateMask) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let s = mask.trailing_zeros();
        mask &= mask.wrapping_sub(1);
        (s < 64).then_some(s as usize)
    })
}

impl StateCopies {
    /// The temporary state vreg `s` holds a copy of at the end of block `p`,
    /// if any.
    fn leaving(&self, p: usize, s: usize) -> Option<V> {
        let b = &self.blocks[p];
        let bit = 1 << s;
        if b.single & bit != 0 {
            let k = (b.copied & (bit - 1)).count_ones();
            Some(self.made[(b.made + k) as usize])
        } else if b.held & !b.written & bit != 0 {
            Some(self.held[p * NS + s])
        } else {
            None
        }
    }

    /// Counts the definitions of every vreg into `defs`.
    pub fn count_defs(&mut self, f: &Function) {
        reset(&mut self.defs, f.vtypes.len(), 0);
        for d in f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| i.dst) {
            let n = &mut self.defs[d as usize];
            *n = (*n + 1).min(2);
        }
    }

    /// Counts definitions and finds what each block leaves in the state
    /// vregs. Whether any block leaves a copy.
    fn collect(&mut self, f: &Function) -> bool {
        reset(&mut self.defs, f.vtypes.len(), 0);
        self.blocks.clear();
        self.made.clear();
        let mut of = [0; NS];
        for blk in &f.blocks {
            let (mut written, mut copied) = (0, 0);
            for inst in &blk.insts {
                let Some(d) = inst.dst else { continue };
                let n = &mut self.defs[d as usize];
                *n = (*n + 1).min(2);
                if d < NUM_STATE {
                    written |= state_bit(d);
                    copied &= !state_bit(d);
                    if let Op::Copy(t) = inst.op {
                        if t >= NUM_STATE {
                            copied |= state_bit(d);
                            of[d as usize] = t;
                        }
                    }
                }
            }
            // After a call the state is reloaded.
            if blk.term.clobbers_state() {
                (written, copied) = (!0, 0);
            }
            self.blocks.push(BlockCopies {
                written,
                copied,
                made: self.made.len() as u32,
                single: 0,
                held: 0,
                reached: false,
            });
            self.made.extend(each(copied).map(|s| of[s]));
        }
        let mut any = 0;
        for b in &mut self.blocks {
            for (k, s) in each(b.copied).enumerate() {
                if self.defs[self.made[b.made as usize + k] as usize] == 1 {
                    b.single |= 1 << s;
                }
            }
            any |= b.single;
        }
        any != 0
    }

    /// The copies held on entry to each reachable block: the greatest
    /// fixpoint of what all of its predecessors leave.
    fn solve(&mut self, cfg: &Cfg) {
        let need = self.blocks.len() * NS;
        if self.held.len() < need {
            self.held.resize(need, 0);
        }
        reset(&mut self.pending, cfg.order.len(), true);
        self.blocks[0].reached = true;
        let mut again = true;
        while again {
            again = false;
            for at in 0..cfg.order.len() {
                let b = cfg.order[at] as usize;
                if !std::mem::take(&mut self.pending[at]) || !self.meet(cfg, b) {
                    continue;
                }
                for &s in cfg.succs(b as BlockId) {
                    let s = cfg.pos[s as usize];
                    debug_assert_ne!(s, UNREACHED);
                    self.pending[s as usize] = true;
                    again |= s as usize <= at;
                }
            }
        }
    }

    /// Recomputes what block `b` holds on entry; whether that changed.
    fn meet(&mut self, cfg: &Cfg, b: usize) -> bool {
        if b == 0 {
            return false;
        }
        let mut held: Option<StateMask> = None;
        let mut of = [0; NS];
        for &p in cfg.preds(b as BlockId) {
            let p = p as usize;
            let from = &self.blocks[p];
            if !from.reached {
                continue;
            }
            match &mut held {
                None => {
                    let all = from.single | from.held & !from.written;
                    for s in each(all) {
                        of[s] = self.leaving(p, s).unwrap_or_default();
                    }
                    held = Some(all);
                }
                Some(held) => {
                    for s in each(*held) {
                        if self.leaving(p, s) != Some(of[s]) {
                            *held &= !(1 << s);
                        }
                    }
                }
            }
        }
        let Some(held) = held else { return false };
        let known = &mut self.held[b * NS..][..NS];
        let to = &mut self.blocks[b];
        if to.reached && to.held == held && each(held).all(|s| known[s] == of[s]) {
            return false;
        }
        (to.reached, to.held) = (true, held);
        for s in each(held) {
            known[s] = of[s];
        }
        true
    }
}

/// `simplified`: `simplify` ran last, which leaves no use of a copy its own
/// block made.
pub(super) fn propagate(f: &mut Function, cfg: &Cfg, c: &mut StateCopies, simplified: bool) {
    if !c.collect(f) && simplified {
        return;
    }
    c.solve(cfg);
    for (b, blk) in f.blocks.iter_mut().enumerate() {
        let mut held = c.blocks[b].held;
        if held == 0 && simplified || !c.blocks[b].reached {
            continue;
        }
        let of = &mut c.held[b * NS..][..NS];
        let defs = &c.defs;
        for inst in &mut blk.insts {
            change_reads(&mut inst.op, |u| {
                if held & state_bit(*u) != 0 {
                    *u = of[*u as usize];
                }
            });
            if let Some(d) = inst.dst.filter(|&d| d < NUM_STATE) {
                held &= !state_bit(d);
                if let Op::Copy(t) = inst.op {
                    if t >= NUM_STATE && defs[t as usize] == 1 {
                        held |= state_bit(d);
                        of[d as usize] = t;
                    }
                }
            }
        }
        change_term_reads(&mut blk.term, |u| {
            if held & state_bit(*u) != 0 {
                *u = of[*u as usize];
            }
        });
    }
}
