//! Control-flow facts of a function that several passes and code generation
//! read. They hold as long as no terminator changes its kind or its targets.

use super::{reset, resume_sync, term_sync, StateMask};
use crate::ir::*;

/// The position of a block the entry does not reach.
pub const UNREACHED: u32 = u32::MAX;

/// One list of blocks per block, stored back to back.
#[derive(Default)]
struct Lists {
    /// Where each block's list starts, and the end of the last one.
    at: Vec<u32>,
    ids: Vec<BlockId>,
}

impl Lists {
    fn of(&self, b: BlockId) -> &[BlockId] {
        &self.ids[self.at[b as usize] as usize..self.at[b as usize + 1] as usize]
    }
}

/// Its buffers are reused by the next `build`.
#[derive(Default)]
pub struct Cfg {
    succs: Lists,
    preds: Lists,
    /// `Function::rpo`.
    pub order: Vec<BlockId>,
    /// Each block's position in `order`, or `UNREACHED`.
    pub pos: Vec<u32>,
    /// Stretches of `order` (first and last position), later ones first, that
    /// contain every retreating edge: from a block outside them control never
    /// comes back to it, and a block after one never leads into it.
    pub loops: Vec<(u32, u32)>,
    /// Every retreating edge goes to a block that dominates its source.
    pub reducible: bool,
    /// Blocks whose edges may get a preemption check in code generation
    /// (`codegen::preempt_check`): a thread that has used up its time slice
    /// writes its state back there and later resumes at the edge's target,
    /// so all dirty state must still be in its vregs at the block's end.
    /// These are blocks with a retreating edge in reverse postorder (loop
    /// back edges), and in an irreducible function also blocks with an edge
    /// into a block with several predecessors, since making it reducible
    /// turns edges into loop entries into back edges.
    ///
    /// The state to write back: the flags only where the target reads them,
    /// and none in other blocks.
    pub preempt: Vec<StateMask>,
    sync: Vec<StateMask>,
    stack: Vec<(BlockId, u32)>,
    /// By position in `order`: the immediate dominator's position. Empty
    /// until something needs it.
    idom: Vec<u32>,
    /// By position in `order`: where the block's subtree starts in a
    /// preorder of the dominator tree, and its size.
    subtree: Vec<(u32, u32)>,
    /// Where the next child of a block starts in that preorder.
    next: Vec<u32>,
}

impl Cfg {
    /// Computes everything for `f`.
    pub fn build(&mut self, f: &Function) {
        self.build_order(f);
        self.complete(f);
    }

    /// `build` with the dominator tree, for `idom` and `dominates`.
    pub fn build_with_dominators(&mut self, f: &Function) {
        self.build(f);
        if self.idom.is_empty() {
            self.find_dominators();
        }
        let n = self.order.len();
        reset(&mut self.subtree, n, (0, 1));
        for i in (1..n).rev() {
            let size = self.subtree[i].1;
            self.subtree[self.idom[i] as usize].1 += size;
        }
        reset(&mut self.next, 1, 1);
        for i in 1..n {
            let next = &mut self.next[self.idom[i] as usize];
            let start = *next;
            *next += self.subtree[i].1;
            self.subtree[i].0 = start;
            self.next.push(start + 1);
        }
    }

    /// Computes the rest after `build_order`.
    pub fn complete(&mut self, f: &Function) {
        self.build_preds();
        self.build_loops();
        self.idom.clear();
        self.reducible = self.loops.is_empty() || {
            self.find_dominators();
            self.loops_have_one_entry()
        };
        self.preempt.clear();
        for b in 0..f.blocks.len() as BlockId {
            let at = self.pos[b as usize];
            let targets = self.succs(b).iter().filter(|&&s| {
                self.pos[s as usize] <= at || !self.reducible && self.preds.of(s).len() > 1
            });
            let preempt = targets.map(|&s| resume_sync(f, s)).fold(0, |a, b| a | b);
            self.preempt.push(preempt);
        }
        self.sync.clear();
        self.sync
            .extend(f.blocks.iter().enumerate().map(|(b, blk)| match blk.term {
                Term::JmpInd(..)
                | Term::Call {
                    target: CallTarget::Indirect(_),
                    ..
                } => 0,
                ref t if t.syncs() => term_sync(f, b as BlockId),
                _ => 0,
            }));
    }

    /// Computes only the successors, `order` and `pos`.
    pub fn build_order(&mut self, f: &Function) {
        let Lists { at, ids } = &mut self.succs;
        at.clear();
        ids.clear();
        at.push(0);
        for b in &f.blocks {
            match &b.term {
                Term::Jump(t) | Term::Call { cont: t, .. } => ids.push(*t),
                Term::Branch { t, f, .. } => {
                    ids.push(*t);
                    if t != f {
                        ids.push(*f);
                    }
                }
                t => ids.extend(t.successors()),
            }
            at.push(ids.len() as u32);
        }
        reset(&mut self.pos, f.blocks.len(), UNREACHED);
        self.order.clear();
        self.stack.clear();
        self.stack.push((0, 0));
        self.pos[0] = 0;
        while let Some((b, next)) = self.stack.last_mut() {
            if *next < at[*b as usize + 1] {
                let s = ids[*next as usize];
                *next += 1;
                if self.pos[s as usize] == UNREACHED {
                    self.pos[s as usize] = 0;
                    self.stack.push((s, at[s as usize]));
                }
            } else {
                self.order.push(*b);
                self.stack.pop();
            }
        }
        self.order.reverse();
        for (i, &b) in self.order.iter().enumerate() {
            self.pos[b as usize] = i as u32;
        }
    }

    fn build_preds(&mut self) {
        let n = self.pos.len();
        let Lists { at, ids } = &mut self.preds;
        // Counted one place ahead, so that filling the lists moves each
        // start to where it belongs.
        reset(at, n + 2, 0);
        for &s in &self.succs.ids {
            at[s as usize + 2] += 1;
        }
        for k in 2..n + 2 {
            at[k] += at[k - 1];
        }
        reset(ids, self.succs.ids.len(), 0);
        for b in 0..n as BlockId {
            for &s in self.succs.of(b) {
                let next = &mut at[s as usize + 1];
                ids[*next as usize] = b;
                *next += 1;
            }
        }
    }

    fn build_loops(&mut self) {
        // The first position the block at `i` jumps back to.
        let back = |cfg: &Cfg, i: u32| {
            let to = cfg.succs(cfg.order[i as usize]).iter();
            to.map(|&s| cfg.pos[s as usize]).min().filter(|&p| p <= i)
        };
        self.loops.clear();
        let mut at = self.order.len() as u32;
        while at > 0 {
            at -= 1;
            let Some(mut first) = back(self, at) else {
                continue;
            };
            let last = at;
            while at > first {
                at -= 1;
                first = back(self, at).map_or(first, |p| p.min(first));
            }
            self.loops.push((first, last));
        }
    }

    /// Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm".
    fn find_dominators(&mut self) {
        let mut idom = std::mem::take(&mut self.idom);
        reset(&mut idom, self.order.len(), UNREACHED);
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for i in 1..self.order.len() {
                let mut new = UNREACHED;
                for &p in self.preds(self.order[i]) {
                    let mut a = self.pos[p as usize];
                    if a == UNREACHED || idom[a as usize] == UNREACHED {
                        continue;
                    }
                    if new != UNREACHED {
                        while a != new {
                            while a > new {
                                a = idom[a as usize];
                            }
                            while new > a {
                                new = idom[new as usize];
                            }
                        }
                    }
                    new = a;
                }
                if new != idom[i] {
                    idom[i] = new;
                    // Without loops, the pass has seen every predecessor.
                    changed = !self.loops.is_empty();
                }
            }
        }
        self.idom = idom;
    }

    fn loops_have_one_entry(&self) -> bool {
        (0..self.order.len() as u32).all(|i| {
            self.succs(self.order[i as usize]).iter().all(|&s| {
                let head = self.pos[s as usize];
                let mut a = i;
                while a > head {
                    a = self.idom[a as usize];
                }
                head > i || a == head
            })
        })
    }

    /// The immediate dominator of a reachable block (the entry's is itself).
    pub fn idom(&self, b: BlockId) -> BlockId {
        self.order[self.idom[self.pos[b as usize] as usize] as usize]
    }

    /// Whether every path from the entry to `b`, which must be reachable,
    /// goes through `a`.
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let a = self.pos[a as usize];
        a != UNREACHED && {
            let (start, size) = self.subtree[a as usize];
            let b = self.subtree[self.pos[b as usize] as usize].0;
            b.wrapping_sub(start) < size
        }
    }

    pub fn is_reachable(&self, b: BlockId) -> bool {
        self.pos[b as usize] != UNREACHED
    }

    /// The reachable predecessors of `b` that do not come before it.
    pub fn retreating_into(&self, b: BlockId) -> impl Iterator<Item = BlockId> + '_ {
        let to = self.pos[b as usize];
        self.preds(b).iter().copied().filter(move |&p| {
            let from = self.pos[p as usize];
            from != UNREACHED && from >= to
        })
    }

    /// `Term::successors` of block `b`.
    pub fn succs(&self, b: BlockId) -> &[BlockId] {
        self.succs.of(b)
    }

    /// Blocks with an edge to `b`, in ascending order.
    pub fn preds(&self, b: BlockId) -> &[BlockId] {
        self.preds.of(b)
    }

    /// `term_sync`, for a block whose terminator writes state back. The slot
    /// an indirect call or jump goes through depends on the block's
    /// instructions, so it is looked up each time.
    pub fn sync(&self, f: &Function, b: BlockId) -> StateMask {
        match f.blocks[b as usize].term {
            Term::JmpInd(..)
            | Term::Call {
                target: CallTarget::Indirect(_),
                ..
            } => term_sync(f, b),
            _ => self.sync[b as usize],
        }
    }
}
