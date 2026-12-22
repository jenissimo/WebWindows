//! Makes irreducible control flow reducible before code generation.
//!
//! WebAssembly only has structured control flow, so a loop with more than
//! one entry block cannot be expressed directly. GCC's jump threading makes
//! such loops out of ordinary state machines (CoreMark's
//! `core_state_transition` is one). Instead of falling back to a dispatch
//! loop over the whole function, each multi-entry loop gets a new header
//! that dispatches on a label variable to the entry that was meant; every
//! edge into an entry sets the label and goes to the header. The rest of
//! the function keeps its structure, and the cost is a constant and a
//! compare on edges into those entries. This is the scheme of LLVM's
//! WebAssemblyFixIrreducibleControlFlow, applied to strongly connected
//! regions recursively.
//!
//! The label vreg has several definitions, unlike other temporaries, so
//! this runs on a copy of the function inside code generation, after the
//! optimizer (which assumes single definitions) is done with it.

use crate::ir::*;

/// Rewrites `f` so that every loop has a single entry. Returns whether
/// anything changed.
pub fn make_reducible(f: &mut Function) -> bool {
    if is_reducible(f) {
        return false;
    }
    let order = f.rpo();
    // Block 0 must stay the function entry, so it cannot also be a loop
    // entry that gets redirected: move its code to a new block first.
    if f.predecessors()[0].iter().any(|&p| order.contains(&p)) {
        let moved = f.blocks.len() as BlockId;
        let mut b0 = f.blocks[0].clone();
        retarget(&mut b0.term, 0, moved);
        for b in f.blocks.iter_mut() {
            retarget(&mut b.term, 0, moved);
        }
        let addr = b0.addr;
        f.blocks.push(b0);
        f.blocks[0] = Block {
            addr,
            insts: vec![],
            term: Term::Jump(moved),
        };
    }
    let label = f.new_vreg(Ty::I32);
    let region: Vec<BlockId> = f.rpo();
    fix_region(f, label, &region, None);
    true
}

/// Merges jump tables that have the same targets into one dispatch block.
///
/// Compilers duplicate an interpreter's dispatch (`jmp *table(,%eax,4)`)
/// into the end of every handler, which makes each handler a loop entry and
/// the function irreducible. With one shared dispatch block (each former
/// table jump sets the shared index and jumps to it), that block is the
/// loop's only entry, as for a `switch` in a loop. Returns whether
/// anything changed.
pub fn merge_switches(f: &mut Function) -> bool {
    let mut groups: Vec<(Vec<BlockId>, Vec<BlockId>)> = vec![];
    for (b, blk) in f.blocks.iter().enumerate() {
        if let Term::Switch { targets, .. } = &blk.term {
            match groups.iter_mut().find(|(t, _)| t == targets) {
                Some((_, members)) => members.push(b as BlockId),
                None => groups.push((targets.clone(), vec![b as BlockId])),
            }
        }
    }
    let mut changed = false;
    for (targets, members) in groups {
        if members.len() < 2 {
            continue;
        }
        let addr = f.blocks[members[0] as usize].addr;
        let index = f.new_vreg(Ty::I32);
        let fallback = f.new_vreg(Ty::I32);
        let shared = f.new_block(addr);
        f.blocks[shared as usize].term = Term::Switch {
            index,
            targets,
            fallback,
        };
        for b in members {
            let blk = &mut f.blocks[b as usize];
            let Term::Switch {
                index: i,
                fallback: fb,
                ..
            } = blk.term.clone()
            else {
                unreachable!()
            };
            let eip = blk.insts.last().map_or(blk.addr, |x| x.eip);
            blk.insts.push(Inst {
                dst: Some(index),
                op: Op::Copy(i),
                eip,
            });
            blk.insts.push(Inst {
                dst: Some(fallback),
                op: Op::Copy(fb),
                eip,
            });
            blk.term = Term::Jump(shared);
        }
        changed = true;
    }
    changed
}

/// The test code generation uses: every retreating edge goes to a block
/// that dominates its source.
pub fn is_reducible(f: &Function) -> bool {
    Cfg::of(f).reducible
}

const NONE: u32 = u32::MAX;

/// Control-flow facts of a function. Its buffers are reused by the next
/// `compute`.
#[derive(Default)]
pub struct Cfg {
    /// The blocks reachable from the entry in reverse postorder, the order
    /// of [`Function::rpo`].
    pub order: Vec<BlockId>,
    /// Every retreating edge goes to a block that dominates its source.
    pub reducible: bool,
    /// Each block's place in `order`, `u32::MAX` when unreachable.
    num: Vec<u32>,
    /// Block `b`'s successors are `succs[succ_at[b]..succ_at[b + 1]]`; the
    /// same for predecessors.
    succ_at: Vec<u32>,
    succs: Vec<BlockId>,
    pred_at: Vec<u32>,
    preds: Vec<BlockId>,
    // By place in `order`: the immediate dominator's place, and where the
    // block's subtree starts in the dominator tree's preorder, with its size.
    idom: Vec<u32>,
    subtree: Vec<(u32, u32)>,
    cursor: Vec<u32>,
    stack: Vec<(BlockId, u32)>,
}

impl Cfg {
    pub fn of(f: &Function) -> Cfg {
        let mut cfg = Cfg::default();
        cfg.compute(f);
        cfg
    }

    pub fn compute(&mut self, f: &Function) {
        let n = f.blocks.len();
        self.succs.clear();
        self.succ_at.clear();
        for b in &f.blocks {
            self.succ_at.push(self.succs.len() as u32);
            push_successors(&b.term, &mut self.succs);
        }
        self.succ_at.push(self.succs.len() as u32);
        // Counting sort by target: while filling, `pred_at[b + 1]` is where
        // block b's next predecessor goes.
        self.pred_at.clear();
        self.pred_at.resize(n + 2, 0);
        for &s in &self.succs {
            self.pred_at[s as usize + 2] += 1;
        }
        for b in 2..n + 2 {
            self.pred_at[b] += self.pred_at[b - 1];
        }
        self.preds.clear();
        self.preds.resize(self.succs.len(), 0);
        for b in 0..n {
            for k in self.succ_at[b]..self.succ_at[b + 1] {
                let at = &mut self.pred_at[self.succs[k as usize] as usize + 1];
                self.preds[*at as usize] = b as BlockId;
                *at += 1;
            }
        }
        self.number_blocks(n);
        self.find_dominators();
    }

    fn number_blocks(&mut self, n: usize) {
        self.num.clear();
        self.num.resize(n, NONE);
        self.order.clear();
        // Any number marks a block as visited until it gets its own.
        self.num[0] = 0;
        self.stack.push((0, self.succ_at[0]));
        while let Some((b, at)) = self.stack.last_mut() {
            if *at < self.succ_at[*b as usize + 1] {
                let s = self.succs[*at as usize];
                *at += 1;
                if self.num[s as usize] == NONE {
                    self.num[s as usize] = 0;
                    self.stack.push((s, self.succ_at[s as usize]));
                }
            } else {
                self.order.push(*b);
                self.stack.pop();
            }
        }
        self.order.reverse();
        for (i, &b) in self.order.iter().enumerate() {
            self.num[b as usize] = i as u32;
        }
    }

    /// Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm".
    fn find_dominators(&mut self) {
        let n = self.order.len();
        self.idom.clear();
        self.idom.resize(n, NONE);
        self.idom[0] = 0;
        let mut loops = false;
        loop {
            let mut changed = false;
            for i in 1..n {
                let mut new = NONE;
                for &p in preds_of(&self.pred_at, &self.preds, self.order[i]) {
                    let p = self.num[p as usize];
                    loops |= p != NONE && p >= i as u32;
                    if p == NONE || self.idom[p as usize] == NONE {
                        continue;
                    }
                    new = if new == NONE {
                        p
                    } else {
                        intersect(&self.idom, p, new)
                    };
                }
                if new != self.idom[i] {
                    self.idom[i] = new;
                    changed = true;
                }
            }
            // Without retreating edges the first pass saw every predecessor.
            if !changed || !loops {
                break;
            }
        }
        self.subtree.clear();
        self.subtree.resize(n, (0, 1));
        for i in (1..n).rev() {
            let size = self.subtree[i].1;
            self.subtree[self.idom[i] as usize].1 += size;
        }
        self.cursor.clear();
        self.cursor.push(1);
        for i in 1..n {
            let next = &mut self.cursor[self.idom[i] as usize];
            let start = *next;
            *next += self.subtree[i].1;
            self.subtree[i].0 = start;
            self.cursor.push(start + 1);
        }
        self.reducible = true;
        if self.retreating_into(0).next().is_some() {
            loops = true;
        }
        if loops {
            self.reducible = self
                .order
                .iter()
                .all(|&b| self.retreating_into(b).all(|p| self.dominates(b, p)));
        }
    }

    /// The number of blocks, with those that are unreachable.
    pub fn blocks(&self) -> usize {
        self.num.len()
    }

    pub fn successors(&self, b: BlockId) -> &[BlockId] {
        let b = b as usize;
        &self.succs[self.succ_at[b] as usize..self.succ_at[b + 1] as usize]
    }

    /// The blocks with an edge to `b`, reachable or not, in block order.
    pub fn predecessors(&self, b: BlockId) -> &[BlockId] {
        preds_of(&self.pred_at, &self.preds, b)
    }

    /// Place in `order`, `u32::MAX` for an unreachable block.
    pub fn number(&self, b: BlockId) -> u32 {
        self.num[b as usize]
    }

    pub fn is_reachable(&self, b: BlockId) -> bool {
        self.num[b as usize] != NONE
    }

    /// The reachable predecessors of `b` that do not come before it.
    pub fn retreating_into(&self, b: BlockId) -> impl Iterator<Item = BlockId> + '_ {
        let to = self.num[b as usize];
        self.predecessors(b).iter().copied().filter(move |&p| {
            let from = self.num[p as usize];
            from != NONE && from >= to
        })
    }

    /// The immediate dominator of a reachable block (the entry's is itself).
    pub fn idom(&self, b: BlockId) -> BlockId {
        self.order[self.idom[self.num[b as usize] as usize] as usize]
    }

    /// Whether every path from the entry to `b` goes through `a`.
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (na, nb) = (self.num[a as usize], self.num[b as usize]);
        if na == NONE || nb == NONE {
            return a == b;
        }
        let (start, size) = self.subtree[na as usize];
        self.subtree[nb as usize].0.wrapping_sub(start) < size
    }

    /// See [`crate::opt::preempt_points`].
    pub fn preempt_points(&self) -> Vec<bool> {
        (0..self.num.len() as BlockId)
            .map(|b| {
                self.successors(b).iter().any(|&s| {
                    self.num[s as usize] <= self.num[b as usize]
                        || !self.reducible && self.predecessors(s).len() > 1
                })
            })
            .collect()
    }
}

fn preds_of<'a>(pred_at: &[u32], preds: &'a [BlockId], b: BlockId) -> &'a [BlockId] {
    let b = b as usize;
    &preds[pred_at[b] as usize..pred_at[b + 1] as usize]
}

fn intersect(idom: &[u32], mut a: u32, mut b: u32) -> u32 {
    while a != b {
        while a > b {
            a = idom[a as usize];
        }
        while b > a {
            b = idom[b as usize];
        }
    }
    a
}

/// Appends what [`Term::successors`] returns.
fn push_successors(t: &Term, out: &mut Vec<BlockId>) {
    match t {
        Term::Jump(b) | Term::Call { cont: b, .. } | Term::NativeTry { fallback: b, .. } => {
            out.push(*b)
        }
        Term::Branch { t, f, .. } => {
            out.push(*t);
            if f != t {
                out.push(*f);
            }
        }
        Term::Switch { targets, .. } => {
            let start = out.len();
            out.extend_from_slice(targets);
            out[start..].sort_unstable();
            let mut end = start;
            for k in start..out.len() {
                if k == start || out[k] != out[end - 1] {
                    out[end] = out[k];
                    end += 1;
                }
            }
            out.truncate(end);
        }
        Term::Exit(_)
        | Term::Ret(_)
        | Term::JmpInd(_)
        | Term::Fault { .. }
        | Term::Native(_)
        | Term::None => {}
    }
}

fn retarget(t: &mut Term, from: BlockId, to: BlockId) {
    for s in t.successors_mut() {
        if *s == from {
            *s = to;
        }
    }
}

/// Fixes the strongly connected components of `region` (with edges into
/// `header` removed, which breaks the region's own loop), then recurses
/// into each of them.
fn fix_region(f: &mut Function, label: V, region: &[BlockId], header: Option<BlockId>) {
    let mut in_region = vec![false; f.blocks.len()];
    for &b in region {
        in_region[b as usize] = true;
    }
    let sccs = sccs(f, region, &in_region, header);
    for scc in sccs {
        let n = f.blocks.len();
        let mut in_scc = vec![false; n];
        for &b in &scc {
            in_scc[b as usize] = true;
        }
        let cyclic = scc.len() > 1 || {
            let b = scc[0];
            Some(b) != header && f.blocks[b as usize].term.successors().contains(&b)
        };
        if !cyclic {
            continue;
        }
        // Entries: blocks with a predecessor outside the component.
        let preds = f.predecessors();
        let reach = f.rpo();
        let mut reachable = vec![false; n];
        for &b in &reach {
            reachable[b as usize] = true;
        }
        let mut entries: Vec<BlockId> = scc
            .iter()
            .copied()
            .filter(|&b| {
                preds[b as usize]
                    .iter()
                    .any(|&p| reachable[p as usize] && !in_scc[p as usize])
            })
            .collect();
        entries.sort_by_key(|&b| reach.iter().position(|&x| x == b));
        if entries.is_empty() {
            continue;
        }
        if entries.len() == 1 {
            fix_region(f, label, &scc, Some(entries[0]));
            continue;
        }
        // New header dispatching on the label, and blocks that set the label
        // for each entry; every edge into an entry goes through one of them.
        // Edges from outside and from inside the component get separate
        // setters, so that only the header is entered from outside.
        let addr = f.blocks[entries[0] as usize].addr;
        let dispatch = f.new_block(addr);
        let mut body = scc.clone();
        body.push(dispatch);
        for (k, &e) in entries.iter().enumerate() {
            let ea = f.blocks[e as usize].addr;
            for inner in [false, true] {
                let from: Vec<BlockId> = preds[e as usize]
                    .iter()
                    .copied()
                    .filter(|&p| reachable[p as usize] && in_scc[p as usize] == inner)
                    .collect();
                if from.is_empty() {
                    continue;
                }
                let s = f.new_block(ea);
                f.blocks[s as usize].insts.push(Inst {
                    dst: Some(label),
                    op: Op::Const(k as u64),
                    eip: ea,
                });
                f.blocks[s as usize].term = Term::Jump(dispatch);
                for p in from {
                    retarget(&mut f.blocks[p as usize].term, e, s);
                }
                if inner {
                    body.push(s);
                }
            }
        }
        build_dispatch(f, label, dispatch, &entries, &mut body);
        fix_region(f, label, &body, Some(dispatch));
    }
}

/// Fills `dispatch` with a chain of compares on `label` (or a table for
/// many entries). Blocks it adds are appended to `body`.
fn build_dispatch(
    f: &mut Function,
    label: V,
    dispatch: BlockId,
    entries: &[BlockId],
    body: &mut Vec<BlockId>,
) {
    let addr = f.blocks[dispatch as usize].addr;
    if entries.len() > 4 {
        f.blocks[dispatch as usize].term = Term::Switch {
            index: label,
            targets: entries.to_vec(),
            fallback: label,
        };
        return;
    }
    let n = entries.len();
    if n == 2 {
        // The label is 0 or 1: branch on it directly.
        f.blocks[dispatch as usize].term = Term::Branch {
            cond: label,
            t: entries[1],
            f: entries[0],
        };
        return;
    }
    // label == 0 ? e0 : label == 1 ? e1 : ... : e(n-1)
    let mut cur = dispatch;
    for (k, &e) in entries[..n - 1].iter().enumerate() {
        let next = if k == n - 2 {
            entries[n - 1]
        } else {
            let b = f.new_block(addr);
            body.push(b);
            b
        };
        let kc = f.new_vreg(Ty::I32);
        let c = f.new_vreg(Ty::I32);
        let blk = &mut f.blocks[cur as usize];
        blk.insts.push(Inst {
            dst: Some(kc),
            op: Op::Const(k as u64),
            eip: addr,
        });
        blk.insts.push(Inst {
            dst: Some(c),
            op: Op::Bin(BinOp::I32Eq, label, kc),
            eip: addr,
        });
        blk.term = Term::Branch {
            cond: c,
            t: e,
            f: next,
        };
        cur = next;
    }
}

/// Tarjan's algorithm over the blocks of `region`, ignoring edges that
/// leave the region or go to `header`.
fn sccs(
    f: &Function,
    region: &[BlockId],
    in_region: &[bool],
    header: Option<BlockId>,
) -> Vec<Vec<BlockId>> {
    let n = f.blocks.len();
    let succs = |b: BlockId| -> Vec<BlockId> {
        f.blocks[b as usize]
            .term
            .successors()
            .into_iter()
            .filter(|&s| in_region[s as usize] && Some(s) != header)
            .collect()
    };
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<BlockId> = vec![];
    let mut next = 0u32;
    let mut out = vec![];
    for &root in region {
        if index[root as usize] != u32::MAX {
            continue;
        }
        let mut work: Vec<(BlockId, usize)> = vec![(root, 0)];
        index[root as usize] = next;
        low[root as usize] = next;
        next += 1;
        stack.push(root);
        on_stack[root as usize] = true;
        while let Some(&mut (v, ref mut i)) = work.last_mut() {
            let ss = succs(v);
            if *i < ss.len() {
                let w = ss[*i];
                *i += 1;
                if index[w as usize] == u32::MAX {
                    index[w as usize] = next;
                    low[w as usize] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w as usize] = true;
                    work.push((w, 0));
                } else if on_stack[w as usize] {
                    low[v as usize] = low[v as usize].min(index[w as usize]);
                }
            } else {
                work.pop();
                if let Some(&(p, _)) = work.last() {
                    low[p as usize] = low[p as usize].min(low[v as usize]);
                }
                if low[v as usize] == index[v as usize] {
                    let mut c = vec![];
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w as usize] = false;
                        c.push(w);
                        if w == v {
                            break;
                        }
                    }
                    out.push(c);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 0 -> 1, 0 -> 2, 1 <-> 2, 2 -> 3: a loop with two entries.
    fn two_entry_loop() -> Function {
        let mut f = Function::new(0x1000);
        for i in 0..4 {
            f.new_block(0x1000 + i * 0x10);
        }
        let c = f.new_vreg(Ty::I32);
        f.blocks[0].insts.push(Inst {
            dst: Some(c),
            op: Op::Copy(EAX),
            eip: 0x1000,
        });
        f.blocks[0].term = Term::Branch {
            cond: c,
            t: 1,
            f: 2,
        };
        f.blocks[1].term = Term::Jump(2);
        f.blocks[2].term = Term::Branch {
            cond: ECX,
            t: 1,
            f: 3,
        };
        f.blocks[3].term = Term::Ret(EAX);
        f
    }

    fn assert_matches_ir(f: &Function) {
        let cfg = Cfg::of(f);
        assert_eq!(cfg.order, f.rpo());
        let preds = f.predecessors();
        for b in 0..f.blocks.len() as BlockId {
            assert_eq!(
                cfg.successors(b),
                f.blocks[b as usize].term.successors(),
                "successors of {b}"
            );
            assert_eq!(cfg.predecessors(b), preds[b as usize]);
        }
        assert_eq!(cfg.preempt_points(), crate::opt::preempt_points(f));
        // Dominance by definition: b is out of reach without a.
        for &a in &cfg.order {
            let mut seen = vec![false; f.blocks.len()];
            let mut work = vec![0];
            while let Some(b) = work.pop() {
                if b != a && !std::mem::replace(&mut seen[b as usize], true) {
                    work.extend(cfg.successors(b));
                }
            }
            for &b in &cfg.order {
                assert_eq!(cfg.dominates(a, b), !seen[b as usize], "{a} dominates {b}");
            }
        }
    }

    #[test]
    fn facts_match_the_graph() {
        let mut nested = three_entry_loop();
        nested.blocks[4].term = Term::Switch {
            index: EAX,
            targets: vec![3, 1, 3, 2, 1],
            fallback: ECX,
        };
        // Unreachable, with edges into the graph.
        nested.new_block(0);
        nested.blocks[6].term = Term::Branch {
            cond: EAX,
            t: 1,
            f: 1,
        };
        let mut entry_loop = two_entry_loop();
        entry_loop.blocks[3].term = Term::Jump(0);
        let mut fixed = nested.clone();
        make_reducible(&mut fixed);
        for f in [&nested, &entry_loop, &fixed, &two_entry_loop()] {
            assert_matches_ir(f);
        }
    }

    #[test]
    fn fixes_two_entry_loop() {
        let mut f = two_entry_loop();
        assert!(!is_reducible(&f));
        assert!(make_reducible(&mut f));
        assert!(is_reducible(&f));
    }

    #[test]
    fn fixes_loop_through_entry_block() {
        // 0 <-> 1 and 2 -> 0, 2 -> 1 after an entry branch: block 0 is a
        // loop entry and the function entry.
        let mut f = two_entry_loop();
        f.blocks[3].term = Term::Branch {
            cond: EDX,
            t: 0,
            f: 3,
        };
        assert!(make_reducible(&mut f));
        assert!(is_reducible(&f));
    }

    /// Entries 1, 2, 3 all reachable from 0 and each other in a ring.
    fn three_entry_loop() -> Function {
        let mut f = Function::new(0x1000);
        for i in 0..6 {
            f.new_block(0x1000 + i * 0x10);
        }
        f.blocks[0].term = Term::Branch {
            cond: EAX,
            t: 1,
            f: 4,
        };
        f.blocks[4].term = Term::Branch {
            cond: ECX,
            t: 2,
            f: 3,
        };
        f.blocks[1].term = Term::Branch {
            cond: EDX,
            t: 2,
            f: 5,
        };
        f.blocks[2].term = Term::Jump(3);
        f.blocks[3].term = Term::Jump(1);
        f.blocks[5].term = Term::Ret(EAX);
        f
    }

    /// Follows the graph from block 0 with the given branch decisions
    /// (`EAX`, `ECX`, `EDX` as booleans), evaluating dispatch compares, and
    /// returns the original blocks visited, up to `steps` of them.
    fn walk(f: &Function, eax: bool, ecx: bool, edx: bool, steps: usize) -> Vec<BlockId> {
        use std::collections::HashMap;
        let mut vals: HashMap<V, u64> = HashMap::new();
        vals.insert(EAX, eax as u64);
        vals.insert(ECX, ecx as u64);
        vals.insert(EDX, edx as u64);
        let mut b = 0;
        let mut seen = vec![];
        for _ in 0..1000 {
            if b < 6 {
                seen.push(b);
                if seen.len() == steps {
                    break;
                }
            }
            for i in &f.blocks[b as usize].insts {
                let v = match i.op {
                    Op::Const(c) => c,
                    Op::Bin(BinOp::I32Eq, x, y) => (vals[&x] == vals[&y]) as u64,
                    _ => unreachable!(),
                };
                vals.insert(i.dst.unwrap(), v);
            }
            b = match &f.blocks[b as usize].term {
                Term::Jump(t) => *t,
                Term::Branch { cond, t, f } => {
                    if vals[cond] != 0 {
                        *t
                    } else {
                        *f
                    }
                }
                _ => break,
            };
        }
        seen
    }

    #[test]
    fn three_entries_keep_their_paths() {
        let orig = three_entry_loop();
        let mut f = orig.clone();
        assert!(make_reducible(&mut f));
        assert!(is_reducible(&f));
        // Original blocks keep their code and terminators except for
        // retargeted edges; every path visits the same original blocks.
        for &(a, c, d) in &[
            (true, false, false),
            (false, true, true),
            (false, false, true),
            (true, true, false),
        ] {
            assert_eq!(
                walk(&orig, a, c, d, 12),
                walk(&f, a, c, d, 12),
                "eax={a} ecx={c} edx={d}"
            );
        }
    }

    /// An interpreter shape: two table jumps over the same handlers, each
    /// handler ending in one of them.
    #[test]
    fn merges_duplicated_dispatch() {
        let mut f = Function::new(0x1000);
        for i in 0..5 {
            f.new_block(0x1000 + i * 0x10);
        }
        let fb = f.new_vreg(Ty::I32);
        f.blocks[0].term = Term::Switch {
            index: EAX,
            targets: vec![1, 2],
            fallback: fb,
        };
        f.blocks[1].term = Term::Jump(3);
        f.blocks[2].term = Term::Branch {
            cond: ECX,
            t: 4,
            f: 3,
        };
        f.blocks[3].term = Term::Switch {
            index: EDX,
            targets: vec![1, 2],
            fallback: fb,
        };
        f.blocks[4].term = Term::Ret(EAX);
        assert!(!is_reducible(&f));
        assert!(merge_switches(&mut f));
        let switches = f
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Term::Switch { .. }))
            .count();
        assert_eq!(switches, 1);
        make_reducible(&mut f);
        assert!(is_reducible(&f));
    }

    #[test]
    fn leaves_reducible_alone() {
        let mut f = two_entry_loop();
        f.blocks[0].term = Term::Jump(1);
        assert!(is_reducible(&f));
        assert!(!make_reducible(&mut f));
    }
}
