//! Which flags the code from each block's start reads (see [`FlagNeeds`]).

use super::{term_sync, StateMask};
use crate::ir::*;

/// Fills in the blocks' `flag_needs`. `by_kind` are the instructions, by
/// block and index and in that order, that `lower_flags` made for the kind of
/// flags it knew the block is entered with. A thread that resumes at the
/// block has to be told the kind.
pub(super) fn find(f: &mut Function, by_kind: &[(BlockId, u32)]) {
    // Needs are sets: bit 0 for what is needed whatever comes after the
    // block, bit k + 1 for what is needed when its end needs flag k. A value
    // computed from the flags, such as the carry `inc` keeps, is needed as far
    // as what is computed from it.
    let shared = shared_values(f);
    let value = |v: V| v.checked_sub(NUM_STATE).map(|t| t as usize);
    let flag = |v: V| FLAG_STATE.iter().position(|&f| f == v);
    let mut values = vec![0u8; shared.len()];
    let mut by_kind = by_kind.iter().rev().peekable();
    for (b, block) in f.blocks.iter_mut().enumerate().rev() {
        let mut flags: [u8; FLAG_STATE.len()] = std::array::from_fn(|k| 2 << k);
        let need = |v: V, by: u8, flags: &mut [u8], values: &mut [u8]| {
            if let Some(k) = flag(v) {
                flags[k] |= by;
            } else if let Some(t) = value(v) {
                values[t] |= by;
            }
        };
        for v in block.term.uses() {
            need(v, 1, &mut flags, &mut values);
        }
        for (i, inst) in block.insts.iter().enumerate().rev() {
            let knew_kind = by_kind.next_if_eq(&&(b as BlockId, i as u32)).is_some();
            let result = match inst.dst {
                None => 1,
                Some(v) => match (flag(v), value(v)) {
                    (Some(k), _) => std::mem::take(&mut flags[k]),
                    (_, Some(t)) => std::mem::take(&mut values[t]) | shared[t] as u8,
                    _ => 1,
                },
            };
            let by = result | (inst.op.has_side_effects() || inst.op.may_fault()) as u8;
            if by == 0 {
                continue;
            }
            if knew_kind {
                need(FK, by, &mut flags, &mut values);
            }
            for v in inst.op.uses() {
                need(v, by, &mut flags, &mut values);
            }
        }
        block.flag_needs = FlagNeeds::new(flags);
    }
}

/// By vreg that is not state: whether a block uses it that did not compute it.
fn shared_values(f: &Function) -> Vec<bool> {
    let first = NUM_STATE as usize;
    let mut shared = vec![false; f.vtypes.len() - first];
    let mut computed_in = vec![BlockId::MAX; shared.len()];
    for (b, block) in f.blocks.iter().enumerate() {
        let mut uses = |uses: Uses, computed_in: &[BlockId]| {
            for v in uses.into_iter().filter(|&v| v >= NUM_STATE) {
                let t = v as usize - first;
                shared[t] |= computed_in[t] != b as BlockId;
            }
        };
        for inst in &block.insts {
            uses(inst.op.uses(), &computed_in);
            if let Some(v) = inst.dst.filter(|&v| v >= NUM_STATE) {
                computed_in[v as usize - first] = b as BlockId;
            }
        }
        uses(block.term.uses(), &computed_in);
    }
    shared
}

/// Adds what the code after each block needs to its `flag_needs`, now that
/// `f.abi` says which calls and returns read the flags. Does nothing to blocks
/// that were settled before, in this function or in one inlined into it.
pub(super) fn settle(f: &mut Function) {
    let all: StateMask = FLAG_STATE.iter().map(|&v| 1u64 << v).sum();
    let leaves = |b: BlockId, term: &Term| term.syncs() && term_sync(f, b) & all != 0;
    let leaves: Vec<bool> = (0..)
        .zip(&f.blocks)
        .map(|(b, x)| leaves(b, &x.term))
        .collect();
    let mut needed = vec![0u8; f.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (b, block) in f.blocks.iter().enumerate().rev() {
            let mut at_end = if leaves[b] { FlagNeeds::ALL } else { 0 };
            // A callee sets the flags the code after the call finds.
            if !matches!(block.term, Term::Call { .. }) {
                for s in block.term.successors() {
                    at_end |= needed[s as usize];
                }
            }
            let at_start = block.flag_needs.at_start(at_end);
            changed |= needed[b] != at_start;
            needed[b] = at_start;
        }
    }
    for (block, needed) in f.blocks.iter_mut().zip(needed) {
        block.flag_needs = FlagNeeds::always(needed);
    }
}
