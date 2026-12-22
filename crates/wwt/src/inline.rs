//! Inlining of small functions into their callers.
//!
//! A translated call costs far more than an x86 one: the caller writes its
//! dirty registers back to the CPU struct, the callee loads what it reads
//! and writes back what it changed, and the caller reloads everything live
//! after the call. For small callees that is most of their time. Inlining
//! splices the callee's blocks into the caller instead, where the x86 state
//! simply stays in the caller's locals.
//!
//! x86 semantics are kept: the `call` still pushes its return address
//! (the block ending in `Term::Call` did that), and the callee's `ret` pops
//! it and continues inline only when it is the expected address, leaving
//! the function for that address otherwise, which is what the caller's
//! check after a real call does. Faults inside the inlined code report the
//! callee's instruction addresses and the full register state.
//!
//! Callees may make calls of their own, which keep their checks: the call
//! comes back into the inlined body, now in the caller's frame. Callees with
//! tail jumps or indirect jumps are not inlined: those leave the caller's
//! frame, and its return would then reach its own caller's check unexpected
//! and go through the dispatcher.

use std::collections::HashMap;

use crate::ir::*;

/// Callees up to this many IR instructions are inlined at every call site.
const SMALL: usize = 150;
/// Larger callees are inlined only when they have at most `FEW_SITES` direct
/// call sites in the module, up to this size.
const MEDIUM: usize = 1500;
const FEW_SITES: usize = 2;
/// A caller stops growing past this many instructions.
const MAX_CALLER: usize = 6000;

fn size(f: &Function) -> usize {
    f.blocks.iter().map(|b| b.insts.len() + 1).sum()
}

/// Whether `f` can be inlined: every way out of it is a return or a fault,
/// and every call comes back into it.
fn is_inlinable(f: &Function) -> bool {
    f.blocks.iter().all(|b| {
        matches!(
            b.term,
            Term::Jump(_)
                | Term::Branch { .. }
                | Term::Call { .. }
                | Term::Ret(_)
                | Term::Fault { .. }
                | Term::None
        )
    })
}

/// Inlines small callees into their callers across `funcs`, one level deep
/// (from the bodies before inlining). Returns the indexes of the functions
/// that changed (they need optimizing again).
pub fn inline_calls(funcs: &mut [Function]) -> Vec<usize> {
    let plan = InlinePlan::new(funcs);
    (0..funcs.len())
        .filter(|&i| plan.apply(&mut funcs[i]))
        .collect()
}

/// The bodies `inline_calls` copies into their callers, as they are before
/// inlining: with these, every caller can be handled on its own.
pub(crate) struct InlinePlan(HashMap<u64, Function>);

impl InlinePlan {
    pub(crate) fn new(funcs: &[Function]) -> InlinePlan {
        InlinePlan(inlinable(funcs))
    }

    /// Inlines callees into `f`. Returns whether it changed.
    pub(crate) fn apply(&self, f: &mut Function) -> bool {
        inline_into(f, &self.0)
    }
}

fn inlinable(funcs: &[Function]) -> HashMap<u64, Function> {
    let mut sites: HashMap<u64, usize> = HashMap::new();
    for f in funcs.iter() {
        for b in &f.blocks {
            if let Term::Call {
                target: CallTarget::Direct(t),
                ..
            } = b.term
            {
                *sites.entry(t).or_default() += 1;
            }
        }
    }
    funcs
        .iter()
        .filter(|g| {
            let n = size(g);
            is_inlinable(g)
                && (n <= SMALL
                    || (n <= MEDIUM && sites.get(&g.entry).copied().unwrap_or(0) <= FEW_SITES))
        })
        .map(|g| (g.entry, g.clone()))
        .collect()
}

fn inline_into(f: &mut Function, inlinable: &HashMap<u64, Function>) -> bool {
    let mut any = false;
    // Call sites present before inlining.
    let calls: Vec<BlockId> = (0..f.blocks.len() as BlockId)
        .filter(|&b| matches!(f.blocks[b as usize].term, Term::Call { target: CallTarget::Direct(t), .. } if inlinable.contains_key(&t) && t != f.entry))
        .collect();
    for b in calls {
        let Term::Call {
            target: CallTarget::Direct(t),
            ret,
            cont,
        } = f.blocks[b as usize].term.clone()
        else {
            unreachable!()
        };
        let g = &inlinable[&t];
        if size(f) + size(g) > MAX_CALLER {
            continue;
        }
        let entry = splice(f, g, ret, cont);
        f.blocks[b as usize].term = Term::Jump(entry);
        any = true;
    }
    any
}

/// Consider only direct calls still present after ordinary inlining. The profile
/// ranks opportunities but never supplies a control-flow target.
pub(crate) fn inline_profiled(funcs: &mut [Function], edges: &[(u64, u64)]) -> Vec<usize> {
    let mut callers = HashMap::<u64, HashMap<u64, usize>>::new();
    let mut targets = std::collections::HashSet::new();
    for (rank, &(caller, target)) in edges.iter().take(512).enumerate() {
        if caller != target {
            callers
                .entry(caller)
                .or_default()
                .entry(target)
                .or_insert(rank);
            targets.insert(target);
        }
    }
    // Snapshot before mutating callers so a chain cannot expand transitively.
    let bodies: HashMap<_, _> = funcs
        .iter()
        .filter(|g| targets.contains(&g.entry) && size(g) <= MEDIUM && is_inlinable(g))
        .map(|g| (g.entry, g.clone()))
        .collect();
    let mut changed = Vec::new();
    for (i, f) in funcs.iter_mut().enumerate() {
        let Some(ranks) = callers.get(&f.entry) else {
            continue;
        };
        let mut sites = Vec::new();
        for (b, block) in f.blocks.iter().enumerate() {
            if let Term::Call {
                target: CallTarget::Direct(t),
                ret,
                cont,
            } = block.term
            {
                if let (Some(&rank), Some(g)) = (ranks.get(&t), bodies.get(&t)) {
                    sites.push((rank, b, g, ret, cont));
                }
            }
        }
        sites.sort_unstable_by_key(|&(rank, b, ..)| (rank, b));
        let mut remaining = MEDIUM.min(MAX_CALLER.saturating_sub(size(f)));
        for (_, b, g, ret, cont) in sites {
            // Each return also adds a comparison and a mismatch exit.
            let cost = size(g)
                + 3 * g
                    .blocks
                    .iter()
                    .filter(|b| matches!(b.term, Term::Ret(_)))
                    .count();
            if cost > remaining {
                continue;
            }
            remaining -= cost;
            let entry = splice(f, g, ret, cont);
            f.blocks[b].term = Term::Jump(entry);
            if changed.last() != Some(&i) {
                changed.push(i);
            }
        }
    }
    changed
}

/// Copies `g` into `f`, returning the block that starts it. Returns of `g`
/// continue at `cont` when they pop `ret`, and leave the function for the
/// popped address otherwise.
fn splice(f: &mut Function, g: &Function, ret: u64, cont: BlockId) -> BlockId {
    let base = f.blocks.len() as BlockId;
    // State vregs are the machine's own; temporaries get fresh numbers.
    let mut vmap: Vec<V> = Vec::with_capacity(g.vtypes.len());
    for (v, &ty) in g.vtypes.iter().enumerate() {
        vmap.push(if (v as u32) < NUM_STATE {
            v as V
        } else {
            f.new_vreg(ty)
        });
    }
    let map = |v: &mut V| *v = vmap[*v as usize];
    for gb in &g.blocks {
        let mut insts = gb.insts.clone();
        for inst in &mut insts {
            if let Some(d) = &mut inst.dst {
                map(d);
            }
            for u in inst.op.uses_mut() {
                map(u);
            }
        }
        let mut term = gb.term.clone();
        for u in term.uses_mut() {
            map(u);
        }
        for s in term.successors_mut() {
            *s += base;
        }
        f.blocks.push(Block {
            addr: gb.addr,
            insts,
            term,
        });
    }
    // Returns: continue inline at the expected address, else leave.
    for k in base..f.blocks.len() as BlockId {
        let Term::Ret(v) = f.blocks[k as usize].term else {
            continue;
        };
        let addr = f.blocks[k as usize].addr;
        let eip = f.blocks[k as usize].insts.last().map_or(addr, |i| i.eip);
        // The popped address is i64 in 64-bit code.
        let rty = f.ty(v);
        let kc = f.new_vreg(rty);
        let c = f.new_vreg(Ty::I32);
        let leave = f.new_block(addr);
        f.blocks[leave as usize].term = Term::JmpInd(v);
        let blk = &mut f.blocks[k as usize];
        blk.insts.push(Inst {
            dst: Some(kc),
            op: Op::Const(ret),
            eip,
        });
        blk.insts.push(Inst {
            dst: Some(c),
            op: Op::Bin(
                if rty == Ty::I64 {
                    BinOp::I64Eq
                } else {
                    BinOp::I32Eq
                },
                v,
                kc,
            ),
            eip,
        });
        blk.term = Term::Branch {
            cond: c,
            t: cont,
            f: leave,
        };
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f: push ret; call g; (cont) ret eax. g: eax = ecx + 1; ret.
    fn caller_and_callee() -> (Function, Function) {
        let mut g = Function::new(0x2000);
        g.new_block(0x2000);
        let one = g.new_vreg(Ty::I32);
        let ra = g.new_vreg(Ty::I32);
        g.blocks[0].insts = vec![
            Inst {
                dst: Some(one),
                op: Op::Const(1),
                eip: 0x2000,
            },
            Inst {
                dst: Some(EAX),
                op: Op::Bin(BinOp::I32Add, ECX, one),
                eip: 0x2000,
            },
            Inst {
                dst: Some(ra),
                op: Op::Load {
                    addr: ESP,
                    mem: Mem::guest(4),
                },
                eip: 0x2003,
            },
        ];
        g.blocks[0].term = Term::Ret(ra);
        let mut f = Function::new(0x1000);
        f.new_block(0x1000);
        f.new_block(0x1005);
        f.blocks[0].term = Term::Call {
            target: CallTarget::Direct(0x2000),
            ret: 0x1005,
            cont: 1,
        };
        f.blocks[1].term = Term::Ret(EAX);
        (f, g)
    }

    #[test]
    fn inlines_a_leaf() {
        let (f, g) = caller_and_callee();
        let mut funcs = vec![f, g];
        let changed = inline_calls(&mut funcs);
        assert_eq!(changed, vec![0]);
        let f = &funcs[0];
        assert!(matches!(f.blocks[0].term, Term::Jump(2)));
        // The inlined return checks the address and continues at block 1.
        match &f.blocks[2].term {
            Term::Branch { t, f: leave, .. } => {
                assert_eq!(*t, 1);
                assert!(matches!(
                    funcs[0].blocks[*leave as usize].term,
                    Term::JmpInd(_)
                ));
            }
            t => panic!("{t:?}"),
        }
        // The callee itself is unchanged.
        assert!(matches!(funcs[1].blocks[0].term, Term::Ret(_)));
    }

    #[test]
    fn profile_does_not_override_control_flow_or_target_eligibility() {
        let (f, g) = caller_and_callee();
        let mut funcs = [f, g];
        let edges = [(0x1000, 0x2000)];
        assert!(inline_profiled(&mut funcs, &[(0x2000, 0x1000), (0x1000, 0x3000)]).is_empty());
        funcs[1].blocks[0].term = Term::Exit(0x3000);
        assert!(inline_profiled(&mut funcs, &edges).is_empty());
        funcs[1].blocks[0].term = Term::Ret(EAX);
        funcs[0].blocks[0].term = Term::Call {
            target: CallTarget::Indirect(ECX),
            ret: 0x1005,
            cont: 1,
        };
        assert!(inline_profiled(&mut funcs, &edges).is_empty());
    }

    #[test]
    fn profile_respects_priority_growth_and_return_checks() {
        let (mut f, mut g) = caller_and_callee();
        f.new_block(0x100a);
        f.blocks[1].term = Term::Call {
            target: CallTarget::Direct(0x3000),
            ret: 0x100a,
            cont: 2,
        };
        f.blocks[2].term = Term::Ret(EAX);
        let mut h = g.clone();
        h.entry = 0x3000;
        h.blocks[0].addr = h.entry;
        // Each body fits separately. Copying both would exceed the growth limit.
        for body in [&mut g, &mut h] {
            for _ in 0..MEDIUM / 2 {
                body.new_block(body.entry);
            }
        }
        let mut funcs = [f, g, h];
        let edges = [(0x1000, 0x3000), (0x1000, 0x2000), (0x1000, 0x3000)];
        assert_eq!(inline_profiled(&mut funcs, &edges), vec![0]);
        let f = &funcs[0];
        assert!(matches!(f.blocks[0].term, Term::Call { .. }));
        assert!(matches!(f.blocks[1].term, Term::Jump(3)));
        let Term::Branch { t: 2, f: leave, .. } = f.blocks[3].term else {
            panic!()
        };
        assert!(matches!(f.blocks[leave as usize].term, Term::JmpInd(_)));
        assert!(size(f) <= MEDIUM + 3);
    }

    #[test]
    fn leaves_callees_with_tail_jumps_alone() {
        let (f, mut g) = caller_and_callee();
        g.blocks[0].term = Term::Exit(0x3000);
        let mut funcs = vec![f, g];
        assert!(inline_calls(&mut funcs).is_empty());
    }

    /// g: call h; (cont) ret. Its call now continues in f's copy of g.
    #[test]
    fn inlines_a_callee_that_calls() {
        let (f, mut g) = caller_and_callee();
        let ret = g.blocks[0].term.clone();
        let cont = g.new_block(0x2008);
        g.blocks[cont as usize].term = ret;
        g.blocks[0].term = Term::Call {
            target: CallTarget::Direct(0x3000),
            ret: 0x2008,
            cont,
        };
        let mut funcs = vec![f, g];
        assert_eq!(inline_calls(&mut funcs), vec![0]);
        let f = &funcs[0];
        assert!(matches!(f.blocks[0].term, Term::Jump(2)));
        assert!(matches!(
            f.blocks[2].term,
            Term::Call {
                target: CallTarget::Direct(0x3000),
                ret: 0x2008,
                cont: 3
            }
        ));
        assert!(matches!(f.blocks[3].term, Term::Branch { t: 1, .. }));
    }
}
