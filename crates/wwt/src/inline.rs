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
use std::hash::{BuildHasherDefault, Hasher};

use crate::ir::*;
use crate::opt::operands::{change_reads, change_term_reads};

/// Callees up to this many IR instructions are inlined at every call site.
const SMALL: usize = 150;
/// Larger callees are inlined only when they have at most `FEW_SITES` direct
/// call sites in the module, up to this size.
const MEDIUM: usize = 1500;
const FEW_SITES: usize = 2;
/// A caller stops growing past this many instructions.
const MAX_CALLER: usize = 6000;

/// Keyed by code addresses, which need no protection against collisions.
type ByAddress<T> = HashMap<u64, T, BuildHasherDefault<AddressHasher>>;

#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        let x = (self.0 ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = x ^ x >> 32;
    }
}

fn size(f: &Function) -> usize {
    f.blocks.iter().map(|b| b.insts.len() + 1).sum()
}

/// How much an inlined return grows its caller by: it becomes a comparison
/// with the expected address and a block that leaves the function.
const RETURN_SIZE: usize = 3;

/// How many returns `f` has.
fn returns(f: &Function) -> usize {
    f.blocks
        .iter()
        .filter(|b| matches!(b.term, Term::Ret(_)))
        .count()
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

/// A direct call: its block, its target, and where it continues.
#[derive(Clone, Copy)]
struct Call {
    block: BlockId,
    target: u64,
    ret: u64,
    cont: BlockId,
}

fn direct_calls(f: &Function) -> impl Iterator<Item = Call> + '_ {
    f.blocks.iter().enumerate().filter_map(|(b, blk)| {
        let Term::Call {
            target: CallTarget::Direct(target),
            ret,
            cont,
        } = blk.term
        else {
            return None;
        };
        Some(Call {
            block: b as BlockId,
            target,
            ret,
            cont,
        })
    })
}

/// The bodies to inline, as they were before any inlining.
pub struct Bodies<'a>(Vec<&'a Function>);

/// A function that calls are inlined into.
pub struct Caller<'a> {
    /// Its index among the functions the plan was made for.
    pub index: usize,
    /// Its size in IR instructions once inlined into.
    pub size: usize,
    func: Before<'a>,
    /// The calls to replace, in that order, and which of the bodies by.
    calls: Vec<(Call, usize)>,
}

/// A caller as it was before inlining.
enum Before<'a> {
    /// Nothing else needs it: what it holds moves to the new function.
    Own(&'a mut Function),
    /// One of the bodies.
    Body(&'a Function),
}

/// What to inline where, decided for a whole module before any of its
/// functions changes. Each caller can then be handled on its own, in any
/// order or at the same time as others: that takes nothing but the caller
/// and the bodies. The functions made that way replace the callers once all
/// of them are made.
pub struct Plan<'a> {
    /// In the order of their indexes.
    pub callers: Vec<Caller<'a>>,
    pub bodies: Bodies<'a>,
}

impl<'a> Plan<'a> {
    /// Small callees into their callers across `funcs`, one level deep.
    pub fn new(funcs: &'a mut [Function]) -> Plan<'a> {
        let mut sites = ByAddress::<usize>::default();
        for call in funcs.iter().flat_map(direct_calls) {
            *sites.entry(call.target).or_default() += 1;
        }
        let sizes: Vec<usize> = funcs.iter().map(size).collect();
        let inlinable: ByAddress<Callee> = funcs
            .iter()
            .enumerate()
            .filter(|&(i, g)| {
                let few = || sites.get(&g.entry).copied().unwrap_or(0) <= FEW_SITES;
                (sizes[i] <= SMALL || sizes[i] <= MEDIUM && few()) && is_inlinable(g)
            })
            .map(|(i, g)| (g.entry, Callee::new(i, g, sizes[i])))
            .collect();
        Plan::choose(funcs, |i, f, calls| {
            let mut total = sizes[i];
            for call in direct_calls(f).filter(|c| c.target != f.entry) {
                if let Some(g) = inlinable.get(&call.target) {
                    if total + g.size <= MAX_CALLER {
                        total += g.inlined;
                        calls.push((call, g.index));
                    }
                }
            }
            total
        })
    }

    /// Direct calls still present after ordinary inlining, those of the
    /// profile `edges` (caller, callee) first to last. The profile ranks
    /// opportunities but never supplies a control-flow target.
    pub fn profiled(funcs: &'a mut [Function], edges: &[(u64, u64)]) -> Plan<'a> {
        let mut callers = ByAddress::<ByAddress<usize>>::default();
        let mut callees = ByAddress::<Option<Callee>>::default();
        for (rank, &(caller, target)) in edges.iter().take(512).enumerate() {
            if caller != target {
                callers
                    .entry(caller)
                    .or_default()
                    .entry(target)
                    .or_insert(rank);
                callees.insert(target, None);
            }
        }
        for (i, g) in funcs.iter().enumerate() {
            if let Some(callee) = callees.get_mut(&g.entry) {
                let n = size(g);
                if n <= MEDIUM && is_inlinable(g) {
                    *callee = Some(Callee::new(i, g, n));
                }
            }
        }
        Plan::choose(funcs, |_, f, calls| {
            let Some(ranks) = callers.get(&f.entry) else {
                return 0;
            };
            let mut ranked: Vec<(usize, Call, &Callee)> = direct_calls(f)
                .filter_map(|c| {
                    let rank = *ranks.get(&c.target)?;
                    Some((rank, c, callees.get(&c.target)?.as_ref()?))
                })
                .collect();
            ranked.sort_unstable_by_key(|&(rank, c, _)| (rank, c.block));
            let before = size(f);
            let mut remaining = MEDIUM.min(MAX_CALLER.saturating_sub(before));
            let mut total = before;
            for (_, call, g) in ranked {
                if g.inlined <= remaining {
                    remaining -= g.inlined;
                    total += g.inlined;
                    calls.push((call, g.index));
                }
            }
            total
        })
    }

    /// `pick` lists the calls to inline into a function, with the indexes of
    /// their callees, and returns the function's size after that.
    fn choose(
        funcs: &'a mut [Function],
        mut pick: impl FnMut(usize, &Function, &mut Vec<(Call, usize)>) -> usize,
    ) -> Plan<'a> {
        const UNUSED: usize = usize::MAX;
        let mut chosen = vec![];
        let mut body = vec![UNUSED; funcs.len()];
        for (i, f) in funcs.iter().enumerate() {
            let mut calls = vec![];
            let size = pick(i, f, &mut calls);
            for &(_, g) in &calls {
                body[g] = 0;
            }
            chosen.push((calls, size));
        }
        let mut callers = vec![];
        let mut bodies = vec![];
        for (index, (func, (mut calls, size))) in funcs.iter_mut().zip(chosen).enumerate() {
            let func = if body[index] == UNUSED {
                Before::Own(func)
            } else {
                body[index] = bodies.len();
                bodies.push(&*func);
                Before::Body(func)
            };
            if !calls.is_empty() {
                calls.shrink_to_fit();
                callers.push(Caller {
                    index,
                    size,
                    func,
                    calls,
                });
            }
        }
        for (_, g) in callers.iter_mut().flat_map(|c| &mut c.calls) {
            *g = body[*g];
        }
        Plan {
            callers,
            bodies: Bodies(bodies),
        }
    }

    /// Inlines into every caller. Returns the new functions and what they
    /// replace.
    fn apply(self) -> Vec<(usize, Function)> {
        let callers = self.callers.into_iter();
        callers.map(|c| (c.index, c.inline(&self.bodies))).collect()
    }
}

/// A function that can be inlined.
struct Callee {
    index: usize,
    size: usize,
    /// How much a caller grows by it.
    inlined: usize,
}

impl Callee {
    fn new(index: usize, g: &Function, size: usize) -> Callee {
        Callee {
            index,
            size,
            inlined: size + RETURN_SIZE * returns(g),
        }
    }
}

impl Caller<'_> {
    /// The function with the calls replaced by the bodies. It needs
    /// optimizing again.
    pub fn inline(self, bodies: &Bodies) -> Function {
        let (mut blocks, mut vregs) = (0, 0);
        for &(_, g) in &self.calls {
            let n = returns(bodies.0[g]);
            blocks += bodies.0[g].blocks.len() + n;
            vregs += bodies.0[g].vtypes.len() - NUM_STATE as usize + 2 * n;
        }
        let mut f = match self.func {
            Before::Own(f) => Function {
                blocks: with_room(std::mem::take(&mut f.blocks), blocks),
                vtypes: with_room(std::mem::take(&mut f.vtypes), vregs),
                abi: f.abi.clone(),
                ..*f
            },
            Before::Body(f) => Function {
                blocks: copy_with_room(&f.blocks, blocks),
                vtypes: copy_with_room(&f.vtypes, vregs),
                abi: f.abi.clone(),
                ..*f
            },
        };
        for (call, g) in self.calls {
            let entry = splice(&mut f, bodies.0[g], call.ret, call.cont);
            f.blocks[call.block as usize].term = Term::Jump(entry);
        }
        f
    }
}

fn with_room<T>(mut v: Vec<T>, more: usize) -> Vec<T> {
    v.reserve_exact(more);
    v
}

fn copy_with_room<T: Clone>(of: &[T], more: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(of.len() + more);
    v.extend_from_slice(of);
    v
}

/// Puts the functions a plan made where they belong. Returns their indexes.
fn replace(funcs: &mut [Function], new: Vec<(usize, Function)>) -> Vec<usize> {
    let put = |(i, f)| {
        funcs[i] = f;
        i
    };
    new.into_iter().map(put).collect()
}

/// Inlines small callees into their callers across `funcs` (see
/// [`Plan::new`]). Returns the indexes of the functions that changed (they
/// need optimizing again).
pub fn inline_calls(funcs: &mut [Function]) -> Vec<usize> {
    let new = Plan::new(funcs).apply();
    replace(funcs, new)
}

/// Inlines what a profile names (see [`Plan::profiled`]). Returns the
/// indexes of the functions that changed.
#[cfg(test)]
fn inline_profiled(funcs: &mut [Function], edges: &[(u64, u64)]) -> Vec<usize> {
    let new = Plan::profiled(funcs, edges).apply();
    replace(funcs, new)
}

/// Copies `g` into `f`, returning the block that starts it. Returns of `g`
/// continue at `cont` when they pop `ret`, and leave the function for the
/// popped address otherwise.
fn splice(f: &mut Function, g: &Function, ret: u64, cont: BlockId) -> BlockId {
    let base = f.blocks.len() as BlockId;
    // State vregs are the machine's own; temporaries get fresh numbers.
    let shift = f.vtypes.len() as V - NUM_STATE;
    let map = |v: &mut V| {
        if *v >= NUM_STATE {
            *v += shift;
        }
    };
    f.vtypes.extend_from_slice(&g.vtypes[NUM_STATE as usize..]);
    for gb in &g.blocks {
        let returns = matches!(gb.term, Term::Ret(_));
        let mut insts = Vec::with_capacity(gb.insts.len() + if returns { 2 } else { 0 });
        insts.extend(gb.insts.iter().cloned().map(|mut inst| {
            if let Some(d) = &mut inst.dst {
                map(d);
            }
            change_reads(&mut inst.op, map);
            inst
        }));
        let mut term = gb.term.clone();
        change_term_reads(&mut term, map);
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

    /// Callers made on threads of their own, from callees that are callers
    /// themselves, are what `inline_calls` makes in turn.
    #[test]
    fn callers_do_not_depend_on_each_other() {
        let (f, h) = caller_and_callee();
        let at = |entry: u64, target: u64| {
            let mut f = f.clone();
            f.entry = entry;
            f.blocks[0].term = Term::Call {
                target: CallTarget::Direct(target),
                ret: entry + 5,
                cont: 1,
            };
            f
        };
        let mut in_turn = vec![
            at(0x1000, 0x3000),
            at(0x3000, 0x1000),
            at(0x4000, 0x2000),
            h,
        ];
        let mut funcs = in_turn.clone();
        let changed = inline_calls(&mut in_turn);
        let Plan { callers, bodies } = Plan::new(&mut funcs);
        let new: Vec<(usize, usize, Function)> = std::thread::scope(|s| {
            let bodies = &bodies;
            let run = |c: Caller<'_>| (c.index, c.size, c.inline(bodies));
            let tasks: Vec<_> = callers
                .into_iter()
                .rev()
                .map(|c| s.spawn(move || run(c)))
                .collect();
            tasks.into_iter().rev().map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(changed, vec![0, 1, 2]);
        for ((i, planned, f), at) in new.iter().zip(changed) {
            assert_eq!(*i, at);
            assert_eq!(*planned, size(f));
            assert_eq!(f.blocks, in_turn[at].blocks);
            assert_eq!(f.vtypes, in_turn[at].vtypes);
        }
    }
}
