//! Re-entry at loop headers, so long-running loops reach optimized code.
//!
//! Engines compile a WebAssembly function first with a baseline compiler
//! and switch to optimized code only for later calls: V8 has no on-stack
//! replacement for WebAssembly. A translated function that is entered once
//! and then loops for a long time (an interpreter's dispatch loop, a
//! program's main loop) keeps running baseline code, which for translated
//! code is several times slower than optimized code.
//!
//! Every loop header where only x86 state is live (state can be written
//! back to the CPU struct and reloaded; temporaries cannot) gets a counter
//! on its back edges. When it runs out, the function writes its state back,
//! records the header in `cpu.RESUME` and tail-calls itself; the new
//! activation, optimized once the engine has compiled it, jumps straight
//! back to the header. A new first block reads `cpu.RESUME` on every entry.

use crate::abi::cpu;
use crate::ir::*;
use crate::opt::{self, Analysis};
use crate::reducible::Cfg;

/// Back edges between re-entries.
pub const PERIOD: u32 = 1 << 16;

fn native(offset: u32) -> Mem {
    Mem::native(4, offset)
}

pub struct Reentry {
    /// The lifted entry after block zero is replaced by the OSR dispatcher.
    pub moved_entry: BlockId,
    pub latches: Vec<BlockId>,
}

/// The headers of `f` that get a re-entry point, and `f`'s analysis if it
/// took one to tell. `cfg` describes `f`, which must be reducible.
pub fn headers(f: &Function, cfg: &Cfg) -> (Vec<BlockId>, Option<Analysis>) {
    // Only outermost loops: making an inner loop's header reachable from
    // the entry would give its enclosing loop a second entry (irreducible).
    let mut headers: Vec<BlockId> = vec![];
    // Blocks of the loops found so far. A header comes before the rest of
    // its loop, so one that is not in here yet starts an outermost loop.
    let mut in_loop = vec![];
    let mut work = vec![];
    for &h in &cfg.order {
        if in_loop.get(h as usize) == Some(&true) {
            continue;
        }
        work.extend(cfg.retreating_into(h));
        if work.is_empty() {
            continue;
        }
        headers.push(h);
        in_loop.resize(f.blocks.len(), false);
        in_loop[h as usize] = true;
        while let Some(b) = work.pop() {
            if cfg.is_reachable(b) && !std::mem::replace(&mut in_loop[b as usize], true) {
                work.extend(cfg.predecessors(b));
            }
        }
    }
    headers.retain(|&h| h != 0);
    if headers.is_empty() || only_state_live(f, cfg, &headers) {
        return (headers, None);
    }
    let a = opt::analyze(f);
    headers.retain(|&h| {
        a.global
            .iter()
            .enumerate()
            .all(|(d, &v)| v < NUM_STATE || !a.live_in[h as usize].contains(d))
    });
    (headers, Some(a))
}

/// Whether it is certain that no temporary is live at `headers`. It counts
/// every use, also by code whose own result is dead, so `opt::analyze` may
/// find fewer live temporaries, but never more.
fn only_state_live(f: &Function, cfg: &Cfg, headers: &[BlockId]) -> bool {
    const NOT_DEFINED: BlockId = BlockId::MAX;
    const MANY: BlockId = BlockId::MAX - 1;
    let mut def = vec![NOT_DEFINED; f.vtypes.len()];
    // Uses with no definition before them in their block.
    let mut exposed: Vec<(V, BlockId)> = vec![];
    for &b in &cfg.order {
        let block = &f.blocks[b as usize];
        let mut used = |v: V, def: &[BlockId]| {
            if v >= NUM_STATE && def[v as usize] != b && exposed.last() != Some(&(v, b)) {
                exposed.push((v, b));
            }
        };
        for inst in &block.insts {
            for v in inst.op.uses() {
                used(v, &def);
            }
            if let Some(d) = inst.dst {
                let def = &mut def[d as usize];
                *def = if *def == NOT_DEFINED || *def == b {
                    b
                } else {
                    MANY
                };
            }
        }
        for v in block.term.uses() {
            used(v, &def);
        }
    }
    // Follow each use back to the definition. Long live ranges are left to
    // the analysis.
    let mut steps = 16 * f.blocks.len();
    let mut live_at = vec![CPU; f.blocks.len()];
    let mut work = vec![];
    for (v, b) in exposed {
        let from = def[v as usize];
        if from == MANY {
            return false;
        }
        work.push(b);
        while let Some(b) = work.pop() {
            if std::mem::replace(&mut live_at[b as usize], v) == v {
                continue;
            }
            if steps == 0 || headers.contains(&b) {
                return false;
            }
            steps -= 1;
            work.extend(
                cfg.predecessors(b)
                    .iter()
                    .filter(|&&p| p != from && cfg.is_reachable(p)),
            );
        }
    }
    true
}

/// Adds re-entry points at `headers`, as [`headers`] returns them for `f`,
/// which `cfg` describes. The result is reducible: an edge from the entry to
/// an outermost loop's header enters no loop but at its header.
pub fn add_reentry(f: &mut Function, cfg: &Cfg, headers: &[BlockId]) -> Reentry {
    // Block 0 must stay the entry: move its code to a new block.
    let old_entry = f.blocks.len() as BlockId;
    let b0 = f.blocks[0].clone();
    let entry_addr = b0.addr;
    f.blocks.push(b0);
    for b in f.blocks.iter_mut() {
        for s in b.term.successors_mut() {
            if *s == 0 {
                *s = old_entry;
            }
        }
    }
    let counter = f.new_vreg(Ty::I32);
    let resume = f.new_vreg(Ty::I32);
    let period = f.new_vreg(Ty::I32);
    f.blocks[0] = Block {
        addr: entry_addr,
        insts: vec![
            Inst {
                dst: Some(period),
                op: Op::Const(PERIOD as u64),
                eip: entry_addr,
            },
            Inst {
                dst: Some(counter),
                op: Op::Copy(period),
                eip: entry_addr,
            },
            Inst {
                dst: Some(resume),
                op: Op::Load {
                    addr: CPU,
                    mem: native(cpu::RESUME),
                },
                eip: entry_addr,
            },
        ],
        term: Term::None,
    };
    // Entry: one test of cpu.RESUME on every call; when it is set (k + 1),
    // clear it and go to header k.
    let chain = f.new_block(entry_addr);
    f.blocks[0].term = Term::Branch {
        cond: resume,
        t: chain,
        f: old_entry,
    };
    let mut cur = chain;
    for (k, &h) in headers.iter().enumerate() {
        let addr = f.blocks[h as usize].addr;
        let go = f.new_block(addr);
        let zero = f.new_vreg(Ty::I32);
        f.blocks[go as usize].insts = vec![
            Inst {
                dst: Some(zero),
                op: Op::Const(0),
                eip: addr,
            },
            Inst {
                dst: None,
                op: Op::Store {
                    addr: CPU,
                    val: zero,
                    mem: native(cpu::RESUME),
                },
                eip: addr,
            },
        ];
        f.blocks[go as usize].term = Term::Jump(h);
        let next = f.new_block(entry_addr);
        let kc = f.new_vreg(Ty::I32);
        let c = f.new_vreg(Ty::I32);
        let blk = &mut f.blocks[cur as usize];
        blk.insts.push(Inst {
            dst: Some(kc),
            op: Op::Const(k as u64 + 1),
            eip: entry_addr,
        });
        blk.insts.push(Inst {
            dst: Some(c),
            op: Op::Bin(BinOp::I32Eq, resume, kc),
            eip: entry_addr,
        });
        blk.term = Term::Branch {
            cond: c,
            t: go,
            f: next,
        };
        cur = next;
    }
    f.blocks[cur as usize].term = Term::Jump(old_entry);
    // Back edges: count, and re-enter when the count runs out.
    let mut latches = Vec::with_capacity(headers.len());
    for (k, &h) in headers.iter().enumerate() {
        let addr = f.blocks[h as usize].addr;
        let latch = f.new_block(addr);
        latches.push(latch);
        let exit = f.new_block(addr);
        let (one, dec, z, kc) = (
            f.new_vreg(Ty::I32),
            f.new_vreg(Ty::I32),
            f.new_vreg(Ty::I32),
            f.new_vreg(Ty::I32),
        );
        f.blocks[latch as usize].insts = vec![
            Inst {
                dst: Some(one),
                op: Op::Const(1),
                eip: addr,
            },
            Inst {
                dst: Some(dec),
                op: Op::Bin(BinOp::I32Sub, counter, one),
                eip: addr,
            },
            Inst {
                dst: Some(counter),
                op: Op::Copy(dec),
                eip: addr,
            },
            Inst {
                dst: Some(z),
                op: Op::Un(UnOp::I32Eqz, dec),
                eip: addr,
            },
        ];
        f.blocks[latch as usize].term = Term::Branch {
            cond: z,
            t: exit,
            f: h,
        };
        f.blocks[exit as usize].insts = vec![
            Inst {
                dst: Some(kc),
                op: Op::Const(k as u64 + 1),
                eip: addr,
            },
            Inst {
                dst: None,
                op: Op::Store {
                    addr: CPU,
                    val: kc,
                    mem: native(cpu::RESUME),
                },
                eip: addr,
            },
        ];
        f.blocks[exit as usize].term = Term::Exit(f.entry);
        for p in cfg.retreating_into(h) {
            for s in f.blocks[p as usize].term.successors_mut() {
                if *s == h {
                    *s = latch;
                }
            }
        }
    }
    Reentry {
        moved_entry: old_entry,
        latches,
    }
}
