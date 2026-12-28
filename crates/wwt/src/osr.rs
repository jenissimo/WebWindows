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
//!
//! The host can take the CPU away at an entry too, before that block. Such a
//! thread goes on at the header like one that left there, and the word is
//! cleared for whatever runs next.

use crate::abi::cpu;
use crate::codegen::Registers;
use crate::ir::*;
use crate::opt::cfg::Cfg;
use crate::opt::Liveness;

/// Back edges between re-entries.
pub const PERIOD: u32 = 1 << 16;
/// Back edges between looks at the thread's slice deadline. A function's
/// first one looks too: code that keeps calling short loops must also yield.
const POLL: u32 = 1 << 8;

fn native(offset: u32) -> Mem {
    Mem::native(4, offset)
}

/// What `cpu.RESUME` holds for the header at `header`.
fn distance(entry: u64, header: u64) -> u64 {
    header.wrapping_sub(entry) as u32 as u64
}

pub struct Reentry {
    /// The lifted entry after block zero is replaced by the OSR dispatcher.
    pub moved_entry: BlockId,
    pub latches: Vec<BlockId>,
    /// Where the function enters itself again, right behind a latch.
    pub exits: Vec<BlockId>,
}

/// The headers of `f` that get a re-entry point, and whether it took an
/// analysis to tell, which is now in `live`. `cfg` and `regs` describe `f`,
/// which must be reducible.
pub fn headers(
    f: &Function,
    cfg: &Cfg,
    regs: &Registers,
    live: &mut Liveness,
) -> (Vec<BlockId>, bool) {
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
                work.extend(cfg.preds(b));
            }
        }
    }
    headers.retain(|&h| h != 0);
    if headers.is_empty() || only_state_live(cfg, regs, &headers) {
        return (headers, false);
    }
    live.analyze(f, cfg);
    headers.retain(|&h| live.only_state_live_in(h));
    (headers, true)
}

/// Whether it is certain that no temporary is live at `headers`. It counts
/// every use, also by code whose own result is dead, so [`Liveness`] may
/// find fewer live temporaries, but never more.
fn only_state_live(cfg: &Cfg, regs: &Registers, headers: &[BlockId]) -> bool {
    let blocks = cfg.pos.len();
    // Follow each use back to the definition. Long live ranges are left to
    // the analysis.
    let mut steps = 16 * blocks;
    let mut live_at = vec![CPU; blocks];
    let mut work = vec![];
    for &(v, b) in regs.exposed() {
        let Some(from) = regs.defined_in(v) else {
            return false;
        };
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
                cfg.preds(b)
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
    let entry_addr = f.blocks[0].addr;
    let old_entry = f.new_block(entry_addr);
    f.blocks.swap(0, old_entry as usize);
    for &p in cfg.preds(0) {
        let p = if p == 0 { old_entry } else { p };
        for s in f.blocks[p as usize].term.successors_mut() {
            if *s == 0 {
                *s = old_entry;
            }
        }
    }
    let counter = f.new_vreg(Ty::I32);
    let polls = f.new_vreg(Ty::I32);
    let polls_left = f.new_vreg(Ty::I32);
    let resume = f.new_vreg(Ty::I32);
    let first = f.new_vreg(Ty::I32);
    f.blocks[0] = Block {
        addr: entry_addr,
        insts: vec![
            Inst {
                dst: Some(first),
                op: Op::Const(1),
                eip: entry_addr,
            },
            Inst {
                dst: Some(counter),
                op: Op::Copy(first),
                eip: entry_addr,
            },
            Inst {
                dst: Some(polls),
                op: Op::Const((PERIOD / POLL) as u64 + 1),
                eip: entry_addr,
            },
            Inst {
                dst: Some(polls_left),
                op: Op::Copy(polls),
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
        flag_needs: FlagNeeds::PASS,
    };
    // Entry: one test of cpu.RESUME on every call; when it is set, clear it
    // and go to its header.
    let chain = f.new_block(entry_addr);
    f.blocks[0].term = Term::Branch {
        cond: resume,
        t: chain,
        f: old_entry,
    };
    let mut cur = chain;
    for &h in headers {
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
            op: Op::Const(distance(f.entry, addr)),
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
    let mut exits = Vec::with_capacity(headers.len());
    for &h in headers {
        let addr = f.blocks[h as usize].addr;
        let latch = f.new_block(addr);
        let exit = f.new_block(addr);
        exits.push(exit);
        // When the counter runs out: look at the deadline, and re-enter
        // every PERIOD back edges.
        let slow = f.new_block(addr);
        // Protected mode counts instructions, not time, and leaves the loop
        // at the first back edge past the deadline.
        latches.push(if f.protected { latch } else { slow });
        let v: Vec<V> = (0..4).map(|_| f.new_vreg(Ty::I32)).collect();
        let inst = |dst: V, op: Op| Inst {
            dst: Some(dst),
            op,
            eip: addr,
        };
        f.blocks[slow as usize].insts = vec![
            inst(v[0], Op::Const(1)),
            inst(v[1], Op::Bin(BinOp::I32Sub, polls_left, v[0])),
            inst(polls_left, Op::Copy(v[1])),
            inst(v[2], Op::Const(POLL as u64)),
            inst(counter, Op::Copy(v[2])),
            inst(v[3], Op::Un(UnOp::I32Eqz, v[1])),
        ];
        f.blocks[slow as usize].term = Term::Branch {
            cond: v[3],
            t: exit,
            f: h,
        };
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
            t: slow,
            f: h,
        };
        f.blocks[exit as usize].insts = vec![
            Inst {
                dst: Some(kc),
                op: Op::Const(distance(f.entry, addr)),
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
        exits,
    }
}
