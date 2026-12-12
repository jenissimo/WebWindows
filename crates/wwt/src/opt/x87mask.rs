//! The x87 tag word and exact-integer mask (`lift::fpu`) change one bit per
//! push, pop or register write: `m | 1 << p` and `m & rotl(!1, p)`, with `p`
//! the physical register. Within a block every `p` is the block's starting
//! stack top plus a known amount, so a run of such updates whose intermediate
//! values nothing else reads is one update of a known set of registers,
//! rotated by the stack top once.

use std::collections::HashMap;

use crate::ir::*;

use super::{i32_consts, TopRel, TopTrack};

/// `c` in every byte: rotating it by `p` (0..8) rotates each byte by `p`.
fn bytes(c: u8) -> u64 {
    c as u64 * 0x0101_0101
}

#[derive(Clone, Copy)]
enum BitOp {
    Set(i32),
    Clear(i32),
}

struct Run {
    base: V,
    /// The last update and its operand's register (`Top(k)` relative to the block).
    last: usize,
    last_p: V,
    last_k: i32,
    /// The last update of each register (k mod 8): set or cleared.
    net: [Option<bool>; 8],
    len: usize,
}

impl Run {
    /// `(set, clear)` relative to `last_k`: bit j is register `last_k + j`.
    fn masks(&self) -> (u8, u8) {
        let (mut set, mut clear) = (0u8, 0u8);
        for (s, n) in self.net.iter().enumerate() {
            let j = (s as i32 - self.last_k).rem_euclid(8);
            match n {
                Some(true) => set |= 1 << j,
                Some(false) => clear |= 1 << j,
                None => {}
            }
        }
        (set, clear)
    }

    /// Operations the update takes applied at once, against two per update as run.
    fn cost(&self) -> usize {
        let (set, clear) = self.masks();
        3 * (set != 0) as usize + 3 * (clear != 0) as usize
    }
}

pub fn coalesce_x87_masks(f: &mut Function) -> usize {
    let consts = i32_consts(f);
    let mut uses = vec![0u32; f.vtypes.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            for u in inst.op.uses() {
                uses[u as usize] += 1;
            }
        }
        for u in b.term.uses() {
            uses[u as usize] += 1;
        }
    }
    let mut n = 0;
    for b in 0..f.blocks.len() {
        n += coalesce_block(f, b, &consts, &uses);
    }
    n
}

fn coalesce_block(f: &mut Function, b: usize, consts: &[Option<i32>], uses: &[u32]) -> usize {
    let c = |v: V| consts.get(v as usize).copied().flatten();
    let mut track = TopTrack::new(consts);
    // Registers' bits: `1 << p` and `rotl(!1, p)` with p = Top(k).
    let mut bit_of: HashMap<V, BitOp> = HashMap::new();
    let mut runs: Vec<Run> = vec![];
    // The run a value ends, while that value is the run's last update.
    let mut open: HashMap<V, usize> = HashMap::new();
    let mut p_of: HashMap<V, V> = HashMap::new();
    for (i, inst) in f.blocks[b].insts.iter().enumerate() {
        if let (Some(d), Op::Bin(op, a, x)) = (inst.dst, &inst.op) {
            if d >= NUM_STATE && f.vtypes[d as usize] == Ty::I32 {
                let top_k = |v: V| match track.get(v) {
                    Some(TopRel::Top(k)) => Some(k),
                    _ => None,
                };
                match (op, c(*a), top_k(*x)) {
                    (BinOp::I32Shl, Some(1), Some(k)) => {
                        bit_of.insert(d, BitOp::Set(k));
                        p_of.insert(d, *x);
                    }
                    (BinOp::I32Rotl, Some(-2), Some(k)) => {
                        bit_of.insert(d, BitOp::Clear(k));
                        p_of.insert(d, *x);
                    }
                    _ => {}
                }
                let update = match op {
                    BinOp::I32Or | BinOp::I32And => [(*a, *x), (*x, *a)].into_iter().find_map(|(m, y)| {
                        match (op, bit_of.get(&y)) {
                            (BinOp::I32Or, Some(&BitOp::Set(k))) => Some((m, y, k, true)),
                            (BinOp::I32And, Some(&BitOp::Clear(k))) => Some((m, y, k, false)),
                            _ => None,
                        }
                    }),
                    _ => None,
                };
                if let Some((m, y, k, set)) = update {
                    let run = match open.remove(&m) {
                        Some(r) if uses[m as usize] == 1 => r,
                        _ => {
                            runs.push(Run {
                                base: m,
                                last: i,
                                last_p: 0,
                                last_k: 0,
                                net: [None; 8],
                                len: 0,
                            });
                            runs.len() - 1
                        }
                    };
                    let r = &mut runs[run];
                    r.net[k.rem_euclid(8) as usize] = Some(set);
                    r.last = i;
                    r.last_p = p_of[&y];
                    r.last_k = k;
                    r.len += 1;
                    open.insert(d, run);
                }
            }
        }
        track.step(inst);
    }
    // New instructions go before each run's last update, which becomes the result.
    let mut before: HashMap<usize, Vec<Inst>> = HashMap::new();
    let mut done = 0;
    for r in &runs {
        if r.len < 2 || r.cost() >= 2 * r.len {
            continue;
        }
        let (set, clear) = r.masks();
        let last = &f.blocks[b].insts[r.last];
        let (d, eip) = (last.dst.unwrap(), last.eip);
        let mut new = vec![];
        let mut emit = |f: &mut Function, op: Op| {
            let v = f.new_vreg(Ty::I32);
            new.push(Inst { dst: Some(v), op, eip });
            v
        };
        let mut m = r.base;
        let mut fin = None;
        if clear != 0 {
            let k = emit(f, Op::Const(bytes(!clear)));
            let rot = emit(f, Op::Bin(BinOp::I32Rotl, k, r.last_p));
            let high = emit(f, Op::Const(0xffff_ff00));
            let keep = emit(f, Op::Bin(BinOp::I32Or, rot, high));
            fin = Some(Op::Bin(BinOp::I32And, m, keep));
        }
        if set != 0 {
            if let Some(op) = fin.take() {
                m = emit(f, op);
            }
            let s = emit(f, Op::Const(bytes(set)));
            let rot = emit(f, Op::Bin(BinOp::I32Rotl, s, r.last_p));
            let low = emit(f, Op::Const(0xff));
            let bits = emit(f, Op::Bin(BinOp::I32And, rot, low));
            fin = Some(Op::Bin(BinOp::I32Or, m, bits));
        }
        f.blocks[b].insts[r.last] = Inst { dst: Some(d), op: fin.unwrap(), eip };
        before.insert(r.last, new);
        done += 1;
    }
    if done > 0 {
        let old = std::mem::take(&mut f.blocks[b].insts);
        for (i, inst) in old.into_iter().enumerate() {
            if let Some(new) = before.remove(&i) {
                f.blocks[b].insts.extend(new);
            }
            f.blocks[b].insts.push(inst);
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotl8(x: u8, p: u32) -> u8 {
        x.rotate_left(p)
    }

    /// The coalesced form equals the updates applied one at a time, whatever
    /// the stack top and the mask's other bits.
    #[test]
    fn one_rotation_applies_every_update() {
        let ops: [&[BitOp]; 5] = [
            &[BitOp::Set(-1), BitOp::Set(-2), BitOp::Clear(-2), BitOp::Clear(-1)],
            &[BitOp::Set(-1), BitOp::Set(-2), BitOp::Set(-3)],
            &[BitOp::Clear(0), BitOp::Clear(1), BitOp::Clear(5)],
            &[BitOp::Set(-1), BitOp::Clear(0), BitOp::Set(-2), BitOp::Clear(-1)],
            &[BitOp::Set(3), BitOp::Clear(-5), BitOp::Set(11)],
        ];
        for seq in ops {
            for top in 0..8i32 {
                for base in [0u32, 0xff, 0xa5, 0x5a, 0xffff_ff00, 0x1234_5678, u32::MAX] {
                    let mut want = base;
                    let mut r = Run { base: 0, last: 0, last_p: 0, last_k: 0, net: [None; 8], len: 0 };
                    for op in seq {
                        let (k, set) = match *op {
                            BitOp::Set(k) => (k, true),
                            BitOp::Clear(k) => (k, false),
                        };
                        let p = ((top + k) & 7) as u32;
                        want = if set { want | 1 << p } else { want & (!1u32).rotate_left(p) };
                        r.net[k.rem_euclid(8) as usize] = Some(set);
                        r.last_k = k;
                    }
                    let p = ((top + r.last_k) & 7) as u32;
                    let (set, clear) = r.masks();
                    let keep = (bytes(!clear) as u32).rotate_left(p) | 0xffff_ff00;
                    let bits = (bytes(set) as u32).rotate_left(p) & 0xff;
                    let got = (base & keep) | bits;
                    assert_eq!(got, want, "{seq:?} top {top} base {base:#x}");
                    assert_eq!(keep as u8, !rotl8(clear, p));
                }
            }
        }
    }

    impl std::fmt::Debug for BitOp {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            match self {
                BitOp::Set(k) => write!(f, "set {k}"),
                BitOp::Clear(k) => write!(f, "clear {k}"),
            }
        }
    }
}
