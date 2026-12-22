//! Cheaper forms of single operations, found through the definitions of
//! their operands. Relies on temporaries having a single definition, like
//! `simplify`.

use super::operands::reads;
use super::reset;
use super::simplify::Values;
use crate::ir::*;

const NONE: u32 = u32::MAX;

#[derive(Default)]
pub(super) struct Defs {
    /// The temporaries defined as another one plus a small constant.
    offset: Vec<(V, u32)>,
    /// The block and index of each temporary's definition.
    at: Vec<(BlockId, u32)>,
    /// How often each vreg is read, up to 2.
    uses: Vec<u8>,
    /// Extensions and truncations of temporaries.
    casts: Vec<(BlockId, u32)>,
}

impl Defs {
    /// `values`: to find the offsets with; none are wanted without it.
    fn collect(&mut self, f: &Function, values: Option<&Values>) {
        reset(&mut self.offset, f.vtypes.len(), (NONE, 0));
        reset(&mut self.at, f.vtypes.len(), (NONE, 0));
        for (b, blk) in f.blocks.iter().enumerate() {
            for (k, inst) in blk.insts.iter().enumerate() {
                let Some(d) = inst.dst.filter(|&d| d >= NUM_STATE) else {
                    continue;
                };
                self.at[d as usize] = (b as BlockId, k as u32);
                let Op::Bin(op @ (BinOp::I32Add | BinOp::I64Add), x, y) = inst.op else {
                    continue;
                };
                if x < NUM_STATE {
                    continue;
                }
                if let Some(c) = values.and_then(|k| k.constant(y)) {
                    let small = match op {
                        BinOp::I32Add => (c as u32) < 0x1000,
                        _ => c < 0x1000,
                    };
                    if small {
                        self.offset[d as usize] = (x, c as u32);
                    }
                }
            }
        }
    }

    /// Temporary `v`'s definition.
    fn op<'f>(&self, f: &'f Function, v: V) -> Option<&'f Op> {
        match self.at[v as usize] {
            (NONE, _) => None,
            (b, k) => Some(&f.blocks[b as usize].insts[k as usize].op),
        }
    }
}

/// `opt::narrow`, given `d` as `fold_address_offsets` left it.
pub(super) fn narrow(f: &mut Function, d: &mut Defs) {
    let casts = std::mem::take(&mut d.casts);
    let mut signed_loads = vec![];
    for &(b, k) in &casts {
        let new = match f.blocks[b as usize].insts[k as usize].op {
            Op::Un(ext @ (UnOp::I32Extend8S | UnOp::I32Extend16S), t)
                if d.uses[t as usize] == 1 && f.vtypes[t as usize] == Ty::I32 =>
            {
                let size = if ext == UnOp::I32Extend8S { 1 } else { 2 };
                match d.op(f, t) {
                    Some(Op::Load { mem, .. })
                        if mem.size == size && !mem.signed && !mem.atomic =>
                    {
                        signed_loads.push(d.at[t as usize]);
                        Some(Op::Copy(t))
                    }
                    _ => None,
                }
            }
            Op::Un(UnOp::I32WrapI64, x) => match d.op(f, x) {
                Some(Op::Bin(BinOp::I64Mul, a, b)) => {
                    let ext = |v: V| match d.op(f, v) {
                        Some(Op::Un(UnOp::I64ExtendI32S | UnOp::I64ExtendI32U, s)) => Some(*s),
                        _ => None,
                    };
                    match (ext(*a), ext(*b)) {
                        (Some(a), Some(b)) => Some(Op::Bin(BinOp::I32Mul, a, b)),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(op) = new {
            f.blocks[b as usize].insts[k as usize].op = op;
        }
    }
    for (b, k) in signed_loads {
        if let Op::Load { mem, .. } = &mut f.blocks[b as usize].insts[k as usize].op {
            mem.signed = true;
        }
    }
    d.casts = casts;
}

/// `opt::fold_address_offsets` when `values` are given, and all of `d`.
pub(super) fn fold_address_offsets(f: &mut Function, values: Option<&Values>, d: &mut Defs) {
    d.collect(f, values);
    reset(&mut d.uses, f.vtypes.len(), 0);
    d.casts.clear();
    let mut count = |u: V| {
        let n = &mut d.uses[u as usize];
        *n = (*n + 1).min(2);
    };
    for (b, blk) in f.blocks.iter_mut().enumerate() {
        for (k, inst) in blk.insts.iter_mut().enumerate() {
            match &mut inst.op {
                Op::Load { addr, mem } | Op::Store { addr, mem, .. }
                    if !mem.atomic && mem.space != Space::Native =>
                {
                    let (base, off) = d.offset[*addr as usize];
                    if base != NONE {
                        *addr = base;
                        mem.offset = mem.offset.wrapping_add(off);
                    }
                }
                Op::Un(UnOp::I32Extend8S | UnOp::I32Extend16S | UnOp::I32WrapI64, x)
                    if *x >= NUM_STATE =>
                {
                    d.casts.push((b as BlockId, k as u32));
                }
                _ => {}
            }
            let mut buf = [0; 3];
            reads(&inst.op, &mut buf)
                .iter()
                .copied()
                .for_each(&mut count);
        }
        blk.term.uses().into_iter().for_each(&mut count);
    }
}
