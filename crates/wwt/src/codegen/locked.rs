//! The helper for a change of memory in one step that WebAssembly has no
//! instruction for (`Helper::Locked`): at an address that is not a multiple
//! of the size, where its atomics trap, and `lock neg` anywhere.
//!
//! Within eight aligned bytes the change is a compare-exchange of all eight.
//! Across their border no instruction covers it, so processors take turns
//! with [`store_map::SPLIT_LOCK`]: every `lock`ed access of such a variable
//! crosses the border. A plain store by another processor can still get lost
//! between the load and the store, so there is none when nothing changes:
//! who waits for a lock must not take the store that frees it back.

use wasm_encoder::{BlockType, Instruction as W, MemArg, ValType};

use super::{memarg, G_STORE_MAP};
use crate::abi::store_map::SPLIT_LOCK;
use crate::ir::RmwOp;

/// Compare-exchange, after the numbers of `RmwOp`.
pub const COMPARE_EXCHANGE: u32 = 7;

pub fn number(op: RmwOp) -> u32 {
    op as u32
}

const ADDRESS: u32 = 0;
const OPERATION: u32 = 1;
const VALUE: u32 = 2;
const EXPECTED: u32 = 3;
const WORD_ADDRESS: u32 = 4;
const SHIFT: u32 = 5;
const MASK: u32 = 6;
const WORD: u32 = 7;
const OLD: u32 = 8;
const NEW: u32 = 9;

fn at(align: u32) -> MemArg {
    memarg(0, align)
}

pub fn generate(out: &mut Vec<W<'static>>, locals: &mut Vec<ValType>) {
    use W::*;
    locals.extend([ValType::I32; 1]);
    locals.extend([ValType::I64; 5]);
    // mask = !0 >> (64 - 8 * size)
    out.extend([
        I64Const(-1),
        I32Const(64),
        LocalGet(OPERATION),
        I32Const(8),
        I32ShrU,
        I32Const(3),
        I32Shl,
        I32Sub,
        I64ExtendI32U,
        I64ShrU,
        LocalTee(MASK),
        LocalGet(EXPECTED),
        I64And,
        LocalSet(EXPECTED),
    ]);
    // Does it cross?
    out.extend([
        LocalGet(ADDRESS),
        I32Const(7),
        I32And,
        LocalGet(OPERATION),
        I32Const(8),
        I32ShrU,
        I32Add,
        I32Const(8),
        I32GtU,
        If(BlockType::Empty),
    ]);
    out.extend([
        Loop(BlockType::Empty),
        GlobalGet(G_STORE_MAP),
        I32Const(SPLIT_LOCK as i32),
        I32AtomicRmw8OrU(at(0)),
        I32Const(SPLIT_LOCK as i32),
        I32And,
        BrIf(0),
        End,
        LocalGet(ADDRESS),
        I64Load(at(0)),
        LocalGet(MASK),
        I64And,
        LocalSet(OLD),
    ]);
    change(out);
    // A size of one never gets here.
    for (size, store) in [
        (2, I64Store16(at(0))),
        (4, I64Store32(at(0))),
        (8, I64Store(at(0))),
    ] {
        out.extend([
            LocalGet(OPERATION),
            I32Const(8),
            I32ShrU,
            I32Const(size),
            I32Eq,
            LocalGet(NEW),
            LocalGet(OLD),
            I64Ne,
            I32And,
            If(BlockType::Empty),
            LocalGet(ADDRESS),
            LocalGet(NEW),
            store,
            End,
        ]);
    }
    out.extend([
        GlobalGet(G_STORE_MAP),
        I32Const(!(SPLIT_LOCK as i32) & 0xff),
        I32AtomicRmw8AndU(at(0)),
        Drop,
        LocalGet(OLD),
        Return,
        End,
    ]);
    out.extend([
        LocalGet(ADDRESS),
        I32Const(-8),
        I32And,
        LocalSet(WORD_ADDRESS),
        LocalGet(ADDRESS),
        I32Const(7),
        I32And,
        I32Const(3),
        I32Shl,
        I64ExtendI32U,
        LocalSet(SHIFT),
        Loop(BlockType::Empty),
        LocalGet(WORD_ADDRESS),
        I64AtomicLoad(at(3)),
        LocalTee(WORD),
        LocalGet(SHIFT),
        I64ShrU,
        LocalGet(MASK),
        I64And,
        LocalSet(OLD),
    ]);
    change(out);
    out.extend([
        LocalGet(WORD_ADDRESS),
        LocalGet(WORD),
        // word & !(mask << shift) | new << shift
        LocalGet(WORD),
        LocalGet(MASK),
        LocalGet(SHIFT),
        I64Shl,
        I64Const(-1),
        I64Xor,
        I64And,
        LocalGet(NEW),
        LocalGet(SHIFT),
        I64Shl,
        I64Or,
        I64AtomicRmwCmpxchg(at(3)),
        LocalGet(WORD),
        I64Ne,
        BrIf(0),
        End,
        LocalGet(OLD),
    ]);
}

/// new = old changed by the operation
fn change(out: &mut Vec<W<'static>>) {
    use W::*;
    let two = |op: W<'static>| vec![LocalGet(OLD), LocalGet(VALUE), op];
    let results = [
        (number(RmwOp::Add), two(I64Add)),
        (number(RmwOp::Sub), two(I64Sub)),
        (number(RmwOp::And), two(I64And)),
        (number(RmwOp::Or), two(I64Or)),
        (number(RmwOp::Xor), two(I64Xor)),
        (number(RmwOp::Xchg), vec![LocalGet(VALUE)]),
        (number(RmwOp::Neg), vec![I64Const(0), LocalGet(OLD), I64Sub]),
        (
            COMPARE_EXCHANGE,
            vec![
                LocalGet(VALUE),
                LocalGet(OLD),
                LocalGet(OLD),
                LocalGet(EXPECTED),
                I64Eq,
                Select,
            ],
        ),
    ];
    for (number, result) in results {
        out.extend([
            LocalGet(OPERATION),
            I32Const(0xff),
            I32And,
            I32Const(number as i32),
            I32Eq,
            If(BlockType::Empty),
        ]);
        out.extend(result);
        out.extend([LocalGet(MASK), I64And, LocalSet(NEW), End]);
    }
}
