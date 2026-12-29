//! The time stamp counter (`Helper::Tsc`).
//!
//! It follows the host's `tick` word, which moves every few milliseconds, and
//! counts on from its last value in between. All processors share that value:
//! a thread may go on elsewhere, and threads compare what they read.

use wasm_encoder::{BlockType, Instruction as W, ValType};

use super::{memarg, HelperMemory, G_TICK};

/// The nominal 3 GHz.
const PER_TICK: i64 = 3_000_000;
/// What a read adds between two ticks. A loop of nothing but reads takes about
/// 5 ns for each, 15 cycles: with a larger step the counter would run ahead of
/// the clock there, and stand still afterwards until the clock has caught up.
const STEP: i64 = 8;

const LAST_AT: u32 = 0;
const CLOCK: u32 = 1;
const LAST: u32 = 2;
const NEXT: u32 = 3;
const SEEN: u32 = 4;

pub fn generate(out: &mut Vec<W<'static>>, locals: &mut Vec<ValType>, memory: HelperMemory) {
    use W::*;
    locals.extend([ValType::I64; 4]);
    let last_at = |out: &mut Vec<W<'static>>| {
        out.push(LocalGet(LAST_AT));
        if !memory.wide {
            out.push(I32WrapI64);
        }
    };
    out.extend([
        GlobalGet(G_TICK),
        I32Load(memarg(0, 2)),
        I64ExtendI32U,
        I64Const(PER_TICK),
        I64Mul,
        LocalSet(CLOCK),
        LocalGet(LAST_AT),
        I64Eqz,
        If(BlockType::Empty),
        LocalGet(CLOCK),
        Return,
        End,
    ]);
    last_at(out);
    out.extend([
        if memory.parallel {
            I64AtomicLoad(memarg(0, 3))
        } else {
            I64Load(memarg(0, 3))
        },
        LocalSet(LAST),
        Loop(BlockType::Empty),
        // next = max(last + STEP, clock)
        LocalGet(LAST),
        I64Const(STEP),
        I64Add,
        LocalTee(NEXT),
        LocalGet(CLOCK),
        LocalGet(NEXT),
        LocalGet(CLOCK),
        I64GtU,
        Select,
        LocalSet(NEXT),
    ]);
    last_at(out);
    if memory.parallel {
        out.extend([
            LocalGet(LAST),
            LocalGet(NEXT),
            I64AtomicRmwCmpxchg(memarg(0, 3)),
            LocalTee(SEEN),
            LocalGet(LAST),
            LocalGet(SEEN),
            LocalSet(LAST),
            I64Ne,
            BrIf(0),
        ]);
    } else {
        out.extend([LocalGet(NEXT), I64Store(memarg(0, 3))]);
    }
    out.extend([End, LocalGet(NEXT)]);
}
