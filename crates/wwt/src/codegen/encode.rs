//! Writes instructions straight into a byte buffer.
//!
//! `wasm_encoder::Instruction::encode` is one large switch in another crate.
//! [`put`] is always inlined, so a call with a known instruction, as almost
//! all of them are, leaves only the bytes to append.

use wasm_encoder::{BlockType, Encode, Instruction as W, MemArg};

/// As long as a `local.set` of the same local.
pub const LOCAL_TEE: u8 = 0x22;

/// Appends `i` as `Instruction::encode` does.
#[inline(always)]
pub fn put(out: &mut Vec<u8>, i: &W) {
    match i {
        W::LocalGet(n) => op_index(out, 0x20, *n),
        W::LocalSet(n) => op_index(out, 0x21, *n),
        W::LocalTee(n) => op_index(out, LOCAL_TEE, *n),
        W::GlobalGet(n) => op_index(out, 0x23, *n),
        W::I32Const(n) => op_signed(out, 0x41, *n as i64),
        W::I64Const(n) => op_signed(out, 0x42, *n),
        W::Block(BlockType::Empty) => out.extend_from_slice(&[0x02, 0x40]),
        W::Loop(BlockType::Empty) => out.extend_from_slice(&[0x03, 0x40]),
        W::If(BlockType::Empty) => out.extend_from_slice(&[0x04, 0x40]),
        W::Br(n) => op_index(out, 0x0c, *n),
        W::BrIf(n) => op_index(out, 0x0d, *n),
        W::Call(n) => op_index(out, 0x10, *n),
        _ => match plain(i) {
            0 => match access(i) {
                Some((op, m)) if m.memory_index == 0 && m.offset <= u32::MAX as u64 => {
                    out.extend_from_slice(&[op, m.align as u8]);
                    index(out, m.offset as u32);
                }
                _ => i.encode(out),
            },
            op => out.push(op),
        },
    }
}

/// Appends a call or tail call up to the number of the function it calls.
pub fn unnumbered_call(out: &mut Vec<u8>, tail: bool) {
    out.push(if tail { 0x12 } else { 0x10 });
}

/// Appends an unsigned LEB128.
#[inline(always)]
pub fn index(out: &mut Vec<u8>, n: u32) {
    if n < 0x80 {
        out.push(n as u8);
    } else {
        long_index(out, n);
    }
}

#[inline(always)]
fn op_index(out: &mut Vec<u8>, op: u8, n: u32) {
    if n < 0x80 {
        out.extend_from_slice(&[op, n as u8]);
    } else {
        out.push(op);
        long_index(out, n);
    }
}

fn long_index(out: &mut Vec<u8>, mut n: u32) {
    let mut bytes = [0; 5];
    let mut len = 0;
    while n >= 0x80 {
        bytes[len] = n as u8 | 0x80;
        n >>= 7;
        len += 1;
    }
    bytes[len] = n as u8;
    out.extend_from_slice(&bytes[..=len]);
}

#[inline(always)]
fn op_signed(out: &mut Vec<u8>, op: u8, n: i64) {
    if (-0x40..0x40).contains(&n) {
        out.extend_from_slice(&[op, n as u8 & 0x7f]);
    } else {
        long_signed(out, op, n);
    }
}

fn long_signed(out: &mut Vec<u8>, op: u8, mut n: i64) {
    let mut bytes = [op; 11];
    let mut len = 1;
    while !(-0x40..0x40).contains(&n) {
        bytes[len] = n as u8 | 0x80;
        n >>= 7;
        len += 1;
    }
    bytes[len] = n as u8 & 0x7f;
    out.extend_from_slice(&bytes[..=len]);
}

/// The opcode of a load or store with a one-byte opcode.
#[inline(always)]
fn access(i: &W) -> Option<(u8, MemArg)> {
    Some(match i {
        W::I32Load(m) => (0x28, *m),
        W::I64Load(m) => (0x29, *m),
        W::F32Load(m) => (0x2a, *m),
        W::F64Load(m) => (0x2b, *m),
        W::I32Load8S(m) => (0x2c, *m),
        W::I32Load8U(m) => (0x2d, *m),
        W::I32Load16S(m) => (0x2e, *m),
        W::I32Load16U(m) => (0x2f, *m),
        W::I64Load8S(m) => (0x30, *m),
        W::I64Load8U(m) => (0x31, *m),
        W::I64Load16S(m) => (0x32, *m),
        W::I64Load16U(m) => (0x33, *m),
        W::I64Load32S(m) => (0x34, *m),
        W::I64Load32U(m) => (0x35, *m),
        W::I32Store(m) => (0x36, *m),
        W::I64Store(m) => (0x37, *m),
        W::F32Store(m) => (0x38, *m),
        W::F64Store(m) => (0x39, *m),
        W::I32Store8(m) => (0x3a, *m),
        W::I32Store16(m) => (0x3b, *m),
        W::I64Store8(m) => (0x3c, *m),
        W::I64Store16(m) => (0x3d, *m),
        W::I64Store32(m) => (0x3e, *m),
        _ => return None,
    })
}

/// The opcode of an instruction that is just that byte, 0 for any other.
#[inline(always)]
fn plain(i: &W) -> u8 {
    match i {
        W::Else => 0x05,
        W::End => 0x0b,
        W::Return => 0x0f,
        W::Drop => 0x1a,
        W::Select => 0x1b,
        W::I32Eqz => 0x45,
        W::I32Eq => 0x46,
        W::I32Ne => 0x47,
        W::I32LtS => 0x48,
        W::I32LtU => 0x49,
        W::I32GtS => 0x4a,
        W::I32GtU => 0x4b,
        W::I32LeS => 0x4c,
        W::I32LeU => 0x4d,
        W::I32GeS => 0x4e,
        W::I32GeU => 0x4f,
        W::I64Eqz => 0x50,
        W::I64Eq => 0x51,
        W::I64Ne => 0x52,
        W::I64LtS => 0x53,
        W::I64LtU => 0x54,
        W::I64GtS => 0x55,
        W::I64GtU => 0x56,
        W::I64LeS => 0x57,
        W::I64LeU => 0x58,
        W::I64GeS => 0x59,
        W::I64GeU => 0x5a,
        W::F32Eq => 0x5b,
        W::F32Lt => 0x5d,
        W::F32Le => 0x5f,
        W::F64Eq => 0x61,
        W::F64Ne => 0x62,
        W::F64Lt => 0x63,
        W::F64Gt => 0x64,
        W::F64Le => 0x65,
        W::F64Ge => 0x66,
        W::I32Clz => 0x67,
        W::I32Ctz => 0x68,
        W::I32Popcnt => 0x69,
        W::I32Add => 0x6a,
        W::I32Sub => 0x6b,
        W::I32Mul => 0x6c,
        W::I32DivS => 0x6d,
        W::I32DivU => 0x6e,
        W::I32RemS => 0x6f,
        W::I32RemU => 0x70,
        W::I32And => 0x71,
        W::I32Or => 0x72,
        W::I32Xor => 0x73,
        W::I32Shl => 0x74,
        W::I32ShrS => 0x75,
        W::I32ShrU => 0x76,
        W::I32Rotl => 0x77,
        W::I32Rotr => 0x78,
        W::I64Clz => 0x79,
        W::I64Ctz => 0x7a,
        W::I64Popcnt => 0x7b,
        W::I64Add => 0x7c,
        W::I64Sub => 0x7d,
        W::I64Mul => 0x7e,
        W::I64DivS => 0x7f,
        W::I64DivU => 0x80,
        W::I64RemS => 0x81,
        W::I64RemU => 0x82,
        W::I64And => 0x83,
        W::I64Or => 0x84,
        W::I64Xor => 0x85,
        W::I64Shl => 0x86,
        W::I64ShrS => 0x87,
        W::I64ShrU => 0x88,
        W::I64Rotl => 0x89,
        W::I64Rotr => 0x8a,
        W::F32Add => 0x92,
        W::F32Sub => 0x93,
        W::F32Mul => 0x94,
        W::F32Div => 0x95,
        W::F32Min => 0x96,
        W::F32Max => 0x97,
        W::F64Abs => 0x99,
        W::F64Neg => 0x9a,
        W::F64Ceil => 0x9b,
        W::F64Floor => 0x9c,
        W::F64Trunc => 0x9d,
        W::F64Nearest => 0x9e,
        W::F64Sqrt => 0x9f,
        W::F64Add => 0xa0,
        W::F64Sub => 0xa1,
        W::F64Mul => 0xa2,
        W::F64Div => 0xa3,
        W::F64Min => 0xa4,
        W::F64Max => 0xa5,
        W::F64Copysign => 0xa6,
        W::I32WrapI64 => 0xa7,
        W::I64ExtendI32S => 0xac,
        W::I64ExtendI32U => 0xad,
        W::F32ConvertI32S => 0xb2,
        W::F32ConvertI64S => 0xb4,
        W::F32DemoteF64 => 0xb6,
        W::F64ConvertI32S => 0xb7,
        W::F64ConvertI64S => 0xb9,
        W::F64ConvertI64U => 0xba,
        W::F64PromoteF32 => 0xbb,
        W::I32ReinterpretF32 => 0xbc,
        W::I64ReinterpretF64 => 0xbd,
        W::F32ReinterpretI32 => 0xbe,
        W::F64ReinterpretI64 => 0xbf,
        W::I32Extend8S => 0xc0,
        W::I32Extend16S => 0xc1,
        W::I64Extend8S => 0xc2,
        W::I64Extend16S => 0xc3,
        W::I64Extend32S => 0xc4,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_encoder::ValType;

    fn check(i: W) {
        let (mut ours, mut theirs) = (vec![], vec![]);
        put(&mut ours, &i);
        i.encode(&mut theirs);
        assert_eq!(ours, theirs, "{i:?}");
    }

    #[test]
    fn immediates_match_wasm_encoder() {
        let edges = (0..32).flat_map(|s| [(1u32 << s) - 1, 1 << s, u32::MAX >> s]);
        for n in edges {
            for i in [
                W::LocalGet(n),
                W::LocalSet(n),
                W::LocalTee(n),
                W::GlobalGet(n),
                W::Br(n),
                W::BrIf(n),
                W::Call(n),
                W::ReturnCall(n),
            ] {
                check(i);
            }
            check(W::I32Const(n as i32));
            check(W::I32Const((n as i32).wrapping_neg()));
            for shift in [0, 13, 32] {
                let wide = (n as i64) << shift;
                check(W::I64Const(wide));
                check(W::I64Const(wide.wrapping_neg()));
            }
            for memory_index in [0, 1] {
                let m = MemArg {
                    offset: n as u64,
                    align: n % 5,
                    memory_index,
                };
                for i in [
                    W::I32Load(m),
                    W::I64Load(m),
                    W::F32Load(m),
                    W::F64Load(m),
                    W::I32Load8S(m),
                    W::I32Load8U(m),
                    W::I32Load16S(m),
                    W::I32Load16U(m),
                    W::I64Load8S(m),
                    W::I64Load8U(m),
                    W::I64Load16S(m),
                    W::I64Load16U(m),
                    W::I64Load32S(m),
                    W::I64Load32U(m),
                    W::I32Store(m),
                    W::I64Store(m),
                    W::F32Store(m),
                    W::F64Store(m),
                    W::I32Store8(m),
                    W::I32Store16(m),
                    W::I64Store8(m),
                    W::I64Store16(m),
                    W::I64Store32(m),
                    W::V128Load(m),
                ] {
                    check(i);
                }
            }
        }
        check(W::I64Const(i64::MIN));
        check(W::I64Const(i64::MAX));
    }

    #[test]
    fn opcodes_match_wasm_encoder() {
        for block in [
            BlockType::Empty,
            BlockType::Result(ValType::F64),
            BlockType::FunctionType(3),
        ] {
            check(W::Block(block));
            check(W::Loop(block));
            check(W::If(block));
        }
        check(W::BrTable(vec![0, 200, 1].into(), 2));
        check(W::I32TruncSatF64S);
        check(W::I32x4Add);
        for i in [
            W::Else,
            W::End,
            W::Return,
            W::Drop,
            W::Select,
            W::Unreachable,
            W::F32Eq,
            W::F32Lt,
            W::F32Le,
            W::I32Eqz,
            W::I64Eqz,
        ] {
            check(i);
        }
        use crate::ir::{BinOp::*, UnOp::*};
        for op in [
            I32Add,
            I32Sub,
            I32Mul,
            I32DivS,
            I32DivU,
            I32RemS,
            I32RemU,
            I32And,
            I32Or,
            I32Xor,
            I32Shl,
            I32ShrS,
            I32ShrU,
            I32Rotl,
            I32Rotr,
            I32Eq,
            I32Ne,
            I32LtS,
            I32LtU,
            I32GtS,
            I32GtU,
            I32LeS,
            I32LeU,
            I32GeS,
            I32GeU,
            I64Add,
            I64Sub,
            I64Mul,
            I64DivS,
            I64DivU,
            I64RemS,
            I64RemU,
            I64And,
            I64Or,
            I64Xor,
            I64Shl,
            I64ShrS,
            I64ShrU,
            I64Eq,
            I64Ne,
            I64LtS,
            I64LtU,
            I64GtS,
            I64GtU,
            I64LeS,
            I64LeU,
            I64GeS,
            I64GeU,
            I64Rotl,
            I64Rotr,
            F64Add,
            F64Sub,
            F64Mul,
            F64Div,
            F64Min,
            F64Max,
            F64Copysign,
            F64Eq,
            F64Ne,
            F64Lt,
            F64Gt,
            F64Le,
            F64Ge,
            F32Add,
            F32Sub,
            F32Mul,
            F32Div,
            F32Min,
            F32Max,
            F32Eq,
            F32Lt,
            F32Le,
        ] {
            check(crate::codegen::bin_instr(op));
        }
        for op in [
            I32Eqz,
            I32Clz,
            I32Ctz,
            I32Popcnt,
            I32Extend8S,
            I32Extend16S,
            I64Eqz,
            I64ExtendI32S,
            I64ExtendI32U,
            I32WrapI64,
            I64Clz,
            I64Ctz,
            I64Popcnt,
            I64Extend8S,
            I64Extend16S,
            I64Extend32S,
            F64ConvertI64U,
            F32ConvertI64S,
            I64TruncSatF32S,
            F64Neg,
            F64Abs,
            F64Sqrt,
            F64Ceil,
            F64Floor,
            F64Trunc,
            F64Nearest,
            F64ConvertI32S,
            F64ConvertI64S,
            F64PromoteF32,
            F32DemoteF64,
            F32ConvertI32S,
            I32TruncSatF64S,
            I64TruncSatF64S,
            I32TruncSatF32S,
            F64ReinterpretI64,
            I64ReinterpretF64,
            F32ReinterpretI32,
            I32ReinterpretF32,
        ] {
            check(crate::codegen::un_instr(op));
        }
    }
}
