//! A block's pushes and pops update the x87 tag word and exact-integer mask
//! once (`opt::coalesce_x87_masks`) when nothing between them can fault.

use wwt::ir::*;
use wwt::translate::translate_snippet;

fn translate(code: &[u8], traps: bool) -> Function {
    let mut cfg = wwt::Config::default();
    cfg.codegen.mem_traps = traps;
    let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    f
}

fn rotates(f: &Function) -> usize {
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Bin(BinOp::I32Rotl, ..)))
        .count()
}

/// `1 << p`: one register's bit.
fn bits(f: &Function) -> usize {
    let one = |v: V| {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.dst == Some(v) && i.op == Op::Const(1))
    };
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Bin(BinOp::I32Shl, a, _) if one(a)))
        .count()
}

/// fld dword [ecx]; fld dword [ecx+4]; fld dword [ecx+8];
/// fstp dword [edx]; fstp dword [edx+4]; fstp dword [edx+8]; ret
const THREE_IN_THREE_OUT: &[u8] = &[
    0xd9, 0x01, 0xd9, 0x41, 0x04, 0xd9, 0x41, 0x08, //
    0xd9, 0x1a, 0xd9, 0x5a, 0x04, 0xd9, 0x5a, 0x08, 0xc3,
];

#[test]
fn a_blocks_pushes_and_pops_update_each_mask_once() {
    let f = translate(THREE_IN_THREE_OUT, true);
    // One rotation for the tag word, whose bits cancel between the pushes and
    // the pops. The exact-integer mask is not touched: an empty register's bit
    // is clear, and so are these values'.
    assert_eq!(rotates(&f), 1);
    assert_eq!(bits(&f), 0);
    // The masks have 8 bits, so the rotation has no others to spare.
    let mut insts = f.blocks.iter().flat_map(|b| &b.insts);
    assert!(!insts.any(|i| i.op == Op::Const(0xffff_ff00)));
}

#[test]
fn each_update_stays_when_the_accesses_between_them_can_fault() {
    let f = translate(THREE_IN_THREE_OUT, false);
    assert_eq!(rotates(&f), 3);
    assert_eq!(bits(&f), 3);
}

/// Instructions of the block that multiplies which write the exact-integer mask.
fn mask_writes_in_loop(first: [u8; 2]) -> usize {
    // xor eax, eax; `first`; again: fld qword [ecx+eax*8]; fmul st0, st0; faddp;
    // inc eax; cmp eax, 3; jne again; fstp qword [edx]; ret
    let mut code = vec![0x31, 0xc0];
    code.extend(first);
    code.extend([0xdd, 0x04, 0xc1, 0xd8, 0xc8, 0xde, 0xc1, 0x40]);
    code.extend([0x83, 0xf8, 0x03, 0x75, 0xf3, 0xdd, 0x1a, 0xc3]);
    let f = translate(&code, true);
    let multiplies = |b: &&Block| {
        b.insts
            .iter()
            .any(|i| matches!(i.op, Op::Bin(BinOp::F64Mul, ..)))
    };
    let body = f.blocks.iter().find(multiplies).expect("the loop");
    body.insts
        .iter()
        .filter(|i| i.dst == Some(FPU_I64_VALID))
        .count()
}

#[test]
fn a_loop_leaves_the_mask_alone_when_its_sum_never_is_an_exact_integer() {
    // fldz
    assert_eq!(mask_writes_in_loop([0xd9, 0xee]), 0);
}

#[test]
fn a_loop_clears_the_bit_its_sum_comes_with() {
    // fild qword [ecx]
    assert_eq!(mask_writes_in_loop([0xdf, 0x29]), 1);
    // nop; nop: the caller's st0
    assert_eq!(mask_writes_in_loop([0x90, 0x90]), 1);
}
