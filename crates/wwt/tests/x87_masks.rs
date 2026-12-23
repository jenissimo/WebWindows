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
}

#[test]
fn each_update_stays_when_the_accesses_between_them_can_fault() {
    let f = translate(THREE_IN_THREE_OUT, false);
    assert_eq!(rotates(&f), 3);
    assert_eq!(bits(&f), 3);
}
