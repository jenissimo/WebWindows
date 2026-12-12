//! With plain guest accesses faulting through the engine's bounds trap
//! (`CodegenConfig::mem_traps`), a fault leaves the registers as last written
//! back, so a value overwritten later is dead even across an access that can
//! fault. With checked accesses the fault writes back the current state and
//! keeps it alive.

use wwt::abi::cpu;
use wwt::ir::*;
use wwt::translate::translate_snippet;

fn translate(code: &[u8], traps: bool) -> Function {
    let mut cfg = wwt::Config::default();
    cfg.codegen.mem_traps = traps;
    let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    f
}

fn count(f: &Function, pred: impl Fn(&Function, &Inst) -> bool) -> usize {
    f.blocks.iter().flat_map(|b| &b.insts).filter(|i| pred(f, i)).count()
}

fn register_stores(f: &Function) -> usize {
    count(f, |_, i| {
        matches!(&i.op, Op::Store { mem, .. } if mem.space == Space::Native && mem.offset == cpu::FPU_ST)
    })
}

/// I32And with the constant `mask`.
fn ands_with(f: &Function, mask: u64) -> usize {
    let konst = |v: V| {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.dst == Some(v) && i.op == Op::Const(mask))
    };
    count(f, |_, i| matches!(i.op, Op::Bin(BinOp::I32And, a, b) if konst(a) || konst(b)))
}

/// fld dword [ecx]; fmul dword [edx]; fstp dword [eax]; ret
const FLD_FMUL_FSTP: &[u8] = &[0xd9, 0x01, 0xd8, 0x0a, 0xd9, 0x18, 0xc3];

/// mov al, [ecx]; mov ebx, [edx]; mov eax, ebx; ret
const BYTE_MERGE_THEN_OVERWRITE: &[u8] = &[0x8a, 0x01, 0x8b, 0x1a, 0x89, 0xd8, 0xc3];

#[test]
fn a_replaced_register_store_goes_when_the_load_between_traps() {
    assert_eq!(register_stores(&translate(FLD_FMUL_FSTP, true)), 1);
}

#[test]
fn a_replaced_register_store_stays_when_the_load_between_is_checked() {
    assert_eq!(register_stores(&translate(FLD_FMUL_FSTP, false)), 2);
}

#[test]
fn an_overwritten_byte_merge_goes_when_the_load_between_traps() {
    assert_eq!(ands_with(&translate(BYTE_MERGE_THEN_OVERWRITE, true), 0xffff_ff00), 0);
}

#[test]
fn an_overwritten_byte_merge_stays_when_the_load_between_is_checked() {
    assert_eq!(ands_with(&translate(BYTE_MERGE_THEN_OVERWRITE, false), 0xffff_ff00), 1);
}
