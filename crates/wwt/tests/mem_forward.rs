//! A block reuses guest values it already loaded or stored
//! (`opt::forward_memory`) instead of reading memory again.

use wwt::ir::*;
use wwt::translate::translate_snippet;

fn guest_loads(code: &[u8]) -> usize {
    let cfg = wwt::Config::default();
    let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Load { mem, .. } if mem.space != Space::Native))
        .count()
}

#[test]
fn a_repeated_operand_is_loaded_once() {
    // fld dword [ecx]; fmul dword [ecx]; fstp dword [edx]; ret
    // ([ecx] once, and the return address)
    assert_eq!(guest_loads(&[0xd9, 0x01, 0xd8, 0x09, 0xd9, 0x1a, 0xc3]), 2);
}

#[test]
fn a_spill_is_not_read_back() {
    // mov [esp+4], eax; mov edx, [esp+4]; ret
    assert_eq!(guest_loads(&[0x89, 0x44, 0x24, 0x04, 0x8b, 0x54, 0x24, 0x04, 0xc3]), 1);
}

#[test]
fn a_store_through_another_register_forces_the_reload() {
    // mov eax, [ecx]; mov [esi], ebx; add eax, [ecx]; ret
    assert_eq!(guest_loads(&[0x8b, 0x01, 0x89, 0x1e, 0x03, 0x01, 0xc3]), 3);
}

#[test]
fn a_store_elsewhere_through_the_same_register_does_not() {
    // mov eax, [ecx]; mov [ecx+4], ebx; add eax, [ecx]; ret
    assert_eq!(guest_loads(&[0x8b, 0x01, 0x89, 0x59, 0x04, 0x03, 0x01, 0xc3]), 2);
}
