//! Guest stores test `cpu.CODE_WRITABLE` from a local that the function
//! re-reads only where host code may have run. In code that only records its
//! code writes (`CodegenConfig::smc_record`) one store-map lookup serves a
//! block's stores at constant distances from each other.

use wasmparser::{Operator, Parser, Payload};
use wwt::abi::cpu::{CODE_WRITABLE, SMC_WRITTEN};
use wwt::translate::{build_module, translate_snippet};

/// How many times the translated code reads `cpu.CODE_WRITABLE`.
fn code_writable_reads(code: &[u8]) -> usize {
    let cfg = wwt::Config::default();
    count(code, &cfg, |op| reads(op, CODE_WRITABLE))
}

fn reads(op: &Operator, field: u32) -> bool {
    matches!(op, Operator::I32Load { memarg } if memarg.offset == field as u64)
}

/// How many of the translated code's instructions match.
fn count(code: &[u8], cfg: &wwt::Config, matches: impl Fn(&Operator) -> bool) -> usize {
    let (f, unsupported) = translate_snippet(code, 0x401000, cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    let wasm = build_module(&[f], cfg);
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .expect("valid module");
    let mut n = 0;
    for payload in Parser::new(0).parse_all(&wasm) {
        if let Payload::CodeSectionEntry(body) = payload.unwrap() {
            let mut ops = body.get_operators_reader().unwrap();
            while !ops.eof() {
                n += matches(&ops.read().unwrap()) as usize;
            }
        }
    }
    n
}

#[test]
fn a_blocks_stores_share_one_read() {
    // mov [ecx], eax; mov [ecx+4], ebx; mov [edx], esi; ret
    assert_eq!(
        code_writable_reads(&[0x89, 0x01, 0x89, 0x59, 0x04, 0x89, 0x32, 0xc3]),
        1
    );
}

#[test]
fn a_call_reads_it_again() {
    // mov [ecx], eax; call $+0x105; mov [ecx], ebx; ret
    let code = [0x89, 0x01, 0xe8, 0x00, 0x01, 0x00, 0x00, 0x89, 0x19, 0xc3];
    assert_eq!(code_writable_reads(&code), 2);
}

/// Store-map lookups of code that only records its code writes, which do not
/// depend on the optimizer.
fn lookups(code: &[u8]) -> usize {
    let [plain, optimized] = [0, 1].map(|level| {
        let mut cfg = wwt::Config::default();
        cfg.opt_level = level;
        cfg.lift.smc_record = true;
        cfg.codegen.smc_record = true;
        assert_eq!(count(code, &cfg, |op| reads(op, CODE_WRITABLE)), 0);
        count(code, &cfg, |op| matches!(op, Operator::I32Load8U { .. }))
    });
    assert_eq!(plain, optimized);
    optimized
}

#[test]
fn neighbouring_stores_share_one_lookup() {
    // mov [ecx], eax; mov [ecx+4], ebx; mov [ecx+0x20], esi; ret
    let fields = [0x89, 0x01, 0x89, 0x59, 0x04, 0x89, 0x71, 0x20, 0xc3];
    assert_eq!(lookups(&fields), 1);
    // push eax; push ebx; push esi; mov [esp+4], edi; add esp, 12; ret
    let pushes = [
        0x50, 0x53, 0x56, 0x89, 0x7c, 0x24, 0x04, 0x83, 0xc4, 0x0c, 0xc3,
    ];
    assert_eq!(lookups(&pushes), 1);
}

#[test]
fn distant_and_unrelated_stores_look_up_their_own_page() {
    // mov [ecx], eax; mov [edx], ebx; ret
    assert_eq!(lookups(&[0x89, 0x01, 0x89, 0x1a, 0xc3]), 2);
    // mov [ecx], eax; mov [ecx+0x2000], ebx; ret
    let far = [0x89, 0x01, 0x89, 0x99, 0x00, 0x20, 0x00, 0x00, 0xc3];
    assert_eq!(lookups(&far), 2);
    // mov [ecx], eax; mov ecx, [ecx+8]; mov [ecx], ebx; ret
    let moved = [0x89, 0x01, 0x8b, 0x49, 0x08, 0x89, 0x19, 0xc3];
    assert_eq!(lookups(&moved), 2);
    // mov [ecx], eax; add ecx, 0x2000; mov [ecx], ebx; ret
    let advanced = [
        0x89, 0x01, 0x81, 0xc1, 0x00, 0x20, 0x00, 0x00, 0x89, 0x19, 0xc3,
    ];
    assert_eq!(lookups(&advanced), 2);
}

#[test]
fn only_writable_code_looks_for_marked_pages() {
    // call $+0x105; ret
    let code = [0xe8, 0x00, 0x01, 0x00, 0x00, 0xc3];
    let mut cfg = wwt::Config::default();
    assert_eq!(count(&code, &cfg, |op| reads(op, SMC_WRITTEN)), 0);
    cfg.lift.smc_deopt = true;
    cfg.codegen.smc_deopt = true;
    // On entry and when the call returns.
    assert_eq!(count(&code, &cfg, |op| reads(op, SMC_WRITTEN)), 2);
}
