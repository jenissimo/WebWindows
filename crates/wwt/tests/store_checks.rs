//! Guest stores test `cpu.CODE_WRITABLE` from a local that the function
//! re-reads only where host code may have run.

use wasmparser::{Operator, Parser, Payload};
use wwt::abi::cpu::CODE_WRITABLE;
use wwt::translate::{build_module, translate_snippet};

/// How many times the translated code reads `cpu.CODE_WRITABLE`.
fn code_writable_reads(code: &[u8]) -> usize {
    let cfg = wwt::Config::default();
    let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    let wasm = build_module(&[f], &cfg);
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .expect("valid module");
    let mut n = 0;
    for payload in Parser::new(0).parse_all(&wasm) {
        if let Payload::CodeSectionEntry(body) = payload.unwrap() {
            let mut ops = body.get_operators_reader().unwrap();
            while !ops.eof() {
                if let Operator::I32Load { memarg } = ops.read().unwrap() {
                    if memarg.offset == CODE_WRITABLE as u64 {
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

#[test]
fn a_blocks_stores_share_one_read() {
    // mov [ecx], eax; mov [ecx+4], ebx; mov [edx], esi; ret
    assert_eq!(code_writable_reads(&[0x89, 0x01, 0x89, 0x59, 0x04, 0x89, 0x32, 0xc3]), 1);
}

#[test]
fn a_call_reads_it_again() {
    // mov [ecx], eax; call $+0x105; mov [ecx], ebx; ret
    let code = [0x89, 0x01, 0xe8, 0x00, 0x01, 0x00, 0x00, 0x89, 0x19, 0xc3];
    assert_eq!(code_writable_reads(&code), 2);
}
