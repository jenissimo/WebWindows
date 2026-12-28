//! Minimal reproductions of translator bugs found by the test layers.

use wwt::{
    ir::{Function, Term, EAX},
    translate::{build_module, translate_snippet},
};

fn translates(code: &[u8]) {
    let cfg = wwt::Config::default();
    let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    let wasm = build_module(&[f], &cfg);
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .expect("valid module");
}

/// Csmith seed 1066 at -O0: `jne` to the next instruction made both arms of
/// the branch the same block, which the structurizer emitted twice.
#[test]
fn conditional_jump_to_next_instruction() {
    // cmp eax, ebx; jne $+2; inc eax; ret
    translates(&[0x39, 0xd8, 0x75, 0x00, 0x40, 0xc3]);
}

/// `rep movsd` in the middle of a block: the rest of the block must stay in
/// the same function rather than exit to an address with no entry.
#[test]
fn rep_movs_mid_block() {
    // mov ecx, 4; rep movsd; mov eax, 1; ret
    translates(&[
        0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0xa5, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,
    ]);
}

/// `cmpxchg` whose destination is the accumulator itself.
#[test]
fn cmpxchg_accumulator_destination() {
    // cmpxchg eax, ecx; ret
    translates(&[0x0f, 0xb1, 0xc8, 0xc3]);
}

/// Wine's kernel32 tests: data decoded as code produced `jmp far [m]`, whose
/// 6-byte far pointer reached code generation as an ordinary load. Far
/// pointers now raise a general protection fault (no unsupported
/// instruction), and the module must still be valid.
#[test]
fn far_pointer_operands_fault() {
    let cfg = wwt::Config::default();
    // jmp far [eax]; call far [eax]; lfs eax, [ecx]
    for code in [
        &[0xff, 0x28][..],
        &[0xff, 0x18, 0xc3],
        &[0x0f, 0xb4, 0x01, 0xc3],
    ] {
        let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
        assert!(unsupported.is_empty(), "{code:x?}: {unsupported:?}");
        let wasm = build_module(&[f], &cfg);
        wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
            .validate_all(&wasm)
            .expect("valid module");
    }
}

/// Large PE functions can contain long chains of nested conditionals.
#[test]
fn emits_deep_dominator_tree_on_a_small_stack() {
    let wasm = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let entry = 0x401000;
            let mut f = Function::new(entry);
            f.new_block(entry);
            let exit = f.new_block(entry + 1);
            let mut current = 0;
            for i in 0..2048 {
                let next = f.new_block(entry + 2 + i);
                f.blocks[current as usize].term = Term::Branch {
                    cond: EAX,
                    t: next,
                    f: exit,
                };
                current = next;
            }
            f.blocks[current as usize].term = Term::Jump(exit);
            f.blocks[exit as usize].term = Term::Ret(EAX);
            build_module(&[f], &wwt::Config::default())
        })
        .expect("start codegen thread")
        .join()
        .expect("emit nested control flow");
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .expect("valid module");
}

/// A native implementation tried first (`Term::NativeTry`): the module
/// imports it with its constant arguments, and keeps the translated body.
#[test]
fn native_try() {
    let cfg = wwt::Config::default();
    // mov eax, [esp+4]; ret
    let (f, _) = translate_snippet(&[0x8b, 0x44, 0x24, 0x04, 0xc3], 0x401000, &cfg);
    let body = f.blocks.len();
    let f = wwt::builtin::with_native_try(f, "native_fn", vec![0x1234, 0x5678]);
    assert_eq!(f.blocks.len(), body + 1);
    assert!(matches!(
        f.blocks[0].term,
        wwt::ir::Term::NativeTry { fallback, .. } if fallback as usize == body
    ));
    let wasm = build_module(&[f], &cfg);
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .expect("valid module");
    let text = wasmprinter::print_bytes(&wasm).unwrap();
    assert!(
        text.contains("(import \"env\" \"native_fn\" (func"),
        "{text}"
    );
    assert!(text.contains("i32.const 4660") && text.contains("i32.const 22136"));
}

/// Every branch hint of a module names an `if` of the function it is for.
#[test]
fn branch_hints_name_the_checks() {
    use wasmparser::{KnownCustom, Operator, Parser, Payload};
    let mut cfg = wwt::Config::default();
    for traps in [false, true] {
        cfg.codegen.mem_traps = traps;
        // again: mov [ecx], eax; call $+0x1000; dec edx; jnz again; ret
        let code = [
            0x89, 0x01, 0xe8, 0xfb, 0x0f, 0x00, 0x00, 0x4a, 0x75, 0xf6, 0xc3,
        ];
        let functions: Vec<_> = [0x401000, 0x402000]
            .map(|at| translate_snippet(&code, at, &cfg).0)
            .into();
        let wasm = build_module(&functions, &cfg);
        let (mut imported, mut bodies, mut hints) = (0, vec![], vec![]);
        for payload in Parser::new(0).parse_all(&wasm) {
            match payload.unwrap() {
                Payload::ImportSection(imports) => {
                    imported = imports
                        .into_imports()
                        .filter(|i| matches!(i.as_ref().unwrap().ty, wasmparser::TypeRef::Func(_)))
                        .count();
                }
                Payload::CustomSection(section) => {
                    if let KnownCustom::BranchHints(reader) = section.as_known() {
                        assert!(bodies.is_empty(), "the hints come before the code");
                        for function in reader {
                            let function = function.unwrap();
                            for hint in function.hints {
                                let hint = hint.unwrap();
                                assert!(!hint.taken);
                                hints.push((function.func, u64::from(hint.func_offset)));
                            }
                        }
                    }
                }
                Payload::CodeSectionEntry(body) => bodies.push(body),
                _ => {}
            }
        }
        // The second half are the small functions that nobody calls.
        for own in [bodies.len() / 2 - 2, bodies.len() / 2 - 1] {
            let count = hints
                .iter()
                .filter(|h| h.0 as usize == imported + own)
                .count();
            assert!(
                count >= 3,
                "a slice check, a call depth and a return: {count}"
            );
        }
        for (function, offset) in hints {
            let body = &bodies[function as usize - imported];
            let at = body.range().start + offset;
            let operators = body
                .get_operators_reader()
                .unwrap()
                .into_iter_with_offsets();
            let found = operators
                .map(Result::unwrap)
                .find(|&(_, place)| place == at);
            assert!(
                matches!(found, Some((Operator::If { .. }, _))),
                "function {function} offset {offset}: {found:?}"
            );
        }
    }
}
