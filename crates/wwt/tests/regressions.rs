//! Minimal reproductions of translator bugs found by the test layers.

use wwt::translate::{build_module, translate_snippet};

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

#[test]
fn x87_guard_keeps_dominating_jump_table_address() {
    use wwt::discover::{Discovery, FlatCode, JumpTable, SeedKind};
    use wwt::ir::Term;
    use wwt::lift::{lift_function, LiftConfig};

    const BASE: u64 = 0x401000;
    const TABLE: u64 = 0x402000;
    let mov = [0x8b, 0x04, 0x8d, 0x00, 0x20, 0x40, 0x00]; // mov eax,[ecx*4+TABLE]
    let fld1 = [0xd9, 0xe8];
    let fchs = [0xd9, 0xe0];
    for mov_in_guard in [false, true] {
        let mut bytes = if mov_in_guard {
            [&fld1[..], &mov, &fchs].concat()
        } else {
            [&mov[..], &fld1, &fchs].concat()
        };
        let jmp = BASE + bytes.len() as u64;
        bytes.extend([0xff, 0xe0, 0xc3, 0xc3]); // jmp eax; ret; ret
        let src = FlatCode { base: BASE, bytes };
        let targets = vec![jmp + 2, jmp + 3];
        let mut d = Discovery::new();
        d.add_function_seed(BASE, SeedKind::Profile);
        d.leaders.extend(&targets);
        d.jump_tables.insert(jmp, JumpTable { base: TABLE, targets, entry_size: 4 });
        d.explore(&src);

        for x87_zero_mask in [false, true] {
            let config = LiftConfig { x87_zero_mask, ..LiftConfig::default() };
            let lifted = lift_function(&src, &d, BASE, &config);
            assert!(lifted.unsupported.is_empty(), "{:?}", lifted.unsupported);
            assert_eq!(lifted.func.x87_zero_fragments, u32::from(x87_zero_mask));
            let dispatch = lifted.func.blocks.iter().find(|block| {
                matches!(block.term, Term::Switch { .. } | Term::JmpInd(_))
            }).expect("indirect jump lowered");
            // Only the pre-guard MOV supplies a vreg that dominates both paths.
            assert_eq!(
                matches!(dispatch.term, Term::Switch { .. }),
                !x87_zero_mask || !mov_in_guard
            );
        }
    }
}
