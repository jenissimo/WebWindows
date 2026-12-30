#[test]
fn a_jump_table_outside_the_window_is_checked_as_it_is_used() {
    use wwt::discover::{FlatCode, HintedCode};
    use wwt::translate::translate_region;

    let base = 0x401000u64;
    let table = 0x405000u32;
    let mut code = vec![0x83, 0xf8, 2, 0x77, 11, 0xff, 0x24, 0x85];
    code.extend(table.to_le_bytes());
    code.extend([0x41, 0xc3, 0x49, 0xc3, 0xc3]);
    let entries = [0x40100cu32, 0x40100e, 0x40100c];
    let data = entries
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .collect::<Vec<_>>();
    let mut cfg = wwt::Config::fast();
    cfg.codegen.smc_deopt = true;
    let flat = || FlatCode {
        base,
        bytes: code.clone(),
    };
    let text = |wasm: &[u8]| {
        wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
            .validate_all(wasm)
            .expect("valid module");
        wasmprinter::print_bytes(wasm).unwrap()
    };
    let plain = translate_region(&flat(), &[base], &cfg).unwrap();
    let tables = |text: &str| text.matches("br_table").count();
    let before = tables(&text(&plain.wasm));
    let data = [table.to_le_bytes().as_slice(), &12u32.to_le_bytes(), &data].concat();
    let hinted = HintedCode {
        code: flat(),
        data: &data,
    };
    let mut external = flat();
    external.bytes[4] = 100;
    let direct = translate_region(&external, &[base], &cfg).unwrap();
    let outside = HintedCode {
        code: external,
        data: &data,
    };
    assert_eq!(
        translate_region(&outside, &[base], &cfg).unwrap().wasm,
        direct.wasm
    );
    let mut short = data[..16].to_vec();
    short[4] = 8;
    let partial = HintedCode {
        code: flat(),
        data: &short,
    };
    assert_eq!(
        translate_region(&partial, &[base], &cfg).unwrap().wasm,
        plain.wasm
    );
    let hinted = translate_region(&hinted, &[base], &cfg).unwrap();
    let hinted = text(&hinted.wasm);
    assert_eq!(tables(&hinted), before + 1, "{hinted}");
    for t in entries {
        assert!(
            hinted.contains(&format!("i32.const {}", t as i32)),
            "{t:x} {hinted}"
        );
    }
}
