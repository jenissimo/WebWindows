use wwt::translate::{build_module, translate_snippet, Config};

#[test]
fn event_stores_match_the_advertised_cpu_layout() {
    let abi: serde_json::Value = serde_json::from_str(&wwt::abi::abi_json()).unwrap();
    let cpu = &abi["cpu"];
    let cfg = Config::default();
    let (f, unsupported) = translate_snippet(&[0xb8, 42, 0, 0, 0, 0xc3], 0x401000, &cfg);
    assert!(unsupported.is_empty());
    let wasm = build_module(&[f], &cfg);
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .unwrap();
    let text = wasmprinter::print_bytes(&wasm).unwrap();
    let base = wwt::abi::cpu::SMC_END_PAGE + 4;
    let has_store = |i: u32| text.contains(&format!("i32.store offset={}\n", base + 4 * i));
    if cfg!(feature = "event-counters") {
        assert_eq!(cpu["EVENT_COUNTERS"], base);
        assert_eq!(cpu["EVENT_COUNT"], 13);
        for i in [0, 7, 8, 9] {
            assert!(has_store(i), "event {i}");
        }
        assert!(!has_store(1));
    } else {
        assert!(cpu["EVENT_COUNTERS"].is_null());
        assert!(cpu["EVENT_COUNT"].is_null());
        assert!(!(0..13).any(has_store));
    }
}
