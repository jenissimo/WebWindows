//! Code too long for one WebAssembly function.

use wwt::discover::FlatCode;
use wwt::ir::{Function, Term};
use wwt::translate::{translate_region_with_known, Translation, MAX_FUNCTION_BYTES};
use wwt::Config;

const BASE: u64 = 0x401000;

fn translate(bytes: Vec<u8>, cfg: &Config) -> Translation {
    translate_region_with_known(&FlatCode { base: BASE, bytes }, &[BASE], &[], cfg).unwrap()
}

fn config() -> Config {
    Config {
        keep_ir: true,
        ..Config::default()
    }
}

fn exits(f: &Function) -> Vec<u64> {
    let exit = |term: &Term| match term {
        Term::Exit(to) => Some(*to),
        _ => None,
    };
    f.blocks.iter().filter_map(|b| exit(&b.term)).collect()
}

/// Of a valid module.
fn longest_function(wasm: &[u8]) -> usize {
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(wasm)
        .expect("valid module");
    let bodies = wasmparser::Parser::new(0).parse_all(wasm);
    let sizes = bodies.filter_map(|part| match part.unwrap() {
        wasmparser::Payload::CodeSectionEntry(body) => Some(body.as_bytes().len()),
        _ => None,
    });
    sizes.max().unwrap()
}

/// Each function goes on in the next, and engines accept all of them.
fn check_chain(out: &Translation) {
    for (f, next) in out.ir.iter().zip(&out.entries[1..]) {
        assert_eq!(exits(f), [*next]);
    }
    let longest = longest_function(&out.wasm);
    assert!(longest <= MAX_FUNCTION_BYTES, "{longest}");
    assert!(longest <= out.report.longest_function);
}

#[test]
fn a_long_run_becomes_several_functions() {
    // add [eax], al, as in the zero bytes of packed files; ret
    let cfg = config();
    let max = cfg.lift.max_insts;
    let mut code = vec![0; 2 * 8 * max];
    code.push(0xc3);
    let fits = translate(code[2 * 7 * max + 2..].to_vec(), &cfg);
    assert_eq!(fits.entries, [BASE]);
    let out = translate(code, &cfg);
    let starts = (0..=8).map(|k| BASE + 2 * k * max as u64);
    assert!(out.entries.iter().copied().eq(starts), "{:x?}", out.entries);
    check_chain(&out);
    let all: usize = out.wasm.len();
    assert!(all > MAX_FUNCTION_BYTES, "one function would fit: {all}");
}

#[test]
fn instructions_that_take_more_code_make_shorter_functions() {
    // adc [ebx + 4 * ecx + 0x1000000], eax; fxsave [ebx]
    for (unit, count) in [
        (&[0x11, 0x84, 0x8b, 0, 0, 0, 0x01][..], 50_000),
        (&[0x0f, 0xae, 0x03], 2_000),
    ] {
        let mut code = unit.repeat(count - 1);
        code.push(0xc3);
        let out = translate(code, &config());
        assert!(out.entries.len() > 1, "{unit:x?}");
        check_chain(&out);
    }
}

#[test]
fn blocks_beyond_the_limit_start_functions() {
    // 0: test eax, eax; jz 6;  4: inc eax; inc ecx;  6: dec eax; dec edx; ret
    let code = vec![0x85, 0xc0, 0x74, 0x02, 0x40, 0x41, 0x48, 0x4a, 0xc3];
    let mut cfg = config();
    assert_eq!(translate(code.clone(), &cfg).entries, [BASE]);
    // The jump's target comes first and fits, the block it skips does not.
    cfg.lift.max_insts = 5;
    let out = translate(code, &cfg);
    assert_eq!(out.entries, [BASE, BASE + 4]);
    assert_eq!(exits(&out.ir[0]), [BASE + 4]);
    assert!(exits(&out.ir[1]).is_empty());
}
