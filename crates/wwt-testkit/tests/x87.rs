//! The x87 tag word across an inlined call, and results rounded to 24 bits.

use wwt::ir::Function;
use wwt::translate::translate_snippet;
use wwt_testkit::case::{hex, Case};
use wwt_testkit::exec::{Executor, Run};
use wwt_testkit::layout::*;

const A: u32 = MEM_BASE + 0x40;

type Translated = (Function, Vec<(u64, String)>);

/// The 64 bytes at `A` after running `code` (ending in `ret`) on them with ecx = A.
fn run(
    code: &[u8],
    data: &[u8],
    translate: impl Fn(&[u8], u64, &wwt::Config) -> Translated,
) -> Vec<u8> {
    let mut before = data.to_vec();
    before.resize(64, 0);
    let mut mem_patch = vec![(STACK - MEM_BASE, RET_TGT)];
    for (i, word) in before.chunks(4).enumerate() {
        let word = u32::from_le_bytes(word.try_into().unwrap());
        mem_patch.push((A - MEM_BASE + 4 * i as u32, word));
    }
    let case = Case {
        form: "sequence".into(),
        code: hex(code),
        x64: false,
        regs: [0, A, 0, 0, STACK, 0, 0, 0].map(u64::from).to_vec(),
        eflags: 0x202,
        mem_seed: 7,
        mem_patch,
        fx: None,
    };
    let mut traps = wwt::Config::default();
    traps.codegen.mem_traps = true;
    let exec = Executor::new().unwrap();
    let mut results = vec![];
    let protected = wwt::codegen::Protected {
        mmio: true,
        flat: false,
    };
    let protected = wwt::Config::default().with_protected(protected);
    for cfg in [
        wwt::Config::default(),
        traps,
        protected,
        wwt::Config::fast(),
    ] {
        let cases = std::slice::from_ref(&case);
        let Some(Run::Ok(out)) = exec.run_as(cases, &cfg, &translate).unwrap().pop() else {
            panic!("unsupported");
        };
        assert_eq!((out.fault.as_str(), out.eip), ("", RET_TGT));
        let mut after = before.clone();
        for (offset, byte) in out.mem {
            if let Some(b) = after.get_mut(offset.wrapping_sub(A - MEM_BASE) as usize) {
                *b = byte;
            }
        }
        results.push(after);
    }
    let after = results.pop().unwrap();
    assert!(results.iter().all(|other| *other == after), "{results:x?}");
    after
}

#[test]
fn an_inlined_push_marks_its_register_next_to_the_callers() {
    // fld1; call inner; fnstenv [ecx]; ret; inner: fld1; ret
    const INNER: usize = 10;
    let code = [
        0xd9, 0xe8, 0xe8, 3, 0, 0, 0, 0xd9, 0x31, 0xc3, //
        0xd9, 0xe8, 0xc3,
    ];
    let translate = |code: &[u8], base: u64, cfg: &wwt::Config| {
        let (caller, unsupported) = translate_snippet(code, base, cfg);
        let (inner, _) = translate_snippet(&code[INNER..], base + INNER as u64, cfg);
        let mut funcs = [caller, inner];
        assert_eq!(wwt::inline::inline_calls(&mut funcs), [0]);
        let [mut caller, _] = funcs;
        wwt::opt::optimize(&mut caller, cfg.opt_level);
        (caller, unsupported)
    };
    let env = run(&code, &[], translate);
    // The two top registers hold values.
    assert_eq!(u16::from_le_bytes([env[8], env[9]]), 0x0fff);
}

/// `v` with a significand of 24 bits, half to even.
fn round24(v: f64) -> f64 {
    let bits = v.to_bits();
    let (sign, exponent) = (bits & 1 << 63, (bits >> 52) & 0x7ff);
    let mut m = bits & ((1 << 52) - 1);
    if exponent != 0 {
        m |= 1 << 52;
    }
    let drop = (64 - m.leading_zeros()).saturating_sub(24);
    let (unit, rest) = (1u64 << drop, m & ((1 << drop) - 1));
    m -= rest;
    if 2 * rest > unit || 2 * rest == unit && m & unit != 0 {
        m += unit;
    }
    // Adding the significand to the exponent carries into it.
    let magnitude = match exponent {
        0 => m,
        e => (e << 52) + (m - (1 << 52)),
    };
    f64::from_bits(sign | magnitude)
}

#[test]
fn products_keep_24_bits_at_every_magnitude() {
    // fldcw [ecx]; fld qword [ecx+8]; fmul qword [ecx+16]; fstp qword [ecx+24]; ret
    let code = [
        0xd9, 0x29, 0xdd, 0x41, 0x08, 0xdc, 0x49, 0x10, 0xdd, 0x59, 0x18, 0xc3,
    ];
    let mut values = vec![
        (0.0, 5.0),
        (-0.0, 5.0),
        (f64::MIN_POSITIVE, 1.0),
        (f64::MIN_POSITIVE, -0.999_999_999),
        (f64::from_bits(1), 1.0),
        (f64::from_bits(0x1ff_ffff), 1.0),
        (f64::from_bits(0x100_0001), -1.0),
        (f64::MAX, 1.0),
        (f64::INFINITY, -1.0),
    ];
    for exponent in [
        -1074, -1060, -1050, -1049, -1030, -1023, -1022, -1000, -150, -127, -126, 0, 127, 1023,
    ] {
        values.push((
            2f64.powi(exponent / 2),
            2f64.powi(exponent - exponent / 2) * 1.234_567_891_2,
        ));
    }
    for (a, b) in values {
        let mut data = vec![0x7f, 0, 0, 0, 0, 0, 0, 0];
        data.extend(a.to_le_bytes());
        data.extend(b.to_le_bytes());
        let after = run(&code, &data, translate_snippet);
        let got = u64::from_le_bytes(after[24..32].try_into().unwrap());
        let want = round24(a * b).to_bits();
        assert_eq!(got, want, "{a:e} * {b:e}: {got:#x}, not {want:#x}");
    }
}

#[test]
fn ordered_compares_with_a_nan_raise_the_invalid_flag() {
    const NAN: f64 = f64::NAN;
    // fninit; fld qword [ecx+8]; fld qword [ecx]; the comparison; fnstsw [ecx+16]; ret
    let status = |compare: &[u8], a: f64, b: f64| {
        let mut code = vec![0xdb, 0xe3, 0xdd, 0x41, 0x08, 0xdd, 0x01];
        code.extend_from_slice(compare);
        code.extend_from_slice(&[0xdd, 0x79, 0x10, 0xc3]);
        let data = [a.to_le_bytes(), b.to_le_bytes()].concat();
        let after = run(&code, &data, translate_snippet);
        u16::from_le_bytes([after[16], after[17]])
    };
    let ordered: [(&str, &[u8]); 8] = [
        ("fcom st(1)", &[0xd8, 0xd1]),
        ("fcomp st(1)", &[0xd8, 0xd9]),
        ("fcompp", &[0xde, 0xd9]),
        ("fcom qword [ecx+8]", &[0xdc, 0x51, 0x08]),
        ("ftst", &[0xd9, 0xe4]),
        ("ficom word [ecx+24]", &[0xde, 0x51, 0x18]),
        ("fcomi st(1)", &[0xdb, 0xf1]),
        ("fcomip st(1)", &[0xdf, 0xf1]),
    ];
    for (name, code) in ordered {
        assert_eq!(status(code, NAN, 1.0) & 0x3f, 1, "{name}");
        assert_eq!(status(code, 2.0, 1.0) & 0x3f, 0, "{name}");
    }
    let quiet: [(&str, &[u8]); 5] = [
        ("fucom st(1)", &[0xdd, 0xe1]),
        ("fucomp st(1)", &[0xdd, 0xe9]),
        ("fucompp", &[0xda, 0xe9]),
        ("fucomi st(1)", &[0xdb, 0xe9]),
        ("fucomip st(1)", &[0xdf, 0xe9]),
    ];
    for (name, code) in quiet {
        assert_eq!(status(code, NAN, 1.0) & 0x3f, 0, "{name}");
    }
    // The flag stays set, and the condition codes still follow each comparison.
    let sticky = [0xd8, 0xd1, 0xdd, 0xd8, 0xd9, 0xe8, 0xd8, 0xd1];
    assert_eq!(status(&sticky, NAN, 1.0) & 0x4701, 0x4001);
}

#[test]
fn integer_stores_of_what_does_not_fit_raise_the_invalid_flag() {
    // fninit; fld or fild qword [ecx]; the store to [ecx+8]; fnstsw [ecx+16]; ret
    let status = |load: &[u8], store: &[u8], data: [u8; 8]| {
        let code = [&[0xdb, 0xe3], load, store, &[0xdd, 0x79, 0x10, 0xc3]].concat();
        let after = run(&code, &data, translate_snippet);
        let stored = u64::from_le_bytes(after[8..16].try_into().unwrap());
        (stored, u16::from_le_bytes([after[16], after[17]]) & 1)
    };
    let (fld, fild): (&[u8], &[u8]) = (&[0xdd, 0x01], &[0xdf, 0x29]);
    let stores: [(&str, &[u8], f64, f64, u64); 6] = [
        ("fist word", &[0xdf, 0x51, 0x08], 32767.0, 32768.0, 1 << 15),
        (
            "fistp word",
            &[0xdf, 0x59, 0x08],
            -32768.0,
            -32769.0,
            1 << 15,
        ),
        (
            "fistp dword",
            &[0xdb, 0x59, 0x08],
            2147483647.0,
            2147483648.0,
            1 << 31,
        ),
        (
            "fisttp dword",
            &[0xdb, 0x49, 0x08],
            2147483647.5,
            2147483648.0,
            1 << 31,
        ),
        (
            "fistp qword",
            &[0xdf, 0x79, 0x08],
            -(2f64.powi(63)),
            2f64.powi(63),
            1 << 63,
        ),
        ("fisttp qword", &[0xdd, 0x49, 0x08], 0.5, -1e300, 1 << 63),
    ];
    for (name, store, fits, too_big, indefinite) in stores {
        assert_eq!(status(fld, store, fits.to_le_bytes()).1, 0, "{name}");
        for v in [too_big, f64::NAN, f64::INFINITY] {
            assert_eq!(
                status(fld, store, v.to_le_bytes()),
                (indefinite, 1),
                "{name} {v}"
            );
        }
    }
    // As a double this is 2^63, which would not fit.
    let copied = status(fild, &[0xdf, 0x79, 0x08], i64::MAX.to_le_bytes());
    assert_eq!(copied, (i64::MAX as u64, 0));
}
