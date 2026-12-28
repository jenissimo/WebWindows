//! Scalar SSE operations on values with zeros above them, whose merge the
//! optimizer drops (`wwt::opt::drop_lane_merges`), leave every bit of the
//! registers as the plain translation does.

use wwt_testkit::case::{default_fx, hex, Case};
use wwt_testkit::exec::{Executor, Run};
use wwt_testkit::layout::*;

const A: u32 = MEM_BASE + 0x40;
const B: u32 = MEM_BASE + 0x80;

/// 0, -0, 1, -1.5, infinities, NaN, the smallest number and a large one.
const SINGLES: [u32; 9] = [
    0,
    0x8000_0000,
    0x3f80_0000,
    0xbfc0_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    1,
    0x7f00_0000,
];

/// Runs each code with every pair of values at `A` (ecx) and `B` (edx), and
/// with something in all lanes of the registers.
fn same_optimized_and_not(codes: &[Vec<u8>], double: bool) {
    let mut fx = default_fx();
    for (k, byte) in fx[160..288].iter_mut().enumerate() {
        *byte = 0x31 + k as u8;
    }
    let mut cases = vec![];
    for code in codes {
        for a in SINGLES {
            for b in SINGLES {
                // As a double, the same number.
                let words = |v: u32| {
                    let wide = f64::from(f32::from_bits(v)).to_bits();
                    match double {
                        true => [wide as u32, (wide >> 32) as u32],
                        false => [v, 0x4048_f5c3],
                    }
                };
                let mut mem_patch = vec![(STACK - MEM_BASE, RET_TGT)];
                for (at, value) in [(A, words(a)), (B, words(b))] {
                    mem_patch.extend((0..2).map(|k| (at - MEM_BASE + 4 * k, value[k as usize])));
                }
                cases.push(Case {
                    form: "sequence".into(),
                    code: hex(code),
                    x64: false,
                    regs: [a, A, B, 0, STACK, 0, 0, 0].map(u64::from).to_vec(),
                    eflags: 0x202,
                    mem_seed: 7,
                    mem_patch,
                    fx: Some(hex(&fx)),
                });
            }
        }
    }
    let exec = Executor::new().unwrap();
    let optimized = exec.run(&cases, &wwt::Config::default()).unwrap();
    let plain = exec.run(&cases, &wwt::Config::fast()).unwrap();
    for ((case, optimized), plain) in cases.iter().zip(optimized).zip(plain) {
        let (Run::Ok(optimized), Run::Ok(plain)) = (optimized, plain) else {
            panic!("{} is not supported", case.code);
        };
        assert_eq!(plain.fault, "");
        assert_eq!(optimized, plain, "{} {:x?}", case.code, case.mem_patch);
    }
}

/// The scalar operations: add, mul, sub, min, div, max, sqrt.
const OPERATIONS: [u8; 7] = [0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f, 0x51];

fn chains(prefix: u8) -> Vec<Vec<u8>> {
    let mut codes = vec![];
    for first in OPERATIONS {
        for second in OPERATIONS {
            codes.push(
                [
                    &[prefix, 0x0f, 0x10, 0x01][..], // movs  xmm0, [ecx]
                    &[prefix, 0x0f, 0x10, 0x0a],     // movs  xmm1, [edx]
                    &[prefix, 0x0f, first, 0xc1],    // op1   xmm0, xmm1
                    &[0x0f, 0x28, 0xd0],             // movaps xmm2, xmm0
                    &[prefix, 0x0f, second, 0x11],   // op2   xmm2, [ecx]
                    &[prefix, 0x0f, second, 0xd8],   // op2   xmm3, xmm0
                    &[prefix, 0x0f, 0x10, 0xca],     // movs  xmm1, xmm2
                    &[0xc3],
                ]
                .concat(),
            );
        }
    }
    codes
}

#[test]
fn singles() {
    same_optimized_and_not(&chains(0xf3), false);
}

#[test]
fn doubles() {
    same_optimized_and_not(&chains(0xf2), true);
}

#[test]
fn conversions() {
    let code = [
        &[0xf3, 0x0f, 0x10, 0x01][..], // movss    xmm0, [ecx]
        &[0xf3, 0x0f, 0x5a, 0xc8],     // cvtss2sd xmm1, xmm0
        &[0x0f, 0x57, 0xd2],           // xorps    xmm2, xmm2
        &[0xf3, 0x0f, 0x5a, 0xd0],     // cvtss2sd xmm2, xmm0
        &[0xf2, 0x0f, 0x58, 0xd1],     // addsd    xmm2, xmm1
        &[0xf2, 0x0f, 0x5a, 0xda],     // cvtsd2ss xmm3, xmm2
        &[0x0f, 0x57, 0xe4],           // xorps    xmm4, xmm4
        &[0xf2, 0x0f, 0x5a, 0xe2],     // cvtsd2ss xmm4, xmm2
        &[0x66, 0x0f, 0x6e, 0xe8],     // movd     xmm5, eax
        &[0xf3, 0x0f, 0x59, 0xec],     // mulss    xmm5, xmm4
        &[0x0f, 0x57, 0xf6],           // xorps    xmm6, xmm6
        &[0xf3, 0x0f, 0x2a, 0xf0],     // cvtsi2ss xmm6, eax
        &[0xf3, 0x0f, 0x5c, 0xf5],     // subss    xmm6, xmm5
        &[0xf3, 0x0f, 0x2a, 0xf8],     // cvtsi2ss xmm7, eax
        &[0xc3],
    ]
    .concat();
    same_optimized_and_not(&[code], false);
}
