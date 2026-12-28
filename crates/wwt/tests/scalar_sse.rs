//! Scalar SSE operations put their result into the old value with a shuffle,
//! unless the lanes above it are zero anyway (`opt::drop_lane_merges`).

use wwt::ir::*;
use wwt::translate::translate_snippet;

/// The shuffles left of `code`, before a `ret`.
fn shuffles(code: &[&[u8]]) -> usize {
    let mut code = code.concat();
    code.push(0xc3);
    let (f, unsupported) = translate_snippet(&code, 0x401000, &wwt::Config::default());
    assert!(unsupported.is_empty(), "{unsupported:?}");
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Vec(VecOp::Shuffle(_), _)))
        .count()
}

const MOVSS_XMM0_ECX: &[u8] = &[0xf3, 0x0f, 0x10, 0x01];
const MOVSS_XMM1_EDX: &[u8] = &[0xf3, 0x0f, 0x10, 0x0a];
const MOVSD_XMM0_ECX: &[u8] = &[0xf2, 0x0f, 0x10, 0x01];
const MULSS_XMM0_EDX: &[u8] = &[0xf3, 0x0f, 0x59, 0x02];
const MULSS_XMM0_XMM1: &[u8] = &[0xf3, 0x0f, 0x59, 0xc1];
const SUBSS_XMM1_XMM0: &[u8] = &[0xf3, 0x0f, 0x5c, 0xc8];
const DIVSS_XMM0_EDX: &[u8] = &[0xf3, 0x0f, 0x5e, 0x02];
const ADDSD_XMM0_EDX: &[u8] = &[0xf2, 0x0f, 0x58, 0x02];
const MOVSS_XMM1_XMM0: &[u8] = &[0xf3, 0x0f, 0x10, 0xc8];
const XORPS_XMM1_XMM1: &[u8] = &[0x0f, 0x57, 0xc9];

#[test]
fn a_loaded_value_needs_no_merge() {
    assert_eq!(shuffles(&[MOVSS_XMM0_ECX, MULSS_XMM0_EDX]), 0);
    assert_eq!(shuffles(&[MOVSD_XMM0_ECX, ADDSD_XMM0_EDX]), 0);
    let chain = [MOVSS_XMM0_ECX, MOVSS_XMM1_EDX, MULSS_XMM0_XMM1];
    assert_eq!(shuffles(&chain), 0);
    assert_eq!(shuffles(&[&chain[..], &[SUBSS_XMM1_XMM0]].concat()), 0);
    let copied = [XORPS_XMM1_XMM1, MOVSS_XMM0_ECX, MOVSS_XMM1_XMM0];
    assert_eq!(shuffles(&copied), 0);
}

#[test]
fn unknown_lanes_are_kept() {
    // The old value of the destination.
    assert_eq!(shuffles(&[MULSS_XMM0_EDX]), 1);
    assert_eq!(shuffles(&[MOVSS_XMM0_ECX, MOVSS_XMM1_XMM0]), 1);
    // A source with something in them: times +0 it could give -0 or NaN.
    assert_eq!(shuffles(&[MOVSS_XMM0_ECX, MULSS_XMM0_XMM1]), 1);
    // A double's upper half is not a single's.
    assert_eq!(shuffles(&[MOVSD_XMM0_ECX, MULSS_XMM0_EDX]), 1);
}

#[test]
fn a_quotient_of_zeros_is_not_zero() {
    assert_eq!(shuffles(&[MOVSS_XMM0_ECX, DIVSS_XMM0_EDX]), 1);
}
