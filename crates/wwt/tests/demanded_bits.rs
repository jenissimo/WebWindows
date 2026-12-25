//! A merge into a register that keeps only part of it, or into the x87
//! status word whose condition bits a later comparison replaces, does not
//! keep the replaced part alive (`opt::demanded_bits`).

use wwt::ir::*;
use wwt::translate::translate_snippet;

fn translate(code: &[u8], traps: bool) -> Function {
    let mut cfg = wwt::Config::default();
    cfg.codegen.mem_traps = traps;
    let (f, unsupported) = translate_snippet(code, 0x401000, &cfg);
    assert!(unsupported.is_empty(), "{unsupported:?}");
    f
}

fn is_const(f: &Function, v: V, c: u64) -> bool {
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.dst == Some(v) && i.op == Op::Const(c))
}

/// Operations `op` with the constant `c` as one operand, in the block at `addr`.
fn with_const(f: &Function, addr: u64, op: BinOp, c: u64) -> usize {
    let blk = f.blocks.iter().find(|b| b.addr == addr).expect("block");
    blk.insts
        .iter()
        .filter(|i| matches!(i.op, Op::Bin(o, a, b) if o == op && (is_const(f, a, c) || is_const(f, b, c))))
        .count()
}

/// fld dword [ecx]; fcomp dword [edx]; fnstsw ax; test ah, 41h; jne +2; xor ebx, ebx;
/// fld dword [ecx+4]; fcomp dword [edx+4]; fnstsw ax; test ah, 41h; jne +2; xor esi, esi;
/// mov eax, 1; ret
const TWO_COMPARES: &[u8] = &[
    0xd9, 0x01, 0xd8, 0x1a, 0xdf, 0xe0, 0xf6, 0xc4, 0x41, 0x75, 0x02, 0x31, 0xdb, //
    0xd9, 0x41, 0x04, 0xd8, 0x5a, 0x04, 0xdf, 0xe0, 0xf6, 0xc4, 0x41, 0x75, 0x02, 0x31,
    0xf6, //
    0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,
];

/// C3 goes to bit 14 of the status word.
fn c3_placements(f: &Function, addr: u64) -> usize {
    with_const(f, addr, BinOp::I32Shl, 14)
}

#[test]
fn condition_bits_a_later_comparison_replaces_are_not_computed() {
    let f = translate(TWO_COMPARES, true);
    assert_eq!(c3_placements(&f, 0x401000), 0);
    assert_eq!(
        c3_placements(&f, 0x40100d),
        1,
        "the last comparison's are written back"
    );
}

#[test]
fn condition_bits_stay_when_a_checked_load_may_fault_before_the_next_comparison() {
    let f = translate(TWO_COMPARES, false);
    assert_eq!(c3_placements(&f, 0x401000), 1);
}

/// mov al, [ecx]; test al, al; jz +1; inc ebx; mov eax, ebx; ret
const BYTE_TESTED_THEN_OVERWRITTEN: &[u8] =
    &[0x8a, 0x01, 0x84, 0xc0, 0x74, 0x01, 0x43, 0x89, 0xd8, 0xc3];

/// mov al, [ecx]; test al, al; jz +1; inc ebx; ret
const BYTE_TESTED_AND_RETURNED: &[u8] = &[0x8a, 0x01, 0x84, 0xc0, 0x74, 0x01, 0x43, 0xc3];

#[test]
fn a_byte_merge_read_only_in_its_byte_is_not_merged() {
    let f = translate(BYTE_TESTED_THEN_OVERWRITTEN, false);
    assert_eq!(with_const(&f, 0x401000, BinOp::I32And, 0xffff_ff00), 0);
}

#[test]
fn a_byte_merge_whose_register_is_returned_is_merged() {
    let f = translate(BYTE_TESTED_AND_RETURNED, false);
    assert_eq!(with_const(&f, 0x401000, BinOp::I32And, 0xffff_ff00), 1);
}

/// again: mov [ecx], eax; add ecx, 4; dec edx; jnz again; xor eax, eax; ret
const COUNTED_LOOP: &[u8] = &[
    0x89, 0x01, 0x83, 0xc1, 0x04, 0x4a, 0x75, 0xf8, 0x31, 0xc0, 0xc3,
];

/// `dec` keeps the carry, so what the flags hold goes around the loop, but only
/// the check of the time slice at its end could read it.
#[test]
fn flags_a_loop_only_carries_around_are_not_computed() {
    let f = translate(COUNTED_LOOP, true);
    let flags_written = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.dst, Some(FK | FR | FA | FB | FC)) && !matches!(i.op, Op::Const(_)))
        .count();
    // Those of `xor eax, eax` alone.
    assert_eq!(flags_written, 1, "{f}");
}

/// xor ecx, ecx; cmp ecx, 20h; again: jae out; mov byte [edx+ecx], 0; inc ecx; cmp ecx, 20h;
/// jl again; out: xor eax, eax; ret
const COMPARED_BEFORE_THE_LOOP: &[u8] = &[
    0x31, 0xc9, 0x83, 0xf9, 0x20, 0x73, 0x0a, 0xc6, 0x04, 0x0a, 0x00, 0x41, 0x83, 0xf9, 0x20, 0x7c,
    0xf4, 0x31, 0xc0, 0xc3,
];

/// test eax, eax; again: jb out; mov [ecx], eax; add ecx, 4; test ecx, ecx; jne again;
/// out: xor eax, eax; ret
const CARRY_KNOWN_CLEAR: &[u8] = &[
    0x85, 0xc0, 0x72, 0x09, 0x89, 0x01, 0x83, 0xc1, 0x04, 0x85, 0xc9, 0x75, 0xf5, 0x31, 0xc0, 0xc3,
];

/// The loop starts with a condition on flags whose kind is known there, or whose value even is.
/// A thread that resumes at its start knows neither: it needs the kind and the operands.
#[test]
fn a_preempted_thread_finds_the_flags_its_loop_starts_with() {
    for (code, header, kind, operands) in [
        (COMPARED_BEFORE_THE_LOOP, 0x401005, "sub", &[FA, FB][..]),
        (CARRY_KNOWN_CLEAR, 0x401002, "logic", &[FR]),
    ] {
        let f = translate(code, true);
        let back = |b: &&Block| {
            b.addr > header
                && b.term
                    .successors()
                    .into_iter()
                    .any(|s| f.blocks[s as usize].addr == header)
        };
        let latch = f.blocks.iter().find(back).expect("a back edge");
        for v in [FK].iter().chain(operands) {
            assert!(
                latch.insts.iter().any(|i| i.dst == Some(*v)),
                "{kind}: {v}\n{f}"
            );
        }
    }
}
