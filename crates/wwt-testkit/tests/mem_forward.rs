//! Loads that reuse a value already loaded or stored in the same block
//! (`wwt::opt::forward_memory`) read what memory holds at that point.

use wwt_testkit::case::{hex, Case, Outcome};
use wwt_testkit::exec::{Executor, Run};
use wwt_testkit::layout::*;

const A: u32 = MEM_BASE + 0x40;
const B: u32 = MEM_BASE + 0x80;

/// Runs `code` (ending in `ret`) with eax, ecx, edx, ebx, esi set as given
/// and 32-bit values patched into the window, optimized and in fast mode.
fn run(code: &[u8], regs: [u32; 5], patch: &[(u32, u32)]) -> Outcome {
    let [eax, ecx, edx, ebx, esi] = regs;
    let mut mem_patch = vec![(STACK - MEM_BASE, RET_TGT)];
    mem_patch.extend(patch.iter().map(|&(a, v)| (a - MEM_BASE, v)));
    let case = Case {
        form: "sequence".into(),
        code: hex(code),
        x64: false,
        regs: [eax, ecx, edx, ebx, STACK, 0, esi, 0].map(u64::from).to_vec(),
        eflags: 0x202,
        mem_seed: 7,
        mem_patch,
        fx: None,
    };
    let exec = Executor::new().unwrap();
    let mut outcomes = vec![];
    for cfg in [wwt::Config::default(), wwt::Config::fast()] {
        match exec.run(std::slice::from_ref(&case), &cfg).unwrap().pop().unwrap() {
            Run::Ok(out) => outcomes.push(out),
            Run::Unsupported(why) => panic!("unsupported: {why}"),
        }
    }
    assert_eq!(outcomes[0], outcomes[1], "optimized and fast mode disagree");
    let out = outcomes.pop().unwrap();
    assert_eq!(out.fault, "");
    assert_eq!(out.eip, RET_TGT);
    out
}

fn reg(out: &Outcome, i: usize) -> u32 {
    out.regs[i] as u32
}

/// The 32-bit value at `addr` after the run, given what was patched there.
fn word(out: &Outcome, addr: u32, before: u32) -> u32 {
    let mut b = before.to_le_bytes();
    for &(off, v) in &out.mem {
        let k = off.wrapping_sub(addr - MEM_BASE);
        if k < 4 {
            b[k as usize] = v;
        }
    }
    u32::from_le_bytes(b)
}

const EAX: usize = 0;
const ECX: usize = 1;
const EDX: usize = 2;

#[test]
fn a_load_after_a_store_reads_the_stored_value() {
    // mov [ecx], eax; mov edx, [ecx]; ret
    let out = run(&[0x89, 0x01, 0x8b, 0x11, 0xc3], [0x1234_5678, A, 0, 0, 0], &[(A, 0xdead_beef)]);
    assert_eq!(reg(&out, EDX), 0x1234_5678);
}

#[test]
fn a_store_into_the_loaded_bytes_is_seen() {
    // mov eax, [ecx]; mov [ecx+1], bl; mov edx, [ecx]; ret
    let out = run(
        &[0x8b, 0x01, 0x88, 0x59, 0x01, 0x8b, 0x11, 0xc3],
        [0, A, 0, 0xaa, 0],
        &[(A, 0x4433_2211)],
    );
    assert_eq!(reg(&out, EAX), 0x4433_2211);
    assert_eq!(reg(&out, EDX), 0x4433_aa11);
}

#[test]
fn a_store_through_another_register_is_seen() {
    // mov eax, [ecx]; mov [esi], ebx; mov edx, [ecx]; ret (esi = ecx)
    let out = run(
        &[0x8b, 0x01, 0x89, 0x1e, 0x8b, 0x11, 0xc3],
        [0, A, 0, 0x0bad_f00d, A],
        &[(A, 0x1111_1111)],
    );
    assert_eq!(reg(&out, EAX), 0x1111_1111);
    assert_eq!(reg(&out, EDX), 0x0bad_f00d);
}

#[test]
fn a_store_elsewhere_through_the_same_register_keeps_the_value() {
    // mov eax, [ecx]; mov [ecx+4], ebx; add eax, [ecx]; ret
    let out = run(
        &[0x8b, 0x01, 0x89, 0x59, 0x04, 0x03, 0x01, 0xc3],
        [0, A, 0, 0x5555_5555, 0],
        &[(A, 21), (A + 4, 0)],
    );
    assert_eq!(reg(&out, EAX), 42);
    assert_eq!(word(&out, A + 4, 0), 0x5555_5555);
}

#[test]
fn the_stored_register_changing_afterwards_does_not_change_the_value() {
    // mov [ecx], eax; add eax, 5; mov edx, [ecx]; ret
    let out = run(&[0x89, 0x01, 0x83, 0xc0, 0x05, 0x8b, 0x11, 0xc3], [100, A, 0, 0, 0], &[]);
    assert_eq!(reg(&out, EAX), 105);
    assert_eq!(reg(&out, EDX), 100);
}

#[test]
fn the_address_register_changing_moves_the_load() {
    // mov eax, [ecx]; add ecx, 4; mov edx, [ecx]; ret
    let out = run(
        &[0x8b, 0x01, 0x83, 0xc1, 0x04, 0x8b, 0x11, 0xc3],
        [0, A, 0, 0, 0],
        &[(A, 1), (A + 4, 2)],
    );
    assert_eq!(reg(&out, EAX), 1);
    assert_eq!(reg(&out, ECX), A + 4);
    assert_eq!(reg(&out, EDX), 2);
}

#[test]
fn a_repeated_x87_operand() {
    // fld dword [ecx]; fmul dword [ecx]; fstp dword [edx]; ret
    let out = run(
        &[0xd9, 0x01, 0xd8, 0x09, 0xd9, 0x1a, 0xc3],
        [0, A, B, 0, 0],
        &[(A, 3.0f32.to_bits()), (B, 0)],
    );
    assert_eq!(f32::from_bits(word(&out, B, 0)), 9.0);
}

#[test]
fn narrow_stores_read_back_extended() {
    // mov [ecx], bl; movsx edx, byte [ecx]; movzx eax, byte [ecx]; ret
    let out = run(
        &[0x88, 0x19, 0x0f, 0xbe, 0x11, 0x0f, 0xb6, 0x01, 0xc3],
        [0, A, 0, 0x1234_56f0, 0],
        &[(A, 0)],
    );
    assert_eq!(reg(&out, EDX), 0xffff_fff0);
    assert_eq!(reg(&out, EAX), 0xf0);
    // mov [ecx], bx; movsx edx, word [ecx]; ret
    let out = run(&[0x66, 0x89, 0x19, 0x0f, 0xbf, 0x11, 0xc3], [0, A, 0, 0x1234_8001, 0], &[(A, 0)]);
    assert_eq!(reg(&out, EDX), 0xffff_8001);
}

#[test]
fn narrow_loads_extended_differently() {
    // movsx eax, byte [ecx]; movzx edx, byte [ecx]; ret
    let out = run(&[0x0f, 0xbe, 0x01, 0x0f, 0xb6, 0x11, 0xc3], [0, A, 0, 0, 0], &[(A, 0x80)]);
    assert_eq!(reg(&out, EAX), 0xffff_ff80);
    assert_eq!(reg(&out, EDX), 0x80);
}
