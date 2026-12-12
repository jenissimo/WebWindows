//! Which functions return without writing the flags back: those whose
//! callers never read them, and in a DLL none that other modules can call.

use std::collections::HashSet;

use wwt::discover::{Discovery, FlatCode, SeedKind};
use wwt::ir::Mode;
use wwt::lift::{lift_function, LiftConfig};
use wwt::translate::prove_flags_abi;

const E: u64 = 0x401000; // call I; cmp eax, 1; ret
const I: u64 = 0x401010; // add eax, 1; ret (called by E, which overwrites its flags)
const T: u64 = 0x401020; // jmp J
const J: u64 = 0x401030; // sub eax, 2; ret (left through by T)
const R: u64 = 0x401040; // call K; jz +1; inc eax; ret
const K: u64 = 0x401050; // add eax, 3; ret (called by R, which reads its flags)
const D: u64 = 0x401060; // xor eax, eax; ret (no caller in the module)

fn code() -> FlatCode {
    let mut bytes = vec![0xcc; 0x70];
    let mut put = |at: u64, b: &[u8]| {
        let o = (at - E) as usize;
        bytes[o..o + b.len()].copy_from_slice(b);
    };
    put(E, &[0xe8, 0x0b, 0, 0, 0, 0x83, 0xf8, 0x01, 0xc3]);
    put(I, &[0x83, 0xc0, 0x01, 0xc3]);
    put(T, &[0xe9, 0x0b, 0, 0, 0]);
    put(J, &[0x83, 0xe8, 0x02, 0xc3]);
    put(R, &[0xe8, 0x0b, 0, 0, 0, 0x74, 0x01, 0x40, 0xc3]);
    put(K, &[0x83, 0xc0, 0x03, 0xc3]);
    put(D, &[0x31, 0xc0, 0xc3]);
    FlatCode { base: E, bytes }
}

/// The entries whose returns skip writing the flags back.
fn flag_free_returns(outside: Option<&HashSet<u64>>) -> Vec<u64> {
    let src = code();
    let mut d = Discovery::new_in(Mode::X86);
    for e in [E, T, R] {
        d.add_function_seed(e, SeedKind::Export);
    }
    for e in [J, D] {
        d.add_function_seed(e, SeedKind::Call);
    }
    d.explore(&src);
    let cfg = LiftConfig {
        define_all_flags: true,
        ..LiftConfig::default()
    };
    let mut funcs: Vec<_> = d
        .functions
        .iter()
        .map(|&e| lift_function(&src, &d, e, &cfg).func)
        .collect();
    for f in &mut funcs {
        wwt::opt::lower_flags(f);
    }
    prove_flags_abi(&mut funcs, HashSet::new(), outside);
    let mut out: Vec<u64> = funcs
        .iter()
        .filter(|f| f.abi.flags_dead_at_ret)
        .map(|f| f.entry)
        .collect();
    out.sort();
    out
}

#[test]
fn a_program_keeps_the_flags_only_where_its_callers_read_them() {
    assert_eq!(flag_free_returns(None), [E, I, T, J, R, D]);
}

#[test]
fn a_dll_keeps_them_for_every_function_another_module_can_reach() {
    let outside: HashSet<u64> = [E, T, R].into();
    // E, T and R are exported; J returns on T's behalf; D is never called
    // by the module itself, so only another module can call it.
    assert_eq!(flag_free_returns(Some(&outside)), [I]);
}
