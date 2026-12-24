//! Which functions return without writing the flags back: those whose
//! callers never read them, and in a DLL none that other modules know.

use std::collections::HashSet;
use std::path::Path;

use wwt::discover::{Discovery, FlatCode, SeedKind};
use wwt::ir::{Function, Mode, FLAG_STATE};
use wwt::lift::{lift_function, LiftConfig};
use wwt::opt;
use wwt::pe::{Export, ExportTarget, PeFile};
use wwt::translate::{callers, image_meta, prove_flags_abi, Callers};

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

/// The functions of `src` at `exported`, `called` and what those call, with
/// what is known of the flags.
fn functions(src: &FlatCode, exported: &[u64], called: &[u64], callers: &Callers) -> Vec<Function> {
    let mut d = Discovery::new_in(Mode::X86);
    for &e in exported {
        d.add_function_seed(e, SeedKind::Export);
    }
    for &e in called {
        d.add_function_seed(e, SeedKind::Call);
    }
    d.explore(src);
    let cfg = LiftConfig {
        define_all_flags: true,
        ..LiftConfig::default()
    };
    let mut funcs: Vec<_> = d
        .functions
        .iter()
        .map(|e| lift_function(src, &d, e, &cfg).func)
        .collect();
    for f in &mut funcs {
        opt::lower_flags(f);
    }
    prove_flags_abi(&mut funcs, HashSet::new(), callers);
    funcs.sort_by_key(|f| f.entry);
    funcs
}

/// The entries whose returns skip writing the flags back.
fn flag_free_returns(outside: Option<HashSet<u64>>) -> Vec<u64> {
    let callers = Callers {
        outside,
        pointed: None,
    };
    flag_free(&functions(&code(), &[E, T, R], &[J, D], &callers))
}

fn flag_free(funcs: &[Function]) -> Vec<u64> {
    let free = funcs.iter().filter(|f| f.abi.flags_dead_at_ret);
    free.map(|f| f.entry).collect()
}

#[test]
fn a_program_keeps_the_flags_only_where_its_callers_read_them() {
    assert_eq!(flag_free_returns(None), [E, I, T, J, R, D]);
}

#[test]
fn a_dll_keeps_them_for_every_function_another_module_knows() {
    // E, T and R are exported; J returns on T's behalf. Other modules can
    // only get to D by a pointer, and expect no flags of it.
    assert_eq!(flag_free_returns(Some([E, T, R].into())), [I, D]);
}

#[test]
fn other_modules_do_not_read_the_flags_of_cpp_functions() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/hello.exe");
    let mut meta = image_meta(&PeFile::parse(std::fs::read(path).unwrap()).unwrap());
    meta.is_dll = true;
    let names = [
        Some("?Tick@AActor@@UAEHM@Z"),
        Some("_ZN5Actor4TickEf"),
        Some("@System@@LStrCmp$qqrv"),
        None,
    ];
    meta.exports = (0..)
        .zip(names)
        .map(|(ordinal, name)| Export {
            ordinal,
            name: name.map(str::to_string),
            target: ExportTarget::Rva(0x1000 + ordinal),
        })
        .collect();
    let first = meta.image_base + 0x1000;
    let known = callers(Some(&meta), &Discovery::new_in(Mode::X86)).outside;
    assert_eq!(known, Some([first + 2, first + 3].into()));
}

/// Whether a program may have a function return without the flags when it also
/// has the code `rest` after a call of an address it computes (`call edx`).
fn free_beside(rest: &[u8]) -> bool {
    let mut bytes = vec![0xcc; 0x70];
    bytes[..2].copy_from_slice(&[0xff, 0xd2]);
    bytes[2..2 + rest.len()].copy_from_slice(rest);
    bytes[(K - E) as usize..][..4].copy_from_slice(&[0x83, 0xc0, 0x03, 0xc3]);
    let src = FlatCode { base: E, bytes };
    flag_free(&functions(&src, &[E, K], &[], &Callers::default())).contains(&K)
}

#[test]
fn flags_read_after_a_call_of_any_function_are_kept_by_all() {
    // jz +1; inc eax; ret
    assert!(!free_beside(&[0x74, 0x01, 0x40, 0xc3]));
    // inc esi; jc +1; inc eax; ret (inc keeps the carry)
    assert!(!free_beside(&[0x46, 0x72, 0x01, 0x40, 0xc3]));
    // sbb eax, eax; ret
    assert!(!free_beside(&[0x19, 0xc0, 0xc3]));
}

#[test]
fn an_unknown_function_is_one_that_a_pointer_leads_to() {
    // call edx; jz +1; inc eax; ret
    let mut bytes = vec![0xcc; 0x70];
    bytes[..6].copy_from_slice(&[0xff, 0xd2, 0x74, 0x01, 0x40, 0xc3]);
    bytes[(I - E) as usize] = 0xc3;
    // jmp J; ret
    bytes[(T - E) as usize..][..5].copy_from_slice(&[0xe9, 0x0b, 0, 0, 0]);
    bytes[(J - E) as usize] = 0xc3;
    let callers = Callers {
        outside: None,
        pointed: Some([T].into()),
    };
    let src = FlatCode { base: E, bytes };
    // T returns through J.
    assert_eq!(
        flag_free(&functions(&src, &[E, I, T], &[J], &callers)),
        [E, I]
    );
}

#[test]
fn a_flag_that_is_only_kept_is_not_read() {
    // inc esi; cmp esi, edi; ret
    assert!(free_beside(&[0x46, 0x39, 0xfe, 0xc3]));
    // shl eax, cl; ret (changes no flags when cl is 0)
    assert!(free_beside(&[0xd3, 0xe0, 0xc3]));
}

#[test]
fn code_that_is_not_known_does_not_read_the_flags_of_the_call_before() {
    // mov eax, [esi]; mov edx, [eax + 0x2c]; jmp edx (a method called last)
    assert!(free_beside(&[0x8b, 0x06, 0x8b, 0x50, 0x2c, 0xff, 0xe2]));
    // jmp [ecx * 4 + 0x500000]
    assert!(free_beside(&[0xff, 0x24, 0x8d, 0, 0, 0x50, 0]));
    // call 0x501007; ret (outside the code)
    assert!(free_beside(&[0xe8, 0, 0, 0x10, 0, 0xc3]));
}

#[test]
fn a_jump_keeps_the_flags_unless_it_calls_a_function() {
    // cmp eax, 1; jump
    let writes_flags = |jump: &[u8]| {
        let mut bytes = vec![0xcc; 0x20];
        bytes[..3].copy_from_slice(&[0x83, 0xf8, 0x01]);
        bytes[3..3 + jump.len()].copy_from_slice(jump);
        let funcs = functions(&FlatCode { base: E, bytes }, &[E], &[], &Callers::default());
        let flags = FLAG_STATE.iter().map(|&f| 1u64 << f).sum::<u64>();
        opt::term_sync(&funcs[0], 0) & flags != 0
    };
    // jmp [ecx * 4 + 0x500000]: perhaps a jump table that was not recognized.
    assert!(writes_flags(&[0xff, 0x24, 0x8d, 0, 0, 0x50, 0]));
    // jmp [eax + 0x500000]
    assert!(writes_flags(&[0xff, 0xa0, 0, 0, 0x50, 0]));
    // jmp [esp - 4]: pushed and popped, as obfuscated code jumps.
    assert!(writes_flags(&[0xff, 0x64, 0x24, 0xfc]));
    // jmp [eax + 0x2c]
    assert!(!writes_flags(&[0xff, 0x60, 0x2c]));
    // jmp [0x500000]
    assert!(!writes_flags(&[0xff, 0x25, 0, 0, 0x50, 0]));
    // jmp [esp + 4]
    assert!(!writes_flags(&[0xff, 0x64, 0x24, 0x04]));
}
