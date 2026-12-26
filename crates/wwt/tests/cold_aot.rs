use wwt::ir::{Function, Inst, Op, Term, Ty, EAX, EBX, ECX, EDX};
use wwt::opt::{analyze, dce, simplify};

fn write(dst: u32, op: Op) -> Inst {
    Inst {
        dst: Some(dst),
        op,
        eip: 0,
    }
}

#[test]
fn switch_dfs_resumes_in_sorted_target_order() {
    let mut f = Function::new(0);
    for addr in 0..6 {
        f.new_block(addr);
    }
    f.blocks[0].term = Term::Switch {
        index: EAX,
        targets: vec![3, 1, 2, 1, 3],
        fallback: ECX,
    };
    f.blocks[1].term = Term::Jump(4);
    f.blocks[4].term = Term::Jump(0);
    f.blocks[2].term = Term::Jump(4);
    f.blocks[3].term = Term::Ret(EBX);
    assert_eq!(f.rpo(), [0, 3, 2, 1, 4]);
}

#[test]
fn copy_is_valid_only_until_source_write_or_block_end() {
    let mut f = Function::new(0);
    f.new_block(0);
    f.new_block(1);
    let saved = f.new_vreg(Ty::I32);
    f.blocks[0].insts = vec![
        write(saved, Op::Copy(EAX)),
        write(EBX, Op::Copy(saved)),
        write(EAX, Op::Const(8)),
        write(ECX, Op::Copy(saved)),
    ];
    f.blocks[0].term = Term::Jump(1);
    f.blocks[1].insts = vec![write(EDX, Op::Copy(EAX))];
    f.blocks[1].term = Term::Ret(saved);
    simplify(&mut f);
    assert_eq!(f.blocks[0].insts[1].op, Op::Copy(EAX));
    assert_eq!(f.blocks[0].insts[3].op, Op::Copy(saved));
    assert_eq!(f.blocks[1].insts[0].op, Op::Copy(EAX));
}

#[test]
fn liveness_distinguishes_local_and_cross_block_temporaries() {
    let mut f = Function::new(0);
    f.new_block(0);
    f.new_block(1);
    let dead = f.new_vreg(Ty::I32);
    let across = f.new_vreg(Ty::I32);
    let local = f.new_vreg(Ty::I32);
    f.blocks[0].insts = vec![write(dead, Op::Const(0)), write(across, Op::Copy(EAX))];
    f.blocks[0].term = Term::Jump(1);
    f.blocks[1].insts = vec![write(local, Op::Copy(across))];
    f.blocks[1].term = Term::Ret(local);
    assert!(analyze(&f).is_live_in(1, across));
    dce(&mut f);
    assert_eq!(f.blocks[0].insts.len(), 1);
    assert_eq!(f.blocks[0].insts[0].dst, Some(across));
    assert_eq!(f.blocks[1].insts[0].dst, Some(local));
}

#[test]
fn pe_reentry_into_a_full_region_keeps_the_shared_tail_reachable() {
    reentry_into_a_full_region(|lift| lift.max_blocks = 2);
    reentry_into_a_full_region(|lift| lift.max_insts = 4);
}

fn reentry_into_a_full_region(limit: impl FnOnce(&mut wwt::lift::LiftConfig)) {
    use std::path::Path;
    use wwt::discover::{Discovery, FlatCode, SeedKind};
    use wwt::pe::PeFile;
    use wwt::translate::{image_meta, translate_discovered, Config};

    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/hello.exe");
    let meta = image_meta(&PeFile::parse(std::fs::read(path).unwrap()).unwrap());
    let base = meta.image_base + 0x1000;
    // Both branches enter the same tail, which consumes the incoming carry.
    let src = FlatCode {
        base,
        bytes: vec![
            0xf9, 0xeb, 3, 0xf8, 0xeb, 0, 0x41, 0xeb, 0, 0x83, 0xd0, 0, 0xc3,
        ],
    };
    let mut d = Discovery::new();
    d.add_function_seed(base, SeedKind::Entry);
    d.add_function_seed(base + 3, SeedKind::Profile);
    d.explore(&src);
    let mut cfg = Config::default();
    cfg.prove_flags_abi = true;
    cfg.lift.define_all_flags = true;
    limit(&mut cfg.lift);
    cfg.keep_ir = true;
    let out = translate_discovered(
        &src,
        &mut d,
        &cfg,
        Some(&meta),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(out.entries, [base, base + 3, base + 6, base + 9]);
    assert!(out.ir[1]
        .blocks
        .iter()
        .any(|b| matches!(b.term, Term::Exit(t) if t == base + 6)));
    assert!(out.ir[2]
        .blocks
        .iter()
        .any(|b| b.addr == base + 6 && !b.insts.is_empty()));
}

#[test]
fn profile_continuations_keep_external_entries_without_copying_every_suffix() {
    use std::path::Path;
    use wwt::discover::{Discovery, FlatCode, SeedKind};
    use wwt::pe::PeFile;
    use wwt::translate::{image_meta, translate_discovered, Config};

    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/hello.exe");
    let meta = image_meta(&PeFile::parse(std::fs::read(path).unwrap()).unwrap());
    let base = meta.image_base + 0x1000;
    // 100 times `inc eax`; `inc ecx`; ret. The profile has all addresses but
    // the last two.
    let src = FlatCode {
        base,
        bytes: [&[0x40; 100][..], &[0x41, 0xc3]].concat(),
    };
    let mut d = Discovery::new();
    d.add_function_seed(base, SeedKind::Entry);
    for label in 1..100 {
        d.add_function_seed(base + label, SeedKind::Profile);
    }
    d.add_function_seed(base + 100, SeedKind::Export);
    d.explore(&src);
    let mut cfg = Config::default();
    cfg.prove_flags_abi = true;
    cfg.lift.define_all_flags = true;
    cfg.keep_ir = true;
    let out = translate_discovered(
        &src,
        &mut d,
        &cfg,
        Some(&meta),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert!(out.entries.iter().copied().eq(base..=base + 100));
    let exits = |i: usize| {
        out.ir[i]
            .blocks
            .iter()
            .filter_map(|b| match b.term {
                Term::Exit(t) => Some(t),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(exits(0), [base + 100]);
    assert_eq!(
        out.ir[0]
            .blocks
            .iter()
            .filter(|b| b.addr < base + 100)
            .count(),
        100
    );
    assert_eq!(exits(1), [base + 2]);
    assert_eq!(exits(99), [base + 100]);
    assert!(exits(100).is_empty());
}
