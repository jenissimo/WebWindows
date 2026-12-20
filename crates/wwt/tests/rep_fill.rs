use wwt::discover::{Discovery, FlatCode, SeedKind};
use wwt::ir::{Mode, Op, Term};
use wwt::lift::{lift_function, LiftConfig};

#[test]
fn scalar_stos_does_not_retry_pattern_dispatch() {
    for bytes in [vec![0xf3, 0xab, 0xc3], vec![0x66, 0xf3, 0xab, 0xc3]] {
        let src = FlatCode {
            base: 0x20000,
            bytes,
        };
        let mut d = Discovery::new_in(Mode::X86);
        d.add_function_seed(src.base, SeedKind::Export);
        d.explore(&src);
        let cfg = LiftConfig {
            mode: Mode::X86,
            rep_fill_limit: Some(4 << 20),
            ..LiftConfig::default()
        };
        let f = lift_function(&src, &d, src.base, &cfg).func;
        let fill = f
            .blocks
            .iter()
            .position(|b| {
                b.insts
                    .iter()
                    .any(|i| matches!(i.op, Op::MemFillPattern { .. }))
            })
            .unwrap();
        let scalar = f
            .blocks
            .iter()
            .find_map(|b| match b.term {
                Term::Branch { t, f, .. } if t as usize == fill => Some(f),
                _ => None,
            })
            .unwrap();
        assert!(
            matches!(f.blocks[scalar as usize].term, Term::Branch { t, f, .. } if t == scalar && f != scalar)
        );
    }
}
