//! Layer 1: every instruction form against results recorded on real CPUs.

use wwt_testkit::case::{hex, read_fixtures, Case};
use wwt_testkit::exec::{Executor, Run};
use wwt_testkit::suite::{fixture_path, run_fixtures};

/// The native oracle recorded BMI1/ABM results. The translator reports
/// neither feature and decodes these as BSF/BSR with a prefix that has no
/// effect (`bit_counts_without_the_feature_ignore_the_prefix`).
fn counts_bits(case: &Case) -> bool {
    case.form.starts_with("Lzcnt_") || case.form.starts_with("Tzcnt_")
}

/// Runs a group optimized and in fast mode, plus the `extra` configurations.
fn run_group_with(group: &str, extra: &[(&str, wwt::Config)]) {
    let mut fixtures = read_fixtures(&fixture_path(group)).unwrap();
    fixtures.retain(|f| !counts_bits(&f.case));
    let configs = [
        ("optimized", wwt::Config::default()),
        ("fast mode", wwt::Config::fast()),
    ];
    for (name, cfg) in configs.iter().chain(extra) {
        let summary = run_fixtures(&fixtures, cfg).unwrap();
        let report = summary.report();
        eprintln!("{group} ({name}): {report}");
        let (_, fail, _) = summary.totals();
        assert_eq!(fail, 0, "{group} ({name}) has failing cases:\n{report}");
    }
}

mod i386 {
    use super::run_group_with;
    use wwt::codegen::Protected;
    use wwt::Config;

    /// In protected mode, too: with page tables and possible device accesses,
    /// and with neither.
    fn run_group(group: &str) {
        let (paged, flat) = (
            Protected {
                mmio: true,
                flat: false,
            },
            Protected {
                mmio: false,
                flat: true,
            },
        );
        let configs = [
            ("protected", Config::default().with_protected(paged)),
            ("protected, fast", Config::fast().with_protected(paged)),
            ("protected, flat", Config::default().with_protected(flat)),
        ];
        run_group_with(group, &configs);
    }

    #[test]
    fn integer() {
        run_group("integer");
    }

    #[test]
    fn fusion() {
        run_group("fusion");
    }

    #[test]
    fn x87() {
        run_group("x87");
    }

    #[test]
    fn sse() {
        run_group("sse");
    }
}

/// F3 0F BC/BD gives what BSF/BSR give after a prefix of the same length
/// that never has an effect here (a DS override).
fn ignores_bit_count_prefix(group: &str) {
    let fixtures = read_fixtures(&fixture_path(group)).unwrap();
    let (mut cases, mut plain) = (Vec::new(), Vec::new());
    for f in fixtures.iter().filter(|f| counts_bits(&f.case)) {
        let mut code = f.case.code_bytes();
        let prefix = code.iter().position(|&b| b == 0xf3).unwrap();
        code[prefix] = 0x3e;
        cases.push(f.case.clone());
        plain.push(Case {
            code: hex(&code),
            ..f.case.clone()
        });
    }
    assert!(!cases.is_empty());
    let exec = Executor::new().unwrap();
    for cfg in [wwt::Config::default(), wwt::Config::fast()] {
        let counts = exec.run(&cases, &cfg).unwrap();
        let scans = exec.run(&plain, &cfg).unwrap();
        for ((case, count), scan) in cases.iter().zip(counts).zip(scans) {
            let (Run::Ok(count), Run::Ok(scan)) = (count, scan) else {
                panic!("{} {} is not supported", case.form, case.code);
            };
            assert_eq!(count, scan, "{} {}", case.form, case.code);
        }
    }
}

#[test]
fn bit_counts_without_the_feature_ignore_the_prefix() {
    ignores_bit_count_prefix("integer");
    ignores_bit_count_prefix("integer64");
}

// x86-64: the executor runs these in the translator's 64-bit mode, also
// with a 64-bit WebAssembly memory.

fn mem64() -> [(&'static str, wwt::Config); 1] {
    [("memory64", wwt::Config::default().with_mem64(true))]
}

#[test]
fn integer64() {
    run_group_with("integer64", &mem64());
}

#[test]
fn fusion64() {
    run_group_with("fusion64", &mem64());
}

#[test]
fn sse64() {
    run_group_with("sse64", &mem64());
}
