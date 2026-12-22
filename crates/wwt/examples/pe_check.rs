//! Translates every captured PE and compares the output with a golden list:
//! `pe_check <fixture dir> <golden file> [--write] [--only prefix] [--threads n]`.
//! Each fixture runs twice: as captured, and with synthetic inlining hints.
//! `--threads` is how many threads work on one PE (1 when not given).
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hasher};
use std::sync::{atomic::AtomicUsize, atomic::Ordering, Mutex};
use wwt::ir::{CallTarget, Function, Term};
use wwt::parallel::NativeThreads;
use wwt::{pe::PeFile, translate, Config};

fn size(f: &Function) -> usize {
    f.blocks.iter().map(|b| b.insts.len() + 1).sum()
}

fn config(meta: &str) -> Config {
    let v: serde_json::Value = serde_json::from_str(meta).unwrap();
    let limit = v["guestLimit"].as_u64().unwrap() as u32;
    let writes = v["codeWrites"].as_str().unwrap();
    let mut cfg = Config::default();
    cfg.codegen.mem_traps = true;
    let checks = writes != "ignore";
    cfg.lift.smc_checks = checks;
    cfg.codegen.smc_checks = checks;
    cfg.lift.smc_record = writes == "record";
    cfg.codegen.smc_record = writes == "record";
    cfg.lift.smc_deopt = writes == "leave";
    cfg.codegen.smc_deopt = writes == "leave";
    cfg.codegen.report_source_ranges = writes == "leave";
    cfg.codegen.guest_limit = Some(limit);
    cfg.lift.rep_fill_limit = Some(limit);
    cfg
}

fn edges(funcs: &[Function]) -> Vec<(u64, u64)> {
    let sizes: HashMap<u64, usize> = funcs.iter().map(|f| (f.entry, size(f))).collect();
    let mut out = vec![];
    for f in funcs {
        for b in &f.blocks {
            if let Term::Call {
                target: CallTarget::Direct(t),
                ..
            } = b.term
            {
                if sizes.get(&t).is_some_and(|n| (151..=1500).contains(n)) {
                    out.push((f.entry, t));
                }
            }
        }
    }
    let step = (out.len() / 512).max(1);
    out.into_iter().step_by(step).take(512).collect()
}

fn hash(bytes: &[u8]) -> String {
    let mut h = DefaultHasher::new();
    h.write(bytes);
    format!("{:016x} {}", h.finish(), bytes.len())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let option = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let only = option("--only");
    let threads: usize = option("--threads").map_or(1, |n| n.parse().unwrap());
    let mut names: Vec<String> = std::fs::read_dir(&args[1])
        .unwrap()
        .filter_map(|e| {
            e.unwrap()
                .file_name()
                .into_string()
                .unwrap()
                .strip_suffix(".pe")
                .map(str::to_string)
        })
        .filter(|n| only.as_ref().is_none_or(|p| n.starts_with(p.as_str())))
        .collect();
    names.sort_by_key(|n| {
        std::cmp::Reverse(
            std::fs::metadata(format!("{}/{n}.pe", args[1]))
                .unwrap()
                .len(),
        )
    });
    let next = AtomicUsize::new(0);
    let got = Mutex::new(BTreeMap::new());
    let dir = &args[1];
    std::thread::scope(|s| {
        for _ in 0..(12 / threads).clamp(1, 6) {
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, || loop {
                    let Some(name) = names.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let pe =
                        PeFile::parse(std::fs::read(format!("{dir}/{name}.pe")).unwrap()).unwrap();
                    let mut cfg =
                        config(&std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap());
                    cfg.keep_ir = true;
                    let threads = NativeThreads(threads);
                    let t = translate::translate_pe_on(&threads, &pe, &cfg, &[], None).unwrap();
                    got.lock().unwrap().insert(name.clone(), hash(&t.wasm));
                    cfg.inline_profile = edges(&t.ir);
                    drop(t);
                    cfg.keep_ir = false;
                    let t = translate::translate_pe_on(&threads, &pe, &cfg, &[], None).unwrap();
                    got.lock()
                        .unwrap()
                        .insert(format!("{name}+edges"), hash(&t.wasm));
                })
                .unwrap();
        }
    });
    let got = got.into_inner().unwrap();
    let text: String = got.iter().map(|(k, v)| format!("{k} {v}\n")).collect();
    if args.iter().any(|a| a == "--write") {
        std::fs::write(&args[2], &text).unwrap();
        println!("wrote {} rows", got.len());
        return;
    }
    let golden: BTreeMap<String, String> = std::fs::read_to_string(&args[2])
        .unwrap()
        .lines()
        .filter_map(|l| {
            l.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
        })
        .collect();
    let bad: Vec<_> = got
        .iter()
        .filter(|(k, v)| golden.get(*k) != Some(*v))
        .collect();
    for (k, v) in &bad {
        println!("DIFFERS {k}: {v} expected {:?}", golden.get(*k));
    }
    println!(
        "{}: {} rows, {} differ",
        if bad.is_empty() {
            "CHECK-OK"
        } else {
            "CHECK-FAILED"
        },
        got.len(),
        bad.len()
    );
    std::process::exit(!bad.is_empty() as i32);
}
