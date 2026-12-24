//! Times the phases of a whole-PE translation: `pe_time <fixture.pe> [guest MB] [threads]`.
//! With a number of threads, times only the phases, on that many.
use std::time::Instant;
use wwt::parallel::NativeThreads;
use wwt::{ir::Function, opt, pe::PeFile, translate, Config};

fn size(f: &Function) -> usize {
    f.blocks.iter().map(|b| b.insts.len() + 1).sum()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let mb: u32 = args.get(2).map_or(1536, |s| s.parse().unwrap());
    let mut cfg = Config::default();
    cfg.codegen.mem_traps = true;
    cfg.lift.smc_checks = false;
    cfg.codegen.smc_checks = false;
    cfg.codegen.guest_limit = Some(mb << 20);
    cfg.lift.rep_fill_limit = cfg.codegen.guest_limit;
    let pe = PeFile::parse(data).unwrap();
    let t0 = Instant::now();
    let mut last = u32::MAX;
    let mut marks: Vec<(u32, f64)> = vec![];
    let mut cb = |p: translate::PePhase, _: usize, _: usize| {
        let p = p as u32;
        if p != last {
            marks.push((p, t0.elapsed().as_secs_f64()));
            last = p;
        }
    };
    let threads = args.get(3).map(|s| s.parse().unwrap());
    let t = translate::translate_pe_on(
        &NativeThreads(threads.unwrap_or(1)),
        &pe,
        &cfg,
        &[],
        Some(&mut cb),
    )
    .unwrap();
    let end = t0.elapsed().as_secs_f64();
    for (p, at) in &marks {
        println!(
            "{:<9} starts {at:.2}s",
            ["discover", "lift", "optimize", "emit", "inline"][*p as usize]
        );
    }
    println!(
        "total {end:.2}s, {} functions, {} return without flags, {} wasm bytes",
        t.entries.len(),
        t.report.flag_free_returns,
        t.wasm.len()
    );
    drop(t);
    if threads.is_some() {
        return;
    }

    cfg.inline = false;
    cfg.keep_ir = true;
    let mut funcs = translate::translate_pe_with_progress(&pe, &cfg, &[], None)
        .unwrap()
        .ir;
    let before: Vec<usize> = funcs.iter().map(size).collect();
    let t0 = Instant::now();
    let changed = wwt::inline::inline_calls(&mut funcs);
    println!(
        "inline_calls itself {:.2}s, {} functions changed",
        t0.elapsed().as_secs_f64(),
        changed.len()
    );
    let mut rows: Vec<(f64, usize, usize, usize, usize, usize)> = vec![];
    let mut passes: std::collections::BTreeMap<&str, f64> = Default::default();
    for i in changed {
        let f = &mut funcs[i];
        let grown = size(f);
        let (blocks, vregs) = (f.blocks.len(), f.vtypes.len());
        let t = Instant::now();
        let mut pass = |name: &'static str, f: &mut Function, run: &dyn Fn(&mut Function)| {
            let t = Instant::now();
            run(f);
            *passes.entry(name).or_default() += t.elapsed().as_secs_f64();
        };
        pass("lower_flags", f, &|f| opt::lower_flags(f));
        pass("simplify", f, &|f| opt::simplify(f));
        pass("forward_x87", f, &|f| opt::forward_x87(f));
        pass("dce", f, &|f| {
            opt::dce(f);
        });
        pass("simplify", f, &|f| opt::simplify(f));
        pass("propagate_state_copies", f, &|f| {
            opt::propagate_state_copies(f)
        });
        pass("fold_address_offsets", f, &|f| opt::fold_address_offsets(f));
        pass("narrow", f, &|f| opt::narrow(f));
        pass("dce", f, &|f| {
            opt::dce(f);
        });
        rows.push((
            t.elapsed().as_secs_f64(),
            before[i],
            grown,
            blocks,
            vregs,
            f.entry as usize,
        ));
    }
    let sum: f64 = rows.iter().map(|r| r.0).sum();
    println!(
        "re-optimize {sum:.2}s over {} functions; IR before {} grown {}",
        rows.len(),
        rows.iter().map(|r| r.1).sum::<usize>(),
        rows.iter().map(|r| r.2).sum::<usize>()
    );
    for (n, s) in &passes {
        println!("  {n:<24}{s:.2}s");
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut acc = 0.0;
    for (k, r) in rows.iter().enumerate() {
        acc += r.0;
        if k < 12 {
            println!(
                "  {:#x} {:.0} ms: insts {} -> {}, blocks {}, vregs {}",
                r.5,
                r.0 * 1e3,
                r.1,
                r.2,
                r.3,
                r.4
            );
        }
        if [10, 100, 1000, 5000, 10000].contains(&(k + 1)) {
            println!("  top {}: {:.0}%", k + 1, acc / sum * 100.0);
        }
    }
}
