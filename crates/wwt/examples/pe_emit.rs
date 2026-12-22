//! Times code generation alone: `pe_emit <fixture.pe> [rounds] [guest MB]`.
use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};
use std::time::Instant;
use wwt::codegen::{ModuleGen, Part, Scratch};
use wwt::{pe::PeFile, translate, Config};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rounds: usize = args.get(2).map_or(5, |s| s.parse().unwrap());
    let mb: u32 = args.get(3).map_or(1536, |s| s.parse().unwrap());
    let mut cfg = Config::default();
    cfg.codegen.mem_traps = true;
    cfg.lift.smc_checks = false;
    cfg.codegen.smc_checks = false;
    cfg.codegen.guest_limit = Some(mb << 20);
    cfg.lift.rep_fill_limit = cfg.codegen.guest_limit;
    let pe = PeFile::parse(std::fs::read(&args[1]).unwrap()).unwrap();
    let t = translate::translate_pe(&pe, &cfg, &[]).unwrap();
    let image = pe.image().unwrap();
    let names: HashMap<u64, String> = pe.code_names().into_iter().collect();
    println!(
        "{} functions, {} blocks, {} instructions",
        t.ir.len(),
        t.ir.iter().map(|f| f.blocks.len()).sum::<usize>(),
        t.ir.iter()
            .flat_map(|f| &f.blocks)
            .map(|b| b.insts.len())
            .sum::<usize>()
    );
    let mut ms: Vec<f64> = vec![];
    let entries: Vec<u64> = t.ir.iter().map(|f| f.entry).collect();
    let mut scratch = Scratch::default();
    for _ in 0..rounds {
        let funcs = t.ir.clone();
        let start = Instant::now();
        let gen = ModuleGen::new(&cfg.codegen, &funcs)
            .with_names(&names)
            .with_code(&image);
        let mut code = gen.begin(entries.len());
        let parts = funcs.into_iter().map(|f| {
            let mut part = Part::default();
            gen.generate(Cow::Owned(f), &mut scratch, &mut part);
            part
        });
        code.append(parts.collect());
        let wasm = gen.finish(&entries, "{}", code);
        ms.push(start.elapsed().as_secs_f64() * 1e3);
        let mut hash = DefaultHasher::new();
        hash.write(&wasm);
        println!(
            "{:.0} ms, {} bytes, hash {:016x}",
            ms.last().unwrap(),
            wasm.len(),
            hash.finish()
        );
    }
    ms.sort_by(f64::total_cmp);
    println!("min {:.0} median {:.0} ms", ms[0], ms[ms.len() / 2]);
}
