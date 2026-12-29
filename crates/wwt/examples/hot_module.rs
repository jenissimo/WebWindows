//! One module of the hot functions of several images: `hot_module <list> <out.wasm> <guest MB> [threads]`.
//! The list has lines `image <base> <file>`, `seed <va>`, `hot <va>`,
//! `near <va>` (the function around it) and `pair <return address> <target>`.
use wwt::parallel::NativeThreads;
use wwt::{pe::PeFile, translate, Config};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
    let mb: u32 = args[3].parse().unwrap();
    let threads = args.get(4).map_or(1, |s| s.parse().unwrap());
    let (mut images, mut seeds, mut hot) = (vec![], vec![], vec![]);
    let (mut near, mut pairs) = (vec![], vec![]);
    for line in std::fs::read_to_string(&args[1]).unwrap().lines() {
        match line.splitn(3, ' ').collect::<Vec<_>>()[..] {
            ["image", base, file] => {
                let mut pe = PeFile::parse(std::fs::read(file).unwrap()).unwrap();
                pe.rebase(hex(base)).unwrap();
                images.push(pe);
            }
            ["seed", va] => seeds.push(hex(va)),
            ["hot", va] => hot.push(hex(va)),
            ["near", va] => near.push(hex(va)),
            ["pair", ret, to] => pairs.push((hex(ret), hex(to))),
            _ => panic!("{line}"),
        }
    }
    let mut cfg = Config::default();
    cfg.codegen.mem_traps = true;
    cfg.lift.smc_checks = false;
    cfg.codegen.smc_checks = false;
    cfg.codegen.guest_limit = Some(mb << 20);
    cfg.lift.rep_fill_limit = cfg.codegen.guest_limit;
    cfg.lift.port_out32 = true;
    cfg.usual_targets = pairs;
    let cfg = cfg.with_atomics(std::env::var("ATOMICS").is_ok());
    let start = std::time::Instant::now();
    let threads = NativeThreads(threads);
    let t = translate::translate_hot_on(&threads, &images, &seeds, &hot, &near, &cfg).unwrap();
    println!(
        "{:.1} s, {} functions, {} listed, {} bytes",
        start.elapsed().as_secs_f64(),
        t.entries.len(),
        hot.len(),
        t.wasm.len()
    );
    std::fs::write(&args[2], &t.wasm).unwrap();
}