//! How the compile time of a function grows with its length, for code of
//! one shape: `long_code <shape> <x86 instructions> [stack KiB]`. Packed
//! files make the translator read data as such code, up to millions of
//! instructions in one block: twice the length should take twice the time.
use std::borrow::Cow;
use std::time::Instant;
use wwt::codegen::{ModuleGen, Scratch};
use wwt::discover::FlatCode;
use wwt::ir::Function;
use wwt::{opt, translate, Config};

const BASE: u64 = 0x401000;

type Pass = (&'static str, fn(&mut Function));

/// About `n` instructions, and a return.
fn code(shape: &str, n: usize) -> Vec<u8> {
    let repeat = |count: usize, unit: &dyn Fn(u32) -> Vec<u8>| -> Vec<u8> {
        (0..count as u32).flat_map(unit).collect()
    };
    let with = |head: &[u8], imm: u32| [head, &imm.to_le_bytes()].concat();
    let mut code = match shape {
        // add [eax], al
        "zeros" => vec![0; 2 * n],
        // push eax
        "push" => vec![0x50; n],
        // mov eax, [ebx + 4 * k]
        "loads" => repeat(n, &|k| with(&[0x8b, 0x83], 4 * k)),
        // mov [ebx + 4 * k], eax
        "stores" => repeat(n, &|k| with(&[0x89, 0x83], 4 * k)),
        // mov eax, [eax]; mov [eax + ebx], ecx
        "follow" => repeat(n / 2, &|_| vec![0x8b, 0x00, 0x89, 0x0c, 0x18]),
        // add [ebx + 4 * k], eax; imul ecx, eax; adc edx, ecx
        "mixed" => repeat(n / 3, &|k| {
            [
                with(&[0x01, 0x83], 4 * k),
                vec![0x0f, 0xaf, 0xc8, 0x11, 0xca],
            ]
            .concat()
        }),
        // add eax, ebx; xor eax, ecx
        "chain" => repeat(n / 2, &|_| vec![0x01, 0xd8, 0x31, 0xc8]),
        // add eax, k; xor eax, !k: one expression as deep as the code is long
        "deep" => repeat(n / 2, &|k| {
            [with(&[0x05], k + 1), with(&[0x35], !k)].concat()
        }),
        // fadd st(0), st(1)
        "x87" => repeat(n, &|_| vec![0xd8, 0xc1]),
        // fldcw [ebx]; fadd st(0), st(1), twice
        "control" => repeat(n / 3, &|_| vec![0xd9, 0x2b, 0xd8, 0xc1, 0xd8, 0xc1]),
        // l: dec eax; jnz l
        "loops" => repeat(n / 2, &|_| vec![0x48, 0x75, 0xfd]),
        // dec eax; jz to the return
        "exits" => repeat(n / 2, &|k| {
            with(&[0x48, 0x0f, 0x84], 7 * ((n / 2) as u32 - 1 - k))
        }),
        _ => panic!("no shape {shape}"),
    };
    code.push(0xc3);
    code
}

fn run(shape: &str, n: usize) {
    let ms = |since: Instant| since.elapsed().as_secs_f64() * 1e3;
    let mut cfg = Config {
        keep_ir: true,
        ..Config::default()
    };
    cfg.codegen.mem_traps = true;
    cfg.lift.smc_checks = false;
    cfg.codegen.smc_checks = false;
    cfg.codegen.guest_limit = Some(1536 << 20);
    cfg.lift.rep_fill_limit = cfg.codegen.guest_limit;
    let src = FlatCode {
        base: BASE,
        bytes: code(shape, n),
    };
    let translate = |cfg: &Config| {
        let start = Instant::now();
        let t = translate::translate_region_with_known(&src, &[BASE], &[], cfg).unwrap();
        (t.ir, ms(start))
    };
    let (funcs, all) = translate(&cfg);
    let blocks = funcs.iter().map(|f| f.blocks.len()).sum::<usize>();
    let gen = ModuleGen::new(&cfg.codegen, &funcs);
    let mut scratch = Scratch::default();
    let start = Instant::now();
    for f in &funcs {
        gen.function_code(Cow::Borrowed(f), &mut scratch);
    }
    println!(
        "{shape} {n}: {} functions, {blocks} blocks; translation {all:.0} ms, code generation {:.0} ms",
        funcs.len(),
        ms(start)
    );
    cfg.opt_level = 0;
    let (mut funcs, _) = translate(&cfg);
    let passes: [Pass; 8] = [
        ("simplify", opt::simplify),
        ("forward_x87", opt::forward_x87),
        ("coalesce_x87_masks", |f| {
            opt::coalesce_x87_masks(f);
        }),
        ("propagate_state_copies", opt::propagate_state_copies),
        ("forward_memory", |f| {
            opt::forward_memory(f);
        }),
        ("dce", |f| {
            opt::dce(f);
        }),
        ("demanded_bits", opt::demanded_bits),
        ("narrow", opt::narrow),
    ];
    for (name, pass) in passes {
        let start = Instant::now();
        funcs.iter_mut().for_each(pass);
        println!("  {name} {:.0} ms", ms(start));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n = args[2].parse().unwrap();
    let stack: usize = args.get(3).map_or(64 << 10, |s| s.parse().unwrap());
    std::thread::Builder::new()
        .stack_size(stack << 10)
        .spawn(move || run(&args[1], n))
        .unwrap()
        .join()
        .unwrap();
}
