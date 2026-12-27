//! `Config::by_function` changes how a module is translated, not the result,
//! on any number of threads.

use std::path::Path;

use wwt::codegen::Protected;
use wwt::discover::{Discovery, FlatCode, SeedKind};
use wwt::parallel::NativeThreads;
use wwt::pe::PeFile;
use wwt::translate::{image_meta, translate_discovered_on, Config, ImageMeta, Translation};

const FUNCTIONS: u32 = 160;
/// Between two functions' entries.
const ROOM: u32 = 0x400;

struct Random(u32);

impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % n
    }
}

/// Functions that call and leave for each other in every way, some with
/// calls that turn out never to be reached. One in `reads` calls may have
/// the callee's flags read after it. `unknown`: also those of functions that
/// are not known, after which all have to return with their flags.
fn code(slots: u32, reads: u32, unknown: bool, random: &mut Random) -> Vec<u8> {
    let mut code = vec![0xcc; (FUNCTIONS * ROOM) as usize];
    for i in 0..FUNCTIONS {
        let start = (i * ROOM) as usize;
        let mut f: Vec<u8> = vec![];
        if i % 16 == 0 {
            // jmp [slot]
            f.extend([0xff, 0x25]);
            f.extend((slots + 4 * (i / 16)).to_le_bytes());
            code[start..start + f.len()].copy_from_slice(&f);
            continue;
        }
        let to = |f: &Vec<u8>, opcode: u8, target: u32| {
            let next = i * ROOM + f.len() as u32 + 5;
            let mut bytes = vec![opcode];
            bytes.extend((target * ROOM).wrapping_sub(next).to_le_bytes());
            bytes
        };
        let steps = [4, 12, 60, 110][random.below(4) as usize];
        for _ in 0..steps {
            // Most calls are of a few functions, so that some have many call
            // sites and some just about too many.
            let near = random.below(FUNCTIONS);
            let callee = [near, near % 40][random.below(2) as usize];
            let step = random.below(16);
            match step {
                0 => f.extend(to(&f, 0xe8, callee)),
                1 => {
                    // xor eax, eax; jz over; call; over:
                    f.extend([0x31, 0xc0, 0x74, 0x05]);
                    f.extend(to(&f, 0xe8, callee));
                }
                2 => f.extend([0xff, 0xd2]), // call edx
                3 => {
                    // call [slot]
                    f.extend([0xff, 0x15]);
                    f.extend((slots + 4 * random.below(12)).to_le_bytes());
                }
                4 => f.extend([0x72, 0x01, 0x41]), // jc over; inc ecx
                5 => f.extend([0x83, 0xd0, random.below(9) as u8]), // adc eax, n
                6 => f.extend([0x39, 0xc8, 0x75, 0x02, 0x01, 0xd8]), // cmp; jne; add
                7 => f.extend([0x0f, 0x92, 0xc1]), // setc cl
                8 => f.extend([0x8b, 0x44, 0x24, 0x04]), // mov eax, [esp + 4]
                9 => f.extend([0x89, 0x4c, 0x24, 0xfc]), // mov [esp - 4], ecx
                10 if random.below(4) == 0 => f.extend([0x72, 0x01, 0xc3]), // jc over; ret
                n => f.extend([0x83, 0xc0 + n as u8 % 4, random.below(99) as u8]), // add r, n
            }
            let read = random.below(reads) == 0 && (step != 2 || unknown);
            if step < 4 && !read {
                f.extend([0x83, 0xc1, 1]); // add ecx, 1
            }
        }
        match random.below(6) {
            0 => f.extend(to(&f, 0xe9, random.below(FUNCTIONS))),
            1 if unknown => f.extend([0xff, 0xe2]), // jmp edx
            _ => f.push(0xc3),
        }
        assert!(f.len() <= ROOM as usize);
        code[start..start + f.len()].copy_from_slice(&f);
    }
    code
}

fn image() -> ImageMeta {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/hello.exe");
    image_meta(&PeFile::parse(std::fs::read(path).unwrap()).unwrap())
}

fn translate(
    threads: usize,
    src: &FlatCode,
    cfg: &Config,
    meta: Option<&ImageMeta>,
    random: &mut Random,
) -> Translation {
    let mut d = Discovery::new();
    for i in 0..FUNCTIONS {
        let kinds = [SeedKind::Entry, SeedKind::Call, SeedKind::Profile];
        let kind = kinds[random.below(3) as usize];
        d.add_function_seed(src.base + (i * ROOM) as u64, kind);
    }
    d.explore(src);
    let (threads, names, tried) = (
        NativeThreads(threads),
        Default::default(),
        Default::default(),
    );
    translate_discovered_on(&threads, src, &mut d, cfg, meta, &names, &tried, None).unwrap()
}

fn compare(cfg: &Config, meta: Option<&ImageMeta>, seed: u32) {
    let base = image().image_base as u32 + 0x1000;
    let mut random = Random(seed);
    let (reads, unknown) = ([2, 60, 2000][seed as usize % 3], seed.is_multiple_of(2));
    let src = FlatCode {
        base: base as u64,
        bytes: code(base + 0x100000, reads, unknown, &mut random),
    };
    let [whole, others @ ..] = [(false, 1), (true, 1), (true, 3)].map(|(by_function, threads)| {
        let cfg = Config {
            by_function,
            ..cfg.clone()
        };
        translate(threads, &src, &cfg, meta, &mut Random(seed))
    });
    let ir = |t: &Translation| t.ir.iter().map(|f| f.to_string()).collect::<Vec<_>>();
    for other in others {
        assert_eq!(whole.entries, other.entries, "seed {seed}");
        let [expected, report] = [&whole, &other].map(|t| format!("{:?}", t.report));
        assert_eq!(expected, report, "seed {seed}");
        assert!(whole.wasm == other.wasm, "seed {seed}: the code differs");
        assert!(ir(&whole) == ir(&other), "seed {seed}: the IR differs");
    }
}

fn whole_image() -> Config {
    let mut cfg = Config {
        prove_flags_abi: true,
        ..Config::default()
    };
    cfg.lift.define_all_flags = true;
    cfg
}

#[test]
fn of_a_program() {
    for seed in 1..=6 {
        compare(&whole_image(), Some(&image()), seed);
    }
}

#[test]
fn of_a_dll() {
    let mut meta = image();
    meta.is_dll = true;
    for seed in 11..=17 {
        meta.has_relocations = seed != 17;
        compare(&whole_image(), Some(&meta), seed);
    }
}

#[test]
fn of_a_program_with_a_profile() {
    let base = image().image_base + 0x1000;
    for seed in 21..=26 {
        let mut random = Random(seed);
        let mut entry = |_| base + (random.below(40) * ROOM) as u64;
        let mut cfg = whole_image();
        cfg.inline_profile = (0..300).map(|i| (entry(i), entry(i))).collect();
        let everywhere = base..base + (FUNCTIONS * ROOM) as u64;
        cfg.usual_targets = everywhere.map(|ret| (ret, entry(0))).collect();
        compare(&cfg, Some(&image()), seed);
    }
}

#[test]
fn of_code_without_an_image() {
    compare(&Config::default(), None, 31);
    compare(&Config::fast(), None, 32);
    let not_inlined = Config {
        inline: false,
        keep_ir: true,
        ..Config::default()
    };
    compare(&not_inlined, None, 33);
}

#[test]
fn of_protected_code() {
    let protected = Protected {
        mmio: true,
        flat: false,
    };
    let fast = Config::fast().with_protected(protected);
    compare(&fast, None, 51);
    let linked = whole_image().with_protected(protected);
    compare(&linked, Some(&image()), 52);
    let page_local = Config {
        page_local: true,
        ..linked
    };
    compare(&page_local, Some(&image()), 53);
}

#[test]
fn of_functions_split_for_their_size() {
    let mut cfg = whole_image();
    cfg.lift.max_blocks = 7;
    cfg.keep_ir = true;
    for seed in 41..=43 {
        compare(&cfg, Some(&image()), seed);
    }
}
