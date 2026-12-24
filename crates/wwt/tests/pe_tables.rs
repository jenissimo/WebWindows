//! What the data of a PE file says about its code.

use std::path::Path;

use wwt::discover::Discovery;
use wwt::ir::{BlockId, Function, Term};
use wwt::lift::lift_function;
use wwt::pe::PeFile;
use wwt::translate::{discover_pe, Config};

/// Offsets in the file and RVAs of the sections used here.
const TEXT: usize = 0x400;
const TEXT_RVA: u32 = 0x1000;
const DATA: usize = 0xc00;
const DATA_RVA: u32 = 0x3000;

/// A program without relocations, whose data is searched for pointers to
/// code. It has these bytes at these RVAs, in code that is all `inc eax` or in
/// data that is all zeros and may be written, and this load configuration.
fn program(base: u32, load_config: u32, contents: &[(u32, &[u8])]) -> PeFile {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/hello.exe");
    let mut file = std::fs::read(path).unwrap();
    let header = u32::from_le_bytes(file[0x3c..0x40].try_into().unwrap()) as usize;
    let mut put = |at: usize, value: u32| {
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };
    // Relocations stripped.
    put(header + 20, 0x0307_00e0);
    let optional = header + 24;
    put(optional + 28, base);
    put(optional + 96 + 10 * 8, load_config);
    put(optional + 96 + 10 * 8 + 4, 0x40);
    // The characteristics of the third section.
    put(optional + 0xe0 + 2 * 40 + 36, 0xc000_0040);
    file[DATA..DATA + 0x200].fill(0);
    file[TEXT..TEXT + 0x600].fill(0x40);
    for &(rva, bytes) in contents {
        let at = match rva {
            DATA_RVA.. => DATA + (rva - DATA_RVA) as usize,
            _ => TEXT + (rva - TEXT_RVA) as usize,
        };
        file[at..at + bytes.len()].copy_from_slice(bytes);
    }
    let pe = PeFile::parse(file).unwrap();
    assert!(pe.relocations.is_none());
    pe
}

fn discover(pe: &PeFile) -> Discovery {
    discover_pe(pe, &pe.image().unwrap(), &[], &Config::default())
}

/// The handlers of a `/SAFESEH` table are RVAs, which look like pointers too
/// when the image is mapped lower than it is large.
#[test]
fn a_table_of_exception_handlers_is_not_one_of_pointers() {
    const BASE: u32 = 0x100;
    const HANDLER: u32 = 0x1200;
    const POINTER: u32 = 0x1480;
    let pe = program(
        BASE,
        DATA_RVA,
        &[
            (HANDLER - 1, &[0xc3]),
            (POINTER - 1, &[0xc3]),
            (DATA_RVA, &0x48u32.to_le_bytes()),
            (DATA_RVA + 0x40, &(BASE + DATA_RVA + 0x48).to_le_bytes()),
            (DATA_RVA + 0x44, &1u32.to_le_bytes()),
            (DATA_RVA + 0x48, &HANDLER.to_le_bytes()),
            (DATA_RVA + 0x4c, &(BASE + POINTER).to_le_bytes()),
        ],
    );
    let d = discover(&pe);
    let known = |va: u32| d.functions.contains(&(va as u64));
    assert!(known(BASE + POINTER));
    assert!(!known(HANDLER));
}

#[test]
fn data_that_looks_like_a_pointer_is_not_one() {
    const BASE: u32 = 0x42_3000;
    // mov eax, 0x40404040; ret
    const FUNCTION: u32 = 0x1200;
    const TEXT_LIKE: &[u8] = b"0AB\0";
    let text = u32::from_le_bytes(TEXT_LIKE.try_into().unwrap());
    assert!((BASE + TEXT_RVA..BASE + TEXT_RVA + 0x400).contains(&text));
    let pe = program(
        BASE,
        0,
        &[
            (FUNCTION, &[0xb8, 0x40, 0x40, 0x40, 0x40, 0xc3]),
            (DATA_RVA + 0x40, TEXT_LIKE),
            (DATA_RVA + 0x44, &(BASE + FUNCTION + 2).to_le_bytes()),
            (DATA_RVA + 0x48, &(BASE + FUNCTION).to_le_bytes()),
        ],
    );
    let d = discover(&pe);
    let known = |va: u32| d.functions.contains(&(va as u64));
    assert!(known(BASE + FUNCTION));
    assert!(!known(BASE + FUNCTION + 2));
    assert!(!known(text));
}

/// Some compilers keep jump tables in data the program may write.
#[test]
fn a_jump_table_that_may_be_written_is_checked() {
    const BASE: u32 = 0x40_0000;
    const FUNCTION: u32 = 0x1200;
    const TABLE: u32 = DATA_RVA + 0x60;
    const CASES: [u32; 3] = [0x1210, 0x1218, 0x1210];
    let table: Vec<u8> = CASES
        .iter()
        .flat_map(|case| (BASE + case).to_le_bytes())
        .collect();
    // cmp eax, 2; ja over the cases; jmp [eax * 4 + TABLE]
    let mut code = vec![0x83, 0xf8, 0x02, 0x77, 0x1b, 0xff, 0x24, 0x85];
    code.extend((BASE + TABLE).to_le_bytes());
    // Each case follows a return.
    let mut cases = [0x40; 17];
    (cases[0], cases[8], cases[16]) = (0xc3, 0xc3, 0xc3);
    let pe = program(
        BASE,
        0,
        &[
            (FUNCTION - 1, &[0xc3]),
            (FUNCTION, &code),
            (CASES[0] - 1, &cases),
            (0x1220, &[0xc3]),
            (TABLE, &table),
            (DATA_RVA + 0x40, &(BASE + FUNCTION).to_le_bytes()),
        ],
    );
    let d = discover(&pe);
    let functions: Vec<u64> = d.functions.iter().collect();
    assert!(functions.contains(&((BASE + FUNCTION) as u64)));
    for case in CASES {
        assert!(!functions.contains(&((BASE + case) as u64)));
    }
    let table = d.jump_tables.values().next().unwrap();
    assert!(table.writable);
    assert_eq!(table.targets, CASES.map(|case| (BASE + case) as u64));

    let image = pe.image().unwrap();
    let entry = (BASE + FUNCTION) as u64;
    let f = lift_function(&image, &d, entry, &Config::default().lift).func;
    let targets = f.blocks.iter().find_map(|b| match &b.term {
        Term::Switch { targets, .. } => Some(targets.clone()),
        _ => None,
    });
    let term = |f: &Function, b: BlockId| f.blocks[b as usize].term.clone();
    let targets = targets.unwrap();
    assert_eq!(targets[0], targets[2]);
    for (check, case) in targets.into_iter().zip(CASES) {
        let Term::Branch { t, f: other, .. } = term(&f, check) else {
            panic!("the entry is not checked:\n{f}");
        };
        assert_eq!(f.blocks[t as usize].addr, (BASE + case) as u64);
        assert!(matches!(term(&f, other), Term::JmpInd(..)));
    }
}
