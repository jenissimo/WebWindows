//! Code that leaves a function other than by a call and a return: jumps to
//! another module, and threads that go on in the middle of a function after
//! their WebAssembly frames are gone (a slice that ended, an exception,
//! `longjmp`, code that was written).
//!
//! The machine translates what it has no translation of and remembers the
//! address, as a browser does for the next start. Every program runs once
//! like that and once with those addresses as the profile.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{anyhow, Result};
use wasmtime::{
    Caller, Config as EngineConfig, Engine, Extern, Func, Global, GlobalType, Instance,
    MemoryTypeBuilder, Module, Mutability, Ref, RefType, SharedMemory, Store, Table, TableType,
    Val, ValType,
};
use wwt::abi::{addr, cpu, fault, store_map, CELLS_SECTION};
use wwt::discover::{Discovery, FlatCode, SeedKind};
use wwt::ir::Term;
use wwt::pe::PeFile;
use wwt::translate::{
    image_meta, translate_discovered, translate_region_with_known, ImageMeta, Translation,
};
use wwt::Config;
use wwt_testkit::layout::*;

/// Three images, and code outside them that the program may write.
const A: u32 = 0x0040_1000;
const B: u32 = 0x0041_1000;
const C: u32 = 0x0042_1000;
const WRITABLE: u32 = 0x0050_0000;
const DATA: u32 = 0x0060_0000;
/// The stacks of two threads.
const STACKS: [u32; 2] = [0x0070_0000, 0x0071_0000];
const CPUS: [u32; 2] = [CPU, CPU + 0x8000];

const EAX: u32 = 0;
const ESP: u32 = 4;

/// Second levels of the lookup, one for each page with translations.
const CELLS: u32 = PAGE_TLB + 0x10_0000;
const L2: u32 = CELLS + 0x1000;
const L2_TABLES: u32 = 128;
const SLOTS: u32 = 4096;

/// Machine code with calls and jumps to absolute addresses.
struct Code {
    base: u32,
    bytes: Vec<u8>,
}

impl Code {
    fn at(base: u32) -> Code {
        Code {
            base,
            bytes: vec![],
        }
    }

    fn here(&self) -> u32 {
        self.base + self.bytes.len() as u32
    }

    fn raw(mut self, bytes: &[u8]) -> Code {
        self.bytes.extend(bytes);
        self
    }

    fn word(self, v: u32) -> Code {
        self.raw(&v.to_le_bytes())
    }

    fn relative(self, opcode: &[u8], to: u32) -> Code {
        let code = self.raw(opcode);
        let next = code.here() + 4;
        code.word(to.wrapping_sub(next))
    }

    fn call(self, to: u32) -> Code {
        self.relative(&[0xe8], to)
    }

    fn jmp(self, to: u32) -> Code {
        self.relative(&[0xe9], to)
    }

    fn jnz(self, to: u32) -> Code {
        self.relative(&[0x0f, 0x85], to)
    }

    /// Goes on at `base + offset`.
    fn org(mut self, offset: u32) -> Code {
        assert!(self.bytes.len() <= offset as usize);
        self.bytes.resize(offset as usize, 0xcc);
        self
    }
}

/// What the imports of the modules work with.
struct Host {
    memory: SharedMemory,
    /// The polls after which a slice ends.
    slice: Option<u32>,
    polls: u32,
    /// The poll during which something else writes to `WRITABLE`. The code
    /// that notices loses the CPU.
    write_at: Option<u32>,
    /// Where the thread that lost the CPU goes on.
    resume: u32,
    /// Where an exception goes on, and with which stack pointer.
    handler: Option<(u32, u32)>,
    exceptions: u32,
    /// Times code left because code was written.
    dropped: u32,
}

fn read(m: &SharedMemory, address: u32) -> u32 {
    let cells = &m.data()[address as usize..][..4];
    let bytes: Vec<u8> = cells.iter().map(|b| unsafe { *b.get() }).collect();
    u32::from_le_bytes(bytes.try_into().unwrap())
}

fn write(m: &SharedMemory, address: u32, bytes: &[u8]) {
    let cells = &m.data()[address as usize..][..bytes.len()];
    for (cell, &b) in cells.iter().zip(bytes) {
        unsafe { *cell.get() = b }
    }
}

fn poke(m: &SharedMemory, address: u32, v: u32) {
    write(m, address, &v.to_le_bytes());
}

impl Host {
    /// Forgets the translations of the pages that were written. Returns
    /// whether there were any.
    fn look_at_writes(&mut self, cpu_ptr: u32) -> bool {
        let m = &self.memory;
        let pages = |first: u32, end: u32| first..end.max(first);
        let noted = pages(
            read(m, cpu_ptr + cpu::SMC_FIRST_PAGE),
            read(m, cpu_ptr + cpu::SMC_END_PAGE),
        );
        let byte = |page: u32| read(m, STORE_MAP + page) as u8;
        let marked = (A >> 12..DATA >> 12).filter(|&p| byte(p) & store_map::WRITTEN != 0);
        let written: BTreeSet<u32> = noted.chain(marked).collect();
        for &page in &written {
            poke(m, L1 + page * 4, ZERO_L2);
            let kept = byte(page) & !(store_map::WRITTEN | store_map::CODE);
            write(m, STORE_MAP + page, &[kept]);
        }
        for field in [cpu::SMC_FIRST_PAGE, cpu::SMC_END_PAGE, cpu::SMC_WRITTEN] {
            poke(m, cpu_ptr + field, 0);
        }
        self.dropped += !written.is_empty() as u32;
        !written.is_empty()
    }
}

struct Machine {
    engine: Engine,
    memory: SharedMemory,
    store: Store<Host>,
    table: Table,
    slots: u32,
    /// The targets of the modules' cells, which follow one another.
    cells: Vec<u32>,
    tables: u32,
    /// The entries of all translations, and the code outside the images.
    known: BTreeSet<u64>,
    code: Vec<(FlatCode, Config)>,
    /// Addresses that had no translation.
    missed: Vec<u32>,
    /// Times the dispatcher called a function.
    entered: u32,
    images: Vec<Translation>,
}

/// An image to translate before the program starts.
struct Image {
    code: Code,
    functions: Vec<u32>,
}

fn meta() -> ImageMeta {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/hello.exe");
    image_meta(&PeFile::parse(std::fs::read(path).unwrap()).unwrap())
}

/// For the images, before the program starts and at run time.
fn image_config(whole: bool, parallel: bool) -> Config {
    let cfg = if whole {
        Config::default()
    } else {
        Config::fast()
    };
    let mut cfg = cfg.with_atomics(parallel);
    (cfg.prove_flags_abi, cfg.keep_ir) = (whole, whole);
    cfg.lift.define_all_flags = whole;
    (cfg.lift.smc_checks, cfg.codegen.smc_checks) = (true, true);
    (cfg.lift.smc_record, cfg.codegen.smc_record) = (true, true);
    cfg.codegen.record_calls = true;
    cfg
}

/// For code translated at run time, which the program may write.
fn writable_config(parallel: bool) -> Config {
    let mut cfg = Config::fast().with_atomics(parallel);
    (cfg.lift.smc_checks, cfg.codegen.smc_checks) = (true, true);
    (cfg.lift.smc_deopt, cfg.codegen.smc_deopt) = (true, true);
    cfg
}

impl Machine {
    fn new(images: &[Image], writable: Option<Code>, profile: &[u32], parallel: bool) -> Machine {
        Machine::with_usual_targets(images, writable, profile, &[], parallel)
    }

    fn with_usual_targets(
        images: &[Image],
        writable: Option<Code>,
        profile: &[u32],
        usual_targets: &[(u32, u32)],
        parallel: bool,
    ) -> Machine {
        let mut engine = EngineConfig::new();
        engine.wasm_threads(true).wasm_tail_call(true);
        engine.wasm_simd(true).wasm_bulk_memory(true);
        let engine = Engine::new(&engine).unwrap();
        let pages = (L2 + L2_TABLES * 0x4000).div_ceil(65536) as u64;
        let ty = MemoryTypeBuilder::new()
            .min(pages)
            .max(Some(pages))
            .shared(true)
            .build()
            .unwrap();
        let memory = SharedMemory::new(&engine, ty).unwrap();
        let host = Host {
            memory: memory.clone(),
            slice: None,
            polls: 0,
            write_at: None,
            resume: 0,
            handler: None,
            exceptions: 0,
            dropped: 0,
        };
        let mut store = Store::new(&engine, host);
        let ty = TableType::new(RefType::FUNCREF, SLOTS, None);
        let table = Table::new(&mut store, ty, Ref::Func(None)).unwrap();
        // The dispatcher below translates what the lookup does not know.
        let m = memory.clone();
        let miss = Func::wrap(&mut store, move |cpu_ptr: i32| -> i32 {
            read(&m, cpu_ptr as u32 + cpu::EIP) as i32
        });
        table.set(&mut store, 0, Ref::Func(Some(miss))).unwrap();
        for page in 0..1u32 << 20 {
            poke(&memory, L1 + page * 4, ZERO_L2);
        }
        for cpu_ptr in CPUS {
            poke(&memory, cpu_ptr + cpu::PREEMPT_AT, u32::MAX);
            poke(&memory, cpu_ptr + cpu::EFLAGS_SYS, 0x200);
        }
        let mut machine = Machine {
            engine,
            memory,
            store,
            table,
            slots: 1,
            cells: vec![],
            tables: 0,
            known: BTreeSet::new(),
            code: vec![],
            missed: vec![],
            entered: 0,
            images: vec![],
        };
        let mut cfg = image_config(true, parallel);
        let wide = |&(ret, to): &(u32, u32)| (ret as u64, to as u64);
        cfg.usual_targets = usual_targets.iter().map(wide).collect();
        for Image { code, functions } in images {
            let src = FlatCode {
                base: code.base as u64,
                bytes: code.bytes.clone(),
            };
            write(&machine.memory, code.base, &code.bytes);
            let mut d = Discovery::new();
            for &f in functions {
                d.add_function_seed(f as u64, SeedKind::Export);
            }
            for &p in profile
                .iter()
                .filter(|&&p| (code.base..code.here()).contains(&p))
            {
                d.add_function_seed(p as u64, SeedKind::Profile);
            }
            d.explore(&src);
            let (names, tried) = (Default::default(), Default::default());
            let translation =
                translate_discovered(&src, &mut d, &cfg, Some(&meta()), &names, &tried).unwrap();
            assert!(translation.report.unsupported.is_empty());
            machine.install(&translation);
            machine.images.push(translation);
            machine.code.push((src, image_config(false, parallel)));
        }
        if let Some(code) = writable {
            write(&machine.memory, code.base, &code.bytes);
            for cpu_ptr in CPUS {
                poke(&machine.memory, cpu_ptr + cpu::CODE_WRITABLE, 1);
            }
            let src = FlatCode {
                base: code.base as u64,
                bytes: code.bytes,
            };
            machine.code.push((src, writable_config(parallel)));
        }
        machine
    }

    fn import(&mut self, name: &str) -> Result<Extern> {
        let store = &mut self.store;
        let mut global = |v: u32| {
            let ty = GlobalType::new(ValType::I32, Mutability::Const);
            Global::new(&mut *store, ty, Val::I32(v as i32))
        };
        Ok(match name {
            "memory" => self.memory.clone().into(),
            "table" => self.table.into(),
            "table_base" => global(self.slots)?.into(),
            "cells" => global(CELLS + self.cells.len() as u32 * 4)?.into(),
            "lookup_l1" => global(L1)?.into(),
            "guest_limit" => global(NATIVE_BASE - 16)?.into(),
            "store_map" => global(STORE_MAP)?.into(),
            // Time stands still, after every deadline a test sets.
            "zero_l2" | "tick" => global(ZERO_L2)?.into(),
            "fault" => Func::wrap(store, on_fault).into(),
            "preempt" => Func::wrap(store, on_preempt).into(),
            "math" => Func::wrap(store, |_: i32, _: f64, _: f64| 0.0).into(),
            "sin" | "cos" => Func::wrap(store, |_: f64| 0.0).into(),
            other => return Err(anyhow!("unexpected import {other}")),
        })
    }

    /// Adds a module and has the lookup find its functions.
    fn install(&mut self, translation: &Translation) {
        let module = Module::new(&self.engine, &translation.wasm).unwrap();
        let names: Vec<String> = module.imports().map(|i| i.name().to_string()).collect();
        let imports: Vec<Extern> = names.iter().map(|n| self.import(n).unwrap()).collect();
        Instance::new(&mut self.store, &module, &imports).unwrap();
        for payload in wasmparser::Parser::new(0).parse_all(&translation.wasm) {
            if let wasmparser::Payload::CustomSection(c) = payload.unwrap() {
                if c.name() == CELLS_SECTION {
                    let targets = c.data().as_chunks().0.iter();
                    self.cells.extend(targets.map(|&t| u32::from_le_bytes(t)));
                }
            }
        }
        for &entry in &translation.entries {
            let (page, slot) = (entry as u32 >> 12, self.slots);
            self.slots += 1;
            assert!(self.slots < SLOTS);
            let mut table = read(&self.memory, L1 + page * 4);
            if table == ZERO_L2 {
                assert!(self.tables < L2_TABLES);
                table = L2 + self.tables * 0x4000;
                self.tables += 1;
                write(&self.memory, table, &[0; 0x4000]);
                poke(&self.memory, L1 + page * 4, table);
            }
            poke(&self.memory, table + (entry as u32 & 0xfff) * 4, slot);
            let map = STORE_MAP + page;
            let byte = read(&self.memory, map) as u8 | store_map::CODE;
            write(&self.memory, map, &[byte]);
            self.known.insert(entry);
        }
        self.fill_cells();
    }

    fn fill_cells(&self) {
        for (i, &target) in self.cells.iter().enumerate() {
            poke(&self.memory, CELLS + i as u32 * 4, self.lookup(target));
        }
    }

    fn lookup(&self, eip: u32) -> u32 {
        let table = read(&self.memory, L1 + (eip >> 12) * 4);
        read(&self.memory, table + (eip & 0xfff) * 4)
    }

    fn translate(&mut self, eip: u32) {
        self.missed.push(eip);
        let known: Vec<u64> = self.known.iter().copied().collect();
        let known: Vec<u64> = known
            .into_iter()
            .filter(|&k| self.lookup(k as u32) != 0)
            .collect();
        let (src, cfg) = self
            .code
            .iter()
            .find(|(src, _)| (src.base..src.base + src.bytes.len() as u64).contains(&(eip as u64)))
            .unwrap_or_else(|| panic!("no code at {eip:#x}"));
        let m = &self.memory;
        let bytes = (0..src.bytes.len() as u32).map(|i| read(m, src.base as u32 + i) as u8);
        let now = FlatCode {
            base: src.base,
            bytes: bytes.collect(),
        };
        let translation = translate_region_with_known(&now, &[eip as u64], &known, cfg).unwrap();
        self.install(&translation);
        assert_ne!(self.lookup(eip), 0, "{eip:#x} is still unknown");
    }

    /// Runs a thread from `eip` until it returns from its first function or
    /// its slice ends, and returns where it went.
    fn run(&mut self, thread: usize, mut eip: u32) -> u32 {
        while eip != addr::STOP && eip != addr::YIELD {
            eip = self.step(thread, eip);
        }
        eip
    }

    /// Runs the thread from `eip` until the dispatcher has to go on.
    fn step(&mut self, thread: usize, eip: u32) -> u32 {
        if self.lookup(eip) == 0 {
            self.translate(eip);
        }
        let slot = self.lookup(eip) as u64;
        let f = self.table.get(&mut self.store, slot);
        let f = *f.unwrap().as_func().flatten().unwrap();
        let f = f.typed::<i32, i32>(&self.store).unwrap();
        poke(&self.memory, CPUS[thread] + cpu::EIP, eip);
        self.entered += 1;
        f.call(&mut self.store, CPUS[thread] as i32).unwrap() as u32
    }

    /// Has the thread call `f(argument)`.
    fn start(&mut self, thread: usize, argument: u32) {
        let esp = STACKS[thread];
        poke(&self.memory, esp, addr::STOP);
        poke(&self.memory, esp + 4, argument);
        poke(&self.memory, CPUS[thread] + cpu::gpr(ESP), esp);
    }

    fn eax(&self, thread: usize) -> u32 {
        read(&self.memory, CPUS[thread] + cpu::gpr(EAX))
    }

    fn returned(&self, thread: usize) -> bool {
        let at = |field| read(&self.memory, CPUS[thread] + field);
        at(cpu::gpr(ESP)) == STACKS[thread] + 4 && at(cpu::CALL_DEPTH) == 0
    }

    /// Runs `f(argument)` to its end.
    fn call(&mut self, f: u32, argument: u32) -> u32 {
        self.start(0, argument);
        assert_eq!(self.run(0, f), addr::STOP);
        assert!(self.returned(0), "the stack or the depth is off");
        self.eax(0)
    }

    /// The addresses for which functions of image `i` leave it.
    fn exits(&self, i: usize) -> BTreeSet<u32> {
        let blocks = self.images[i].ir.iter().flat_map(|f| &f.blocks);
        let exits = blocks.filter_map(|b| match b.term {
            Term::Exit(to) => Some(to as u32),
            _ => None,
        });
        exits.collect()
    }
}

fn on_preempt(mut caller: Caller<'_, Host>, cpu_ptr: i32, eip: i32) -> i32 {
    let host = caller.data_mut();
    host.polls += 1;
    if host.write_at == Some(host.polls) {
        let marks = STORE_MAP + (WRITABLE >> 12);
        let marked = read(&host.memory, marks) as u8 | store_map::WRITTEN;
        write(&host.memory, marks, &[marked]);
        poke(&host.memory, cpu_ptr as u32 + cpu::SMC_WRITTEN, 1);
    }
    match host.slice {
        Some(slice) if host.polls >= slice => {
            (host.polls, host.resume) = (0, eip as u32);
            1
        }
        _ => 0,
    }
}

fn on_fault(
    mut caller: Caller<'_, Host>,
    cpu_ptr: i32,
    code: i32,
    eip: i32,
    _: i32,
) -> Result<i32> {
    let (host, cpu_ptr) = (caller.data_mut(), cpu_ptr as u32);
    if code as u32 == fault::SMC_RESUME {
        let written = host.look_at_writes(cpu_ptr);
        if written && host.write_at.take().is_some() {
            host.resume = eip as u32;
            return Ok(addr::YIELD as i32);
        }
        return Ok(if written { eip } else { 0 });
    }
    let Some((handler, esp)) = host.handler else {
        return Err(anyhow!("fault {code:#x} at {eip:#x}"));
    };
    host.exceptions += 1;
    poke(&host.memory, cpu_ptr + cpu::gpr(ESP), esp);
    Ok(handler as i32)
}

/// Runs `test` with an empty profile, and with the addresses that had no
/// translation then as the profile, for one and for more processors.
fn twice(
    images: impl Fn() -> Vec<Image>,
    writable: impl Fn() -> Option<Code>,
    test: impl Fn(&mut Machine),
) {
    for parallel in [false, true] {
        let mut first = Machine::new(&images(), writable(), &[], parallel);
        test(&mut first);
        let mut second = Machine::new(&images(), writable(), &first.missed, parallel);
        test(&mut second);
        let in_images = |&&eip: &&u32| eip < WRITABLE;
        let missed: Vec<_> = second.missed.iter().filter(in_images).collect();
        assert!(missed.is_empty(), "not in the images: {missed:x?}");
    }
}

const WORK: u32 = A + 0x100;
const TO_LEAF: u32 = A + 0x200;

/// `main(n)` calls `work` in a loop, which calls a function of the other
/// image in a loop, through a jump. All of them loop, so a slice can end in
/// each, with the others' frames below.
fn nested_loops() -> Vec<Image> {
    // push esi; push ebx; xor ebx, ebx; mov esi, [esp+12]
    let main = Code::at(A).raw(&[0x56, 0x53, 0x31, 0xdb, 0x8b, 0x74, 0x24, 0x0c]);
    let again = main.here();
    let main = main
        .raw(&[0x56]) // push esi
        .call(WORK)
        // pop ecx; lea ebx, [ebx+ebx*2]; add ebx, eax; dec esi
        .raw(&[0x59, 0x8d, 0x1c, 0x5b, 0x01, 0xc3, 0x4e])
        .jnz(again)
        .raw(&[0x89, 0xd8, 0x5b, 0x5e, 0xc3]) // mov eax, ebx; pop ebx; pop esi; ret
        .org(WORK - A)
        // push edi; push ebp; mov edi, [esp+12]; xor ebp, ebp
        .raw(&[0x57, 0x55, 0x8b, 0x7c, 0x24, 0x0c, 0x31, 0xed]);
    let again = main.here();
    let main = main
        .raw(&[0x57]) // push edi
        .call(TO_LEAF)
        .raw(&[0x59, 0x31, 0xc5, 0x01, 0xfd, 0x4f]) // pop ecx; xor ebp, eax; add ebp, edi; dec edi
        .jnz(again)
        .raw(&[0x89, 0xe8, 0x5d, 0x5f, 0xc3]) // mov eax, ebp; pop ebp; pop edi; ret
        .org(TO_LEAF - A)
        .raw(&[0x83, 0x44, 0x24, 0x04, 0x05]) // add dword [esp+4], 5
        .jmp(B);
    // mov ecx, [esp+4]; xor eax, eax
    let leaf = Code::at(B).raw(&[0x8b, 0x4c, 0x24, 0x04, 0x31, 0xc0]);
    let again = leaf.here();
    let leaf = leaf
        .raw(&[0x01, 0xc8, 0xc1, 0xc0, 0x03, 0x49]) // add eax, ecx; rol eax, 3; dec ecx
        .jnz(again)
        .raw(&[0xc3]);
    vec![
        Image {
            code: main,
            functions: vec![A, WORK, TO_LEAF],
        },
        Image {
            code: leaf,
            functions: vec![B],
        },
    ]
}

fn leaf_result(n: u32) -> u32 {
    (1..=n)
        .rev()
        .fold(0u32, |a, c| a.wrapping_add(c).rotate_left(3))
}

fn nested_loops_result(n: u32) -> u32 {
    let work = |n: u32| {
        (1..=n)
            .rev()
            .fold(0u32, |a, d| (a ^ leaf_result(d + 5)).wrapping_add(d))
    };
    (1..=n)
        .rev()
        .fold(0u32, |a, s| a.wrapping_mul(3).wrapping_add(work(s)))
}

#[test]
fn threads_go_on_in_the_middle_of_functions() {
    let arguments = [7, 9];
    let test = |machine: &mut Machine| {
        for cpu_ptr in CPUS {
            poke(&machine.memory, cpu_ptr + cpu::PREEMPT_AT, 0);
        }
        for slice in [1, 2, 3, 7, 40] {
            machine.store.data_mut().slice = Some(slice);
            let mut next = [Some(A), Some(A)];
            for (thread, n) in arguments.into_iter().enumerate() {
                machine.start(thread, n);
            }
            while next != [None, None] {
                for (thread, next) in next.iter_mut().enumerate() {
                    let Some(eip) = *next else { continue };
                    *next = match machine.run(thread, eip) {
                        addr::STOP => None,
                        _ => Some(machine.store.data().resume),
                    };
                }
            }
            for (thread, n) in arguments.into_iter().enumerate() {
                assert_eq!(machine.eax(thread), nested_loops_result(n), "slice {slice}");
                assert!(machine.returned(thread));
            }
        }
    };
    twice(nested_loops, || None, test);
}

/// Runs the inner function of `nested_loops` at `f` for so long that it
/// enters itself again. Whenever it loses the CPU, another thread runs `f` on
/// it, which has to start at its beginning. Returns how often.
fn share_a_cpu(machine: &mut Machine, f: u32) -> u32 {
    let registers: Vec<u32> = (0..8)
        .map(cpu::gpr)
        .chain([cpu::FK, cpu::FR, cpu::FA, cpu::FB, cpu::FC])
        .map(|field| CPUS[0] + field)
        .collect();
    let (long, short) = (2 * wwt::osr::PERIOD + 5, 5);
    machine.store.data_mut().polls = 0;
    machine.start(0, long);
    let (mut eip, mut left) = (f, 0);
    loop {
        poke(&machine.memory, CPUS[0] + cpu::PREEMPT_AT, 0);
        if machine.run(0, eip) == addr::STOP {
            break;
        }
        (eip, left) = (machine.store.data().resume, left + 1);
        let kept = registers.iter().map(|&r| read(&machine.memory, r));
        let kept: Vec<u32> = kept.collect();
        poke(&machine.memory, CPUS[0] + cpu::PREEMPT_AT, u32::MAX);
        poke(&machine.memory, STACKS[1], addr::STOP);
        poke(&machine.memory, STACKS[1] + 4, short);
        poke(&machine.memory, CPUS[0] + cpu::gpr(ESP), STACKS[1]);
        assert_eq!(machine.run(0, f), addr::STOP);
        assert_eq!(machine.eax(0), leaf_result(short));
        for (&r, v) in registers.iter().zip(kept) {
            poke(&machine.memory, r, v);
        }
    }
    assert_eq!(machine.eax(0), leaf_result(long));
    assert!(machine.returned(0));
    left
}

/// Looks at the deadline before a long loop enters its function again.
const LOOKS: u32 = wwt::osr::PERIOD / 256 + 1;

#[test]
fn a_slice_ends_where_a_long_loop_enters_its_function_again() {
    let images = || nested_loops().split_off(1);
    let test = |machine: &mut Machine| {
        for slice in LOOKS - 3..LOOKS + 5 {
            machine.store.data_mut().slice = Some(slice);
            assert_ne!(share_a_cpu(machine, B), 0);
        }
    };
    twice(images, || None, test);
}

#[test]
fn a_long_loop_enters_its_function_again_after_its_code_was_written() {
    let code = || {
        let Image { mut code, .. } = nested_loops().remove(1);
        code.base = WRITABLE;
        Some(code)
    };
    twice(Vec::new, code, |machine| {
        for poll in [1, LOOKS - 1, LOOKS, LOOKS + 1] {
            machine.store.data_mut().write_at = Some(poll);
            assert_eq!(share_a_cpu(machine, WRITABLE), 1, "poll {poll}");
        }
    });
}

/// The addresses at which threads went on stay inside the functions around
/// them: no code of the image leaves its function for one.
#[test]
fn resume_addresses_do_not_cut_functions() {
    let profile: Vec<u32> = {
        let mut machine = Machine::new(&nested_loops(), None, &[], false);
        poke(&machine.memory, CPUS[0] + cpu::PREEMPT_AT, 0);
        machine.store.data_mut().slice = Some(1);
        machine.start(0, 5);
        let mut eip = A;
        while machine.run(0, eip) != addr::STOP {
            eip = machine.store.data().resume;
        }
        machine.missed
    };
    // The returns into the loops of `main` and `work`, and the loop of the
    // other image.
    assert_eq!(profile.len(), 3, "{profile:x?}");
    let machine = Machine::new(&nested_loops(), None, &profile, false);
    assert_eq!(machine.exits(0), BTreeSet::from([B]));
    assert_eq!(machine.exits(1), BTreeSet::new());
}

/// A short loop looks at the deadline every 64 rounds, inside of another
/// loop and as the first thing of the function a thread goes on in.
#[test]
fn a_slice_ends_in_a_short_loop() {
    const ROUNDS: u32 = 200;
    let image = || {
        // mov ecx, [esp+4]; xor eax, eax
        let code = Code::at(A).raw(&[0x8b, 0x4c, 0x24, 0x04, 0x31, 0xc0]);
        let outer = code.here();
        let code = code.raw(&[0xba]).word(ROUNDS); // mov edx, ROUNDS
        let inner = code.here();
        let code = code
            .raw(&[0x01, 0xd0, 0xc1, 0xc0, 0x03, 0x4a]) // add eax, edx; rol eax, 3; dec edx
            .jnz(inner)
            .raw(&[0x49]) // dec ecx
            .jnz(outer)
            .raw(&[0xc3]);
        vec![Image {
            code,
            functions: vec![A],
        }]
    };
    let result = |n: u32| {
        let rounds = (0..n).flat_map(|_| (1..=ROUNDS).rev());
        rounds.fold(0u32, |a, d| a.wrapping_add(d).rotate_left(3))
    };
    twice(
        image,
        || None,
        |machine| {
            poke(&machine.memory, CPUS[0] + cpu::PREEMPT_AT, 0);
            machine.store.data_mut().slice = Some(1);
            for n in [1, 2, 9] {
                machine.start(0, n);
                let (mut eip, mut slices) = (A, 0);
                while machine.run(0, eip) != addr::STOP {
                    eip = machine.store.data().resume;
                    slices += 1;
                }
                assert_eq!(machine.eax(0), result(n));
                assert!(machine.returned(0));
                assert!((2 * n..=6 * n).contains(&slices), "{slices} slices for {n}");
            }
        },
    );
}

/// However long a loop runs, here over a list without an end, its rounds
/// between two looks at the deadline are limited: 64 in a short loop, 256 in
/// one that enters its function again. A loop that copies or fills memory
/// looks in every round, as one of them can take long.
#[test]
fn an_endless_loop_looks_at_the_deadline() {
    let list = |code: Code| {
        let next = code.here();
        // inc eax; mov edx, [edx]; test edx, edx
        code.raw(&[0x40, 0x8b, 0x12, 0x85, 0xd2]).jnz(next)
    };
    let string = |code: Code, rep: [u8; 2]| {
        let next = code.here();
        // mov esi, DATA; mov edi, DATA + 0x100; mov ecx, 8; rep ..
        let code = code.raw(&[0xbe]).word(DATA).raw(&[0xbf]).word(DATA + 0x100);
        let code = code.raw(&[0xb9]).word(8).raw(&rep);
        // inc eax; test edx, edx
        code.raw(&[0x40, 0x85, 0xd2]).jnz(next)
    };
    // xor eax, eax; mov edx, DATA
    let start = || Code::at(A).raw(&[0x31, 0xc0, 0xba]).word(DATA);
    // test eax, eax; jnz
    let around = |code: Code| code.raw(&[0x85, 0xc0]).jnz(A + 2).raw(&[0xc3]);
    for (code, rounds) in [
        (around(list(start())), 64),
        (list(start()).raw(&[0xc3]), 256),
        (around(string(start(), [0xf3, 0xa5])), 1), // rep movsd
        (around(string(start(), [0xf3, 0xab])), 1), // rep stosd
    ] {
        let image = Image {
            code,
            functions: vec![A],
        };
        let mut machine = Machine::new(&[image], None, &[], false);
        poke(&machine.memory, CPUS[0] + cpu::PREEMPT_AT, 0);
        poke(&machine.memory, DATA, DATA + 16);
        poke(&machine.memory, DATA + 16, DATA);
        let mut before = 0;
        for looks in 1..=5 {
            machine.store.data_mut().slice = Some(looks);
            machine.start(0, 0);
            assert_eq!(machine.run(0, A), addr::YIELD);
            let now = machine.eax(0);
            assert!(now - before <= rounds);
            // The first loop of a function looks in its first round.
            if looks > 1 {
                assert_eq!(now - before, rounds);
            }
            before = now;
        }
    }
}

/// Two images that jump to each other take no WebAssembly stack, and nothing
/// goes back to the dispatcher.
#[test]
fn jumps_between_images_need_no_stack() {
    let images = || {
        let ping = Code::at(A)
            .raw(&[0xff, 0x4c, 0x24, 0x04]) // dec dword [esp+4]
            .jnz(B)
            .raw(&[0x8b, 0x44, 0x24, 0x04, 0xc3]); // mov eax, [esp+4]; ret
        let pong = Code::at(B).raw(&[0x90]).jmp(A);
        vec![
            Image {
                code: ping,
                functions: vec![A],
            },
            Image {
                code: pong,
                functions: vec![B],
            },
        ]
    };
    twice(
        images,
        || None,
        |machine| {
            assert_eq!(machine.call(A, 1_000_000), 0);
            assert_eq!(machine.entered, 1);
        },
    );
}

const ADD: u32 = A + 0x100;
const ROTATE: u32 = A + 0x120;

/// `main(n)` calls what one of four pointers leads to, in a loop. Also returns
/// where the call returns to.
fn calls_through_pointers() -> (Vec<Image>, u32) {
    // push esi; push ebx; xor ebx, ebx; mov esi, [esp+12]
    let main = Code::at(A).raw(&[0x56, 0x53, 0x31, 0xdb, 0x8b, 0x74, 0x24, 0x0c]);
    let again = main.here();
    let main = main
        // mov eax, esi; and eax, 3; push esi; call [DATA+eax*4]
        .raw(&[0x89, 0xf0, 0x83, 0xe0, 0x03, 0x56, 0xff, 0x14, 0x85])
        .word(DATA);
    let ret = main.here();
    let main = main
        // pop ecx; lea ebx, [ebx+ebx*2]; add ebx, eax; dec esi
        .raw(&[0x59, 0x8d, 0x1c, 0x5b, 0x01, 0xc3, 0x4e])
        .jnz(again)
        .raw(&[0x89, 0xd8, 0x5b, 0x5e, 0xc3]) // mov eax, ebx; pop ebx; pop esi; ret
        .org(ADD - A)
        .raw(&[0x8b, 0x44, 0x24, 0x04, 0x83, 0xc0, 0x0b, 0xc3]) // mov eax, [esp+4]; add eax, 11; ret
        .org(ROTATE - A)
        .raw(&[0x8b, 0x44, 0x24, 0x04, 0xc1, 0xc0, 0x05, 0xc3]); // mov eax, [esp+4]; rol eax, 5; ret
                                                                 // mov eax, [esp+4]; xor eax, 0x55; ret
    let other = Code::at(B).raw(&[0x8b, 0x44, 0x24, 0x04, 0x83, 0xf0, 0x55, 0xc3]);
    let images = vec![
        Image {
            code: main,
            functions: vec![A, ADD, ROTATE],
        },
        Image {
            code: other,
            functions: vec![B],
        },
    ];
    (images, ret)
}

/// A usual target is only a guess: the pointer decides.
#[test]
fn a_call_goes_where_its_pointer_leads() {
    let (images, ret) = calls_through_pointers();
    let pointers = [ADD, B, ROTATE, ADD];
    let callee = |f: u32, v: u32| match f {
        ADD => v.wrapping_add(11),
        ROTATE => v.rotate_left(5),
        _ => v ^ 0x55,
    };
    let step = |a: u32, i: u32| {
        let v = callee(pointers[i as usize % 4], i);
        a.wrapping_mul(3).wrapping_add(v)
    };
    let expected = (1..=50).rev().fold(0, step);
    // Right, wrong, in another image, in the middle of a function, none, and
    // of no call. A call without a guess notes where it went last.
    for (guess, noted) in [
        ((ret, ADD), [0, 0]),
        ((ret, ROTATE), [0, 0]),
        ((ret, B), [0, 0]),
        ((ret, ADD + 4), [0, 0]),
        ((ret, 0), [0, 0]),
        ((ret + 1, ADD), [ret, B]),
    ] {
        for parallel in [false, true] {
            let mut machine = Machine::with_usual_targets(&images, None, &[], &[guess], parallel);
            for (i, f) in pointers.into_iter().enumerate() {
                poke(&machine.memory, DATA + i as u32 * 4, f);
            }
            assert_eq!(machine.call(A, 50), expected, "{guess:x?}");
            assert_eq!(machine.entered, 1);
            let slot = CPUS[0] + cpu::call_target_slot(ret);
            let words = [slot, slot + 4].map(|at| read(&machine.memory, at));
            assert_eq!(words, noted, "{guess:x?}");
        }
    }
}

/// Its table index is in the module or in a cell, which the host empties when
/// the function is gone.
#[test]
fn a_call_of_its_usual_target_needs_no_lookup() {
    let (images, ret) = calls_through_pointers();
    let often = 1 + 2 * 50;
    for (f, usual, emptied, entered) in [
        (ADD, vec![(ret, ADD)], false, 1),
        (ADD, vec![], false, often),
        (B, vec![(ret, B)], false, 1),
        (B, vec![(ret, B)], true, often),
        (B, vec![(ret, 0)], false, often),
    ] {
        let mut machine = Machine::with_usual_targets(&images, None, &[], &usual, false);
        for i in 0..4 {
            poke(&machine.memory, DATA + i * 4, f);
        }
        let table = read(&machine.memory, L1 + (f >> 12) * 4);
        let slot = table + (f & 0xfff) * 4;
        // With the dispatcher's slot, every lookup of it unwinds.
        let known = read(&machine.memory, slot);
        poke(&machine.memory, slot, 0);
        if emptied {
            machine.fill_cells();
        }
        machine.start(0, 50);
        let mut eip = A;
        while eip != addr::STOP {
            if eip == f {
                poke(&machine.memory, slot, known);
            }
            eip = machine.step(0, eip);
            poke(&machine.memory, slot, 0);
        }
        assert_eq!(machine.entered, entered);
    }
}

/// Code of the host may end with a jump to where its thread stops.
#[test]
fn a_jump_to_the_stop_address_stops() {
    let images = || {
        // mov eax, [esp+4]; pop ecx; jmp STOP
        let code = Code::at(A).raw(&[0x8b, 0x44, 0x24, 0x04, 0x59]);
        vec![Image {
            code: code.jmp(addr::STOP),
            functions: vec![A],
        }]
    };
    twice(images, || None, |machine| assert_eq!(machine.call(A, 7), 7));
}

/// Calls that reach their function through a jump to another image count as
/// calls: past the limit all frames are left, and each caller goes on in its
/// middle.
#[test]
fn deep_recursion_through_jumps_unwinds() {
    let images = || {
        // mov eax, [esp+4]; test eax, eax; jnz over; ret; over: dec eax; push eax
        let sum = Code::at(A)
            .raw(&[
                0x8b, 0x44, 0x24, 0x04, 0x85, 0xc0, 0x75, 0x01, 0xc3, 0x48, 0x50,
            ])
            .call(A + 0x100)
            .raw(&[0x59, 0x03, 0x44, 0x24, 0x04, 0xc3]) // pop ecx; add eax, [esp+4]; ret
            .org(0x100)
            .jmp(B);
        vec![
            Image {
                code: sum,
                functions: vec![A, A + 0x100],
            },
            Image {
                code: Code::at(B).jmp(A),
                functions: vec![B],
            },
        ]
    };
    twice(
        images,
        || None,
        |machine| {
            assert_eq!(machine.call(A, 5000), 5000 * 5001 / 2);
            assert!(machine.entered > 5000 - 1000);
            // Shallow ones stay in one piece.
            machine.entered = 0;
            assert_eq!(machine.call(A, 900), 900 * 901 / 2);
            assert_eq!(machine.entered, 1);
        },
    );
}

/// A function that catches: calls one that jumps to another image, which
/// throws, `n` times. `throw` is the code of that image, `caught` where the
/// function goes on.
fn catching(throw: fn(u32) -> Code) -> (Vec<Image>, u32) {
    // push esi; mov esi, [esp+8]; xor eax, eax; mov [DATA+8], eax
    let f = Code::at(A)
        .raw(&[0x56, 0x8b, 0x74, 0x24, 0x08, 0x31, 0xc0, 0xa3])
        .word(DATA + 8);
    let again = f.here();
    let f = f
        .raw(&[0x89, 0x25]) // mov [DATA], esp
        .word(DATA)
        .call(A + 0x100)
        .raw(&[0xcc]); // int3
    let caught = f.here();
    let f = f
        .raw(&[0xff, 0x05]) // inc dword [DATA+8]
        .word(DATA + 8)
        .raw(&[0x4e]) // dec esi
        .jnz(again)
        .raw(&[0xa1]) // mov eax, [DATA+8]
        .word(DATA + 8)
        .raw(&[0x5e, 0xc3]) // pop esi; ret
        .org(0x100)
        .raw(&[0x53]) // push ebx
        .call(A + 0x140)
        .raw(&[0x5b, 0xc3])
        .org(0x140)
        .jmp(B);
    let images = vec![
        Image {
            code: f,
            functions: vec![A, A + 0x100, A + 0x140],
        },
        Image {
            code: throw(caught),
            functions: vec![B],
        },
    ];
    (images, caught)
}

#[test]
fn exceptions_leave_frames_below_a_jump() {
    let throw = |_| Code::at(B).raw(&[0xa1, 0, 0, 0, 0, 0xc3]); // mov eax, [0]; ret
    let caught = catching(throw).1;
    let test = |machine: &mut Machine| {
        // Where `f` has its stack pointer in the loop: `push esi` is above.
        let esp = STACKS[0] - 4;
        machine.store.data_mut().handler = Some((caught, esp));
        let before = machine.store.data().exceptions;
        assert_eq!(machine.call(A, 2500), 2500);
        assert_eq!(read(&machine.memory, DATA), esp);
        assert_eq!(machine.store.data().exceptions - before, 2500);
    };
    twice(|| catching(throw).0, || None, test);
}

/// `longjmp` goes on on top of the frames it leaves. They count as calls
/// until the limit takes them all away.
#[test]
fn longjmp_leaves_frames_below_a_jump() {
    // mov edx, caught; mov esp, [DATA]; jmp edx
    let throw = |caught| {
        Code::at(B)
            .raw(&[0xba])
            .word(caught)
            .raw(&[0x8b, 0x25])
            .word(DATA)
            .raw(&[0xff, 0xe2])
    };
    let test = |machine: &mut Machine| {
        assert_eq!(machine.call(A, 6000), 6000);
    };
    twice(|| catching(throw).0, || None, test);
}

/// The image `A` jumps to `C`, which changes the function that called it, or
/// the one that is called next.
fn writing(code: &[u8]) -> Vec<Image> {
    vec![
        Image {
            code: Code::at(A).jmp(C).org(0x100).jmp(WRITABLE),
            functions: vec![A, A + 0x100],
        },
        Image {
            code: Code::at(C).raw(code),
            functions: vec![C],
        },
    ]
}

#[test]
fn a_function_notices_that_what_it_called_changed_it() {
    // push ebx; call A; mov eax, 1; pop ebx; ret
    let caller = || {
        let code = Code::at(WRITABLE).raw(&[0x53]).call(A);
        Some(code.raw(&[0xb8, 1, 0, 0, 0, 0x5b, 0xc3]))
    };
    let images = || {
        // inc byte [WRITABLE+7]; ret
        let address = (WRITABLE + 7).to_le_bytes();
        writing(&[&[0xfe, 0x05][..], &address, &[0xc3]].concat())
    };
    twice(images, caller, |machine| {
        for round in 2..6 {
            assert_eq!(machine.call(WRITABLE, 0), round);
            assert_eq!(machine.store.data().dropped, round - 1);
        }
    });
}

#[test]
fn a_function_that_was_changed_is_not_run_as_it_was() {
    let callee = || Some(Code::at(WRITABLE).raw(&[0xb8, 1, 0, 0, 0, 0xc3])); // mov eax, 1; ret
    let images = || {
        let mut code = Code::at(C).raw(&[0x53]).call(A + 0x100); // push ebx; call (jmp WRITABLE)
        code = code.raw(&[0x6b, 0xd8, 0x64, 0xfe, 0x05]); // imul ebx, eax, 100; inc byte [WRITABLE+1]
        code = code.word(WRITABLE + 1).call(A + 0x100);
        code = code.raw(&[0x01, 0xd8, 0x5b, 0xc3]); // add eax, ebx; pop ebx; ret
        writing(&code.bytes)
    };
    twice(images, callee, |machine| {
        for round in 1..5 {
            assert_eq!(machine.call(C, 0), round * 100 + round + 1);
            assert_eq!(machine.store.data().dropped, round);
        }
    });
}
