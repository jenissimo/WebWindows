//! What only protected mode does (`wwt::Config::with_protected`): accesses
//! and instruction fetches through the guest's page tables, device registers,
//! exact state at faults, counted instructions, and stores that leave the
//! translation when they reach code. Also what the host decides in every
//! mode: port writes, slices and the processors `cpuid` tells of.

use anyhow::{anyhow, Result};
use wasmtime::{
    Caller, Config as EngineConfig, Engine, Extern, Func, Global, GlobalType, Instance,
    MemoryTypeBuilder, Module, Mutability, Ref, RefType, SharedMemory, Store, Table, TableType,
    Val, ValType,
};
use wwt::abi::{addr, cpu, fault, flags, page_tlb, store_map};
use wwt::codegen::Protected;
use wwt::discover::FlatCode;
use wwt::translate::translate_region;
use wwt::Config;
use wwt_testkit::layout::*;

const CODE: u32 = 0x0002_0000;
const DATA: u32 = 0x0003_0000;
const STACK_TOP: u32 = 0x0005_4000;
/// Where the program returns to.
const RETURN: u32 = 0x0006_0000;
/// The word that `tick` names, and the last value of the time stamp counter.
const TICK: u32 = 0x0005_8000;
const TSC_LAST: u32 = 0x0005_8008;
/// Mapped outside RAM.
const DEVICE: u32 = 0x0007_0000;
const DEVICE_FRAME: u32 = 0xf000_0000;
const EAX: usize = 0;
const ECX: usize = 1;
const EDX: usize = 2;
const EBX: usize = 3;
const ESP: usize = 4;
const ESI: usize = 6;
const EDI: usize = 7;

const PAGED: Protected = Protected {
    mmio: false,
    flat: false,
};
const WITH_DEVICES: Protected = Protected {
    mmio: true,
    flat: false,
};

#[derive(Debug, Clone, PartialEq)]
struct Access {
    address: u32,
    size: u32,
    write: bool,
    /// The instructions counted before it.
    retired: u32,
    data: Vec<u8>,
}

#[derive(Default)]
struct Seen {
    fault: Option<(u32, u32, u32)>,
    preempted_at: Option<u32>,
    accesses: Vec<Access>,
    /// What `hle_out32` answers.
    port: i32,
    /// Times `preempt` lets the thread go on past the same deadline.
    patience: u32,
    /// Times `preempt` lets the thread go on, with a new deadline.
    extensions: u32,
}

/// A machine with one program, all of its memory mapped to itself.
struct Machine {
    memory: SharedMemory,
    store: Store<Seen>,
    table: Table,
    entries: Vec<u64>,
}

fn read(m: &SharedMemory, address: u32, n: usize) -> Vec<u8> {
    let cells = &m.data()[address as usize..][..n];
    cells.iter().map(|b| unsafe { *b.get() }).collect()
}

fn write(m: &SharedMemory, address: u32, bytes: &[u8]) {
    let cells = &m.data()[address as usize..][..bytes.len()];
    for (cell, &b) in cells.iter().zip(bytes) {
        unsafe { *cell.get() = b }
    }
}

fn word(m: &SharedMemory, address: u32) -> u32 {
    u32::from_le_bytes(read(m, address, 4).try_into().unwrap())
}

impl Machine {
    fn new(code: &[u8], cfg: &Config) -> Machine {
        let src = FlatCode {
            base: CODE as u64,
            bytes: code.to_vec(),
        };
        let translation = translate_region(&src, &[CODE as u64], cfg).unwrap();
        assert!(translation.report.unsupported.is_empty());
        let mut engine = EngineConfig::new();
        engine.wasm_threads(true).wasm_tail_call(true);
        engine.wasm_simd(true).wasm_bulk_memory(true);
        let engine = Engine::new(&engine).unwrap();
        let module = Module::new(&engine, &translation.wasm).unwrap();
        let pages = MEMORY_PAGES as u32;
        let ty = MemoryTypeBuilder::new()
            .min(pages as u64)
            .max(Some(pages as u64))
            .shared(true)
            .build()
            .unwrap();
        let memory = SharedMemory::new(&engine, ty).unwrap();
        let mut store = Store::new(&engine, Seen::default());
        let slots = 1 + translation.entries.len() as u32;
        let ty = TableType::new(RefType::FUNCREF, slots, None);
        let table = Table::new(&mut store, ty, Ref::Func(None)).unwrap();
        // The lookup knows nothing: the program comes back with the address.
        let m = memory.clone();
        let miss = Func::wrap(&mut store, move |cpu_ptr: i32| -> i32 {
            word(&m, cpu_ptr as u32 + cpu::EIP) as i32
        });
        table.set(&mut store, 0, Ref::Func(Some(miss))).unwrap();
        let imports: Vec<Extern> = module
            .imports()
            .map(|import| Self::import(&mut store, &memory, table, import.name()).unwrap())
            .collect();
        Instance::new(&mut store, &module, &imports).unwrap();

        for page in 0..1u32 << 20 {
            write(&memory, L1 + page * 4, &ZERO_L2.to_le_bytes());
        }
        let ram = NATIVE_BASE >> 12;
        let edge = vec![store_map::EDGE; (1 << 20) - ram as usize];
        write(&memory, STORE_MAP + ram, &edge);
        write(&memory, CODE, code);
        let mut machine = Machine {
            memory,
            store,
            table,
            entries: translation.entries,
        };
        for directory in 0..NATIVE_BASE >> 22 {
            let entry = PAGE_DIRECTORY + 0x1000 + (directory << 12) | 3;
            machine.poke(PAGE_DIRECTORY + directory * 4, entry);
        }
        for page in 0..ram {
            machine.map(page << 12, page << 12 | 3);
        }
        machine.set(cpu::EFLAGS_SYS, 0x200);
        machine.set(cpu::PREEMPT_AT, i32::MAX as u32);
        machine.set(cpu::PAGE_DIRECTORY, PAGE_DIRECTORY);
        machine.set(cpu::PAGE_RAM_SIZE, NATIVE_BASE);
        machine.set(cpu::PAGE_TLB, PAGE_TLB);
        machine.set(cpu::CODE_WRITABLE, 1);
        machine.set_reg(ESP, STACK_TOP);
        machine.poke(STACK_TOP, RETURN);
        machine
    }

    fn import(
        store: &mut Store<Seen>,
        memory: &SharedMemory,
        table: Table,
        name: &str,
    ) -> Result<Extern> {
        let mut global = |v: u32| {
            let ty = GlobalType::new(ValType::I32, Mutability::Const);
            Global::new(&mut *store, ty, Val::I32(v as i32))
        };
        Ok(match name {
            "memory" => memory.clone().into(),
            "table" => table.into(),
            "table_base" => global(1)?.into(),
            "lookup_l1" => global(L1)?.into(),
            "guest_limit" => global(NATIVE_BASE - 16)?.into(),
            "store_map" => global(STORE_MAP)?.into(),
            "zero_l2" => global(ZERO_L2)?.into(),
            "tick" => global(TICK)?.into(),
            "hle_out32_config" => global(0x1234)?.into(),
            "code_pages" => {
                let ty = GlobalType::new(ValType::I64, Mutability::Const);
                Global::new(store, ty, Val::I64((1 << 20) - 1))?.into()
            }
            "fault" => Func::wrap(
                store,
                |mut caller: Caller<'_, Seen>,
                 _: i32,
                 code: i32,
                 eip: i32,
                 info: i32|
                 -> Result<i32> {
                    caller.data_mut().fault = Some((code as u32, eip as u32, info as u32));
                    Err(anyhow!("guest fault"))
                },
            )
            .into(),
            "preempt" => {
                let m = memory.clone();
                let preempt = move |mut caller: Caller<'_, Seen>, cpu_ptr: i32, eip: i32| {
                    let seen = caller.data_mut();
                    seen.preempted_at = Some(eip as u32);
                    if seen.patience != 0 {
                        seen.patience -= 1;
                        return 0;
                    }
                    if seen.extensions == 0 {
                        return 1;
                    }
                    seen.extensions -= 1;
                    let deadline = cpu_ptr as u32 + cpu::PREEMPT_AT;
                    let next = word(&m, deadline).wrapping_add(30);
                    write(&m, deadline, &next.to_le_bytes());
                    0
                };
                Func::wrap(store, preempt).into()
            }
            "mmio" => {
                let m = memory.clone();
                let access = move |mut caller: Caller<'_, Seen>,
                                   _: i32,
                                   address: i32,
                                   size: i32,
                                   store: i32| {
                    let (address, n) = (address as u32, size as usize);
                    if address & 0xfff == 0xff0 {
                        return address as i32; // no register there
                    }
                    if store == 0 {
                        let data: Vec<u8> = (0..n as u8).map(|i| address as u8 + i).collect();
                        write(&m, CPU + cpu::MMIO_DATA, &data);
                    }
                    caller.data_mut().accesses.push(Access {
                        address,
                        size: size as u32,
                        write: store != 0,
                        retired: word(&m, CPU + cpu::RETIRED_INSNS),
                        data: read(&m, CPU + cpu::MMIO_DATA, n),
                    });
                    -1
                };
                Func::wrap(store, access).into()
            }
            "hle_out32" => Func::wrap(
                store,
                |caller: Caller<'_, Seen>, config: i32, cpu_ptr: i32| {
                    assert_eq!((config, cpu_ptr), (0x1234, CPU as i32));
                    caller.data().port
                },
            )
            .into(),
            "math" => Func::wrap(store, |_: i32, _: f64, _: f64| 0.0).into(),
            "sin" | "cos" => Func::wrap(store, |_: f64| 0.0).into(),
            other => return Err(anyhow!("unexpected import {other}")),
        })
    }

    fn poke(&mut self, address: u32, v: u32) {
        write(&self.memory, address, &v.to_le_bytes());
    }

    fn peek(&self, address: u32) -> u32 {
        word(&self.memory, address)
    }

    /// Sets the page table entry of the page at `address`.
    fn map(&mut self, address: u32, entry: u32) {
        self.poke(PAGE_DIRECTORY + 0x1000 + (address >> 12) * 4, entry);
    }

    fn set(&mut self, field: u32, v: u32) {
        self.poke(CPU + field, v);
    }

    fn get(&self, field: u32) -> u32 {
        self.peek(CPU + field)
    }

    fn set_reg(&mut self, r: usize, v: u32) {
        self.set(cpu::gpr(r as u32), v);
    }

    fn reg(&self, r: usize) -> u32 {
        self.get(cpu::gpr(r as u32))
    }

    fn retired(&self) -> u32 {
        self.get(cpu::RETIRED_INSNS)
    }

    fn eflags(&self) -> u32 {
        wwt::flags::eflags_of_state(
            self.get(cpu::FK),
            self.get(cpu::FR),
            self.get(cpu::FA),
            self.get(cpu::FB),
            self.get(cpu::FC),
        ) & flags::ARITH
    }

    fn cached(&self, address: u32) -> i32 {
        read(&self.memory, PAGE_TLB + (address >> 12), 1)[0] as i32
    }

    /// Runs from `eip` until the program leaves its code, and returns where
    /// to; `None` after a fault.
    fn run(&mut self, mut eip: u32) -> Option<u32> {
        while let Some(slot) = self.entries.iter().position(|&e| e == eip as u64) {
            let f = self.table.get(&mut self.store, 1 + slot as u64).unwrap();
            let f = *f.as_func().flatten().unwrap();
            let f = f.typed::<i32, i32>(&self.store).unwrap();
            match f.call(&mut self.store, CPU as i32) {
                Ok(next) => eip = next as u32,
                Err(e) => {
                    assert!(self.store.data().fault.is_some(), "{e:#}");
                    return None;
                }
            }
        }
        Some(eip)
    }

    /// Runs the program, which has to fault, and returns the code, the
    /// instruction's offset and the information.
    fn fault(&mut self) -> (u32, u32, u32) {
        assert_eq!(self.run(CODE), None);
        let (code, eip, info) = self.store.data().fault.unwrap();
        (code, eip - CODE, info)
    }
}

fn configs(protected: Protected) -> [Config; 2] {
    [Config::default(), Config::fast()].map(|cfg| cfg.with_protected(protected))
}

#[test]
fn faults_show_the_exact_state() {
    // Their size, and whether they write without reading first.
    let accesses: [(&[u8], u32, bool); 8] = [
        (&[0x8b, 0x13], 4, false),            // mov edx, [ebx]
        (&[0x89, 0x13], 4, true),             // mov [ebx], edx
        (&[0x00, 0x13], 1, false),            // add [ebx], dl
        (&[0x87, 0x13], 4, true),             // xchg [ebx], edx
        (&[0xf0, 0x0f, 0xb1, 0x13], 4, true), // lock cmpxchg [ebx], edx
        (&[0xf0, 0x01, 0x13], 4, true),       // lock add [ebx], edx
        (&[0xdd, 0x03], 8, false),            // fld qword [ebx]
        (&[0x0f, 0x11, 0x03], 16, true),      // movups [ebx], xmm0
    ];
    for cfg in configs(PAGED) {
        for (access, size, writes) in accesses {
            // mov ecx, 7; dec ch; the access; mov ecx, 9; add eax, eax; ret
            let mut code = vec![0xb9, 7, 0, 0, 0, 0xfe, 0xcd];
            code.extend(access);
            code.extend([0xb9, 9, 0, 0, 0, 0x01, 0xc0, 0xc3]);
            let run = |page_entry: u32, address: u32| {
                let mut m = Machine::new(&code, &cfg);
                m.map(DATA + 0x1000, page_entry);
                for (r, v) in [(EAX, 0x8000_0000), (EDX, 0x77), (EBX, address)] {
                    m.set_reg(r, v);
                }
                m.set(cpu::RETIRED_INSNS, u32::MAX);
                let fault = m.fault();
                assert_eq!(m.reg(EAX), 0x8000_0000);
                assert_eq!(m.reg(ECX), 0xff07);
                assert_eq!(m.reg(EDX), 0x77);
                // As `dec ch` left them.
                let borrowed = flags::SF | flags::AF | flags::PF;
                assert_eq!(m.eflags(), borrowed, "{access:x?}");
                assert_eq!(m.retired(), 1, "{access:x?}");
                fault
            };
            let code = if writes {
                fault::ACCESS_VIOLATION_WRITE
            } else {
                fault::ACCESS_VIOLATION
            };
            let missing = DATA + 0x1000;
            assert_eq!(run(0, missing + 8), (code, 7, missing + 8));
            if size > 1 {
                // The first byte that cannot be accessed.
                assert_eq!(run(0, missing - 1), (code, 7, missing));
            }
            // Reads of a read-only page are fine, so those that also write
            // fault at the write.
            if writes || access[0] == 0 {
                let read_only = missing | 1;
                let fault = (fault::ACCESS_VIOLATION_WRITE, 7, missing + 8);
                assert_eq!(run(read_only, missing + 8), fault, "{access:x?}");
            }
        }
    }
}

#[test]
fn a_flat_guest_has_only_a_limit() {
    let flat = Protected {
        mmio: false,
        flat: true,
    };
    // mov esp, ebx; push eax; mov [ecx], eax; mov eax, [NATIVE_BASE]; ret
    let mut code = vec![0x89, 0xdc, 0x50, 0x89, 0x01, 0xa1];
    code.extend(NATIVE_BASE.to_le_bytes());
    code.push(0xc3);
    for cfg in configs(flat) {
        // Page 0 is memory like any other, whatever the page tables say.
        for (esp, fault) in [
            (STACK_TOP, (fault::ACCESS_VIOLATION, 5, NATIVE_BASE)),
            (0, (fault::ACCESS_VIOLATION_WRITE, 2, u32::MAX - 3)),
        ] {
            let mut m = Machine::new(&code, &cfg);
            m.map(0, 0);
            m.set_reg(EAX, 0x1234_5678);
            m.set_reg(EBX, esp);
            m.set_reg(ECX, 0x10);
            assert_eq!(m.fault(), fault);
            let pushed = if esp == 0 { 0 } else { 4 };
            assert_eq!(m.reg(ESP), esp - pushed);
            assert_eq!(m.peek(0x10) == 0x1234_5678, esp != 0);
        }
    }
}

#[test]
fn instructions_have_to_be_on_present_pages() {
    for cfg in configs(PAGED) {
        // inc eax up to the end of the page, then on or across it.
        for (last, eip) in [(0x40, 0x1000), (0xb8, 0xfff)] {
            let mut code = vec![0x40; 0x1000];
            code[0xfff] = last; // inc eax, or mov eax, imm32
            code.extend([0x00, 0x00, 0x00, 0x00, 0xc3]);
            if eip == 0x1000 {
                code[0x1000] = 0x40;
            }
            let mut m = Machine::new(&code, &cfg);
            m.map(CODE + 0x1000, 0);
            let expected = (fault::ACCESS_VIOLATION_EXECUTE, eip, CODE + 0x1000);
            assert_eq!(m.fault(), expected);
            assert_eq!((m.reg(EAX), m.retired()), (eip, eip));
        }
    }
}

#[test]
fn page_table_writes_take_effect_at_once() {
    let table_entry = PAGE_DIRECTORY + 0x1000 + (DATA >> 12) * 4;
    // mov eax, [DATA]; mov [DATA], ecx; mov [table_entry], 0; mov edx, [DATA]
    let mut code = vec![0xa1];
    code.extend(DATA.to_le_bytes());
    code.extend([0x89, 0x0d]);
    code.extend(DATA.to_le_bytes());
    code.extend([0xc7, 0x05]);
    code.extend(table_entry.to_le_bytes());
    code.extend([0; 4]);
    code.extend([0x8b, 0x15]);
    code.extend(DATA.to_le_bytes());
    code.push(0xc3);
    for cfg in configs(PAGED) {
        let mut m = Machine::new(&code, &cfg);
        assert_eq!(m.cached(DATA), 0);
        assert_eq!(m.fault(), (fault::ACCESS_VIOLATION, 21, DATA));
        assert_eq!(m.retired(), 3);
        assert_eq!((m.cached(DATA), m.cached(CODE)), (0, 0));

        // Without that write, the cache keeps the pages.
        let mut other = code.clone();
        other[13..17].copy_from_slice(&(DATA + 0x2000).to_le_bytes());
        let mut m = Machine::new(&other, &cfg);
        assert_eq!(m.run(CODE), Some(RETURN));
        assert_eq!(m.cached(DATA), page_tlb::READ | page_tlb::WRITE);
        assert_eq!(m.cached(CODE), page_tlb::READ);
        m.map(DATA, 0);
        m.set_reg(ESP, STACK_TOP);
        assert_eq!(m.run(CODE), Some(RETURN));
    }
}

#[test]
fn device_registers_see_every_access() {
    // mov eax, [ebx]; mov edx, [ebx]; mov [ebx + 4], ax; add byte [ebx + 8], 1;
    // rep movsd (from the device); movups xmm0, [ebx]; ret
    let code = [
        0x8b, 0x03, 0x8b, 0x13, 0x66, 0x89, 0x43, 0x04, 0x80, 0x43, 0x08, 0x01, 0xf3, 0xa5, 0x0f,
        0x10, 0x03, 0xc3,
    ];
    let setup = |m: &mut Machine| {
        m.map(DEVICE, DEVICE_FRAME | 3);
        m.set(cpu::PAGE_HAS_MMIO, 1);
        m.set_reg(EBX, DEVICE + 0x10);
        m.set_reg(ECX, 2);
        m.set_reg(ESI, DEVICE + 0x20);
        m.set_reg(EDI, DATA);
    };
    let access = |offset: u32, size, write, retired, data: &[u8]| Access {
        address: DEVICE + offset,
        size,
        write,
        retired,
        data: data.to_vec(),
    };
    for cfg in configs(WITH_DEVICES) {
        let mut m = Machine::new(&code, &cfg);
        setup(&mut m);
        assert_eq!(m.run(CODE), Some(RETURN));
        let sixteen: Vec<u8> = (0x10..0x20).collect();
        let expected = [
            access(0x10, 4, false, 0, &[0x10, 0x11, 0x12, 0x13]),
            access(0x10, 4, false, 1, &[0x10, 0x11, 0x12, 0x13]),
            access(0x14, 2, true, 2, &[0x10, 0x11]),
            access(0x18, 1, false, 3, &[0x18]),
            access(0x18, 1, true, 3, &[0x19]),
            access(0x20, 4, false, 4, &[0x20, 0x21, 0x22, 0x23]),
            access(0x24, 4, false, 4, &[0x24, 0x25, 0x26, 0x27]),
            access(0x10, 16, false, 5, &sixteen),
        ];
        assert_eq!(m.store.data().accesses, expected);
        assert_eq!(m.reg(EDX), 0x1312_1110);
        assert_eq!(m.peek(DATA + 4), 0x2726_2524);
        assert_eq!(read(&m.memory, CPU + cpu::XMM, 16), sixteen);
        assert_eq!(m.retired(), 7);

        // The host has the last word.
        let mut m = Machine::new(&code, &cfg);
        setup(&mut m);
        m.set_reg(EBX, DEVICE + 0xff0);
        assert_eq!(m.fault(), (fault::ACCESS_VIOLATION, 0, DEVICE + 0xff0));

        // Without an aperture the page is not there.
        let mut m = Machine::new(&code, &cfg);
        setup(&mut m);
        m.set(cpu::PAGE_HAS_MMIO, 0);
        assert_eq!(m.fault(), (fault::ACCESS_VIOLATION, 0, DEVICE + 0x10));
        assert!(m.store.data().accesses.is_empty());
    }
    for cfg in configs(PAGED) {
        let mut m = Machine::new(&code, &cfg);
        setup(&mut m);
        assert_eq!(m.fault(), (fault::ACCESS_VIOLATION, 0, DEVICE + 0x10));
    }
}

#[test]
fn a_store_that_reaches_code_leaves_after_the_instruction() {
    // inc eax; the store at [ebx]; inc eax; ret
    let stores: [&[u8]; 6] = [
        &[0x89, 0x13],             // mov [ebx], edx
        &[0x87, 0x13],             // xchg [ebx], edx
        &[0x01, 0x13],             // add [ebx], edx
        &[0xf0, 0x0f, 0xb1, 0x13], // lock cmpxchg [ebx], edx
        &[0xf3, 0xab],             // rep stosd
        &[0x0f, 0x11, 0x03],       // movups [ebx], xmm0
    ];
    for cfg in configs(PAGED) {
        for store in stores {
            let mut code = vec![0x40];
            code.extend(store);
            code.extend([0x40, 0xc3]);
            let run = |marks: [u8; 2], address: u32| {
                let mut m = Machine::new(&code, &cfg);
                write(&m.memory, STORE_MAP + ((CODE + 0x1000) >> 12), &marks);
                for (r, v) in [(EAX, 0x55), (ECX, 1), (EDX, 0x66), (EBX, address)] {
                    m.set_reg(r, v);
                }
                m.set_reg(EDI, address);
                // `cmpxchg` compares with EAX, `stos` writes it.
                let before = if store[0] == 0xf3 { 0x99 } else { 0x56 };
                m.poke(address, before);
                let end = m.run(CODE);
                assert_ne!(m.peek(address), before, "{store:x?}");
                (m, end)
            };
            let next = CODE + 1 + store.len() as u32;
            let (m, end) = run([store_map::CODE, 0], CODE + 0x1080);
            assert_eq!(end, None, "{store:x?}");
            let resume = Some((fault::SMC_RESUME, next, 0));
            assert_eq!(m.store.data().fault, resume, "{store:x?}");
            assert_eq!(m.retired(), 2);
            let page = (CODE + 0x1000) >> 12;
            let pages = (m.get(cpu::SMC_FIRST_PAGE), m.get(cpu::SMC_END_PAGE));
            assert_eq!(pages, (page, page + 1), "{store:x?}");
            assert_eq!(m.reg(EDX) == 0x66, store[0] != 0x87);

            // Into the next page, whose code it reaches.
            if store[0] != 0xf3 {
                let (_, end) = run([store_map::CODE_NEXT, store_map::CODE], CODE + 0x1ffe);
                assert_eq!(end, None, "{store:x?}");
            }
            let (m, end) = run([0, 0], CODE + 0x1080);
            assert_eq!(end, Some(RETURN), "{store:x?}");
            assert_eq!(m.retired(), 4);
        }
    }
}

#[test]
fn out32_asks_the_host_first() {
    // inc eax; out dx, eax; inc eax; ret
    let code = [0x40, 0xef, 0x40, 0xc3];
    for protected in [PAGED, WITH_DEVICES] {
        for cfg in configs(protected) {
            let mut m = Machine::new(&code, &cfg);
            m.store.data_mut().port = 1;
            // It goes on after the instruction, which is not in the lookup.
            assert_eq!(m.run(CODE), Some(CODE + 2));
            assert_eq!(m.reg(EAX), 1);
            for answer in [0, -1] {
                let mut m = Machine::new(&code, &cfg);
                m.store.data_mut().port = answer;
                assert_eq!(m.fault(), (fault::PORT_OUT32, 1, answer as u32));
                assert_eq!((m.reg(EAX), m.retired()), (1, 1));
            }
        }
    }
}

#[test]
fn out32_asks_the_host_in_other_modes_that_want_it() {
    let code = [0x40, 0xef, 0x40, 0xc3];
    for mut cfg in [Config::default(), Config::fast()] {
        let mut m = Machine::new(&code, &cfg);
        assert_eq!(m.fault(), (fault::PRIVILEGED_INSTRUCTION, 1, 0));

        cfg.lift.port_out32 = true;
        let mut m = Machine::new(&code, &cfg);
        m.store.data_mut().port = 1;
        assert_eq!(m.run(CODE), Some(CODE + 2));
        assert_eq!(m.reg(EAX), 1);
        for answer in [0, -1] {
            let mut m = Machine::new(&code, &cfg);
            m.store.data_mut().port = answer;
            assert_eq!(m.fault(), (fault::PORT_OUT32, 1, answer as u32));
            assert_eq!(m.reg(EAX), 1);
        }
    }
}

#[test]
fn a_thread_that_may_go_on_keeps_its_state() {
    // again: add eax, ecx; adc ebx, 0; rol edx, 1; dec ecx; jnz again; ret
    let code = [
        0x01, 0xc8, 0x83, 0xd3, 0x00, 0xd1, 0xc2, 0x49, 0x75, 0xf6, 0xc3,
    ];
    let [checked, fast] = configs(PAGED);
    for cfg in [Config::default(), Config::fast(), checked, fast] {
        let run = |extensions: u32| {
            let mut m = Machine::new(&code, &cfg);
            m.store.data_mut().extensions = extensions;
            // The word that `tick` names reads as zero.
            let counted = cfg.lift.protected.is_some();
            let deadline = if counted { 20 } else { 0 };
            m.set(
                cpu::PREEMPT_AT,
                if extensions == 0 {
                    i32::MAX as u32
                } else {
                    deadline
                },
            );
            m.set_reg(EAX, 0xffff_ff00);
            m.set_reg(EDX, 0x8000_0001);
            m.set_reg(ECX, 100);
            assert_eq!(m.run(CODE), Some(RETURN));
            let asked = m.store.data().preempted_at.is_some();
            assert_eq!(asked, extensions != 0);
            ([EAX, EBX, ECX, EDX].map(|r| m.reg(r)), m.eflags())
        };
        assert_eq!(run(1000), run(0));
    }
}

/// A thread that is stopped where a long loop enters its function again goes
/// on in the loop, and what runs next starts at the beginning.
#[test]
fn a_long_loop_is_left_on_the_way_into_its_function() {
    // xor eax, eax; again: add eax, ecx; rol eax, 3; dec ecx; jnz again; ret
    let code = [
        0x31, 0xc0, 0x01, 0xc8, 0xc1, 0xc0, 0x03, 0x49, 0x75, 0xf8, 0xc3,
    ];
    let again = CODE + 2;
    let sum = |from: u32, left: u32| {
        (left + 1..=from)
            .rev()
            .fold(0u32, |a, c| a.wrapping_add(c).rotate_left(3))
    };
    use wwt::osr::PERIOD;
    let [checked, fast] = configs(PAGED);
    for (kind, cfg) in [checked, fast, Config::default(), Config::fast()]
        .into_iter()
        .enumerate()
    {
        let mut m = Machine::new(&code, &cfg);
        let mut start = |patience: u32, n: u32| {
            m.store.data_mut().patience = patience;
            let deadline = if cfg.lift.protected.is_some() {
                m.retired()
            } else {
                0
            };
            m.set(cpu::PREEMPT_AT, deadline);
            m.set_reg(ESP, STACK_TOP);
            m.set_reg(ECX, n);
            let to = m.run(CODE);
            (to, m.store.data().preempted_at, m.reg(EAX), m.reg(ECX))
        };
        // Fast code looks at the deadline every 256 rounds, protected code in
        // each and at the entry.
        let mut stopped = 0;
        for patience in (250..262).chain(PERIOD - 4..PERIOD + 8) {
            let (to, at, eax, left) = start(patience, PERIOD + 100);
            assert_eq!(eax, sum(PERIOD + 100, left), "{kind}: {patience}");
            if to == Some(RETURN) {
                assert_eq!(left, 0);
                continue;
            }
            assert_eq!(
                (to, at),
                (Some(addr::YIELD), Some(again)),
                "{kind}: {patience}"
            );
            stopped += 1;
            let (to, _, eax, left) = start(u32::MAX, 5);
            assert_eq!(
                (to, eax, left),
                (Some(RETURN), sum(5, 0), 0),
                "{kind}: {patience}"
            );
        }
        assert!(stopped > 5);
    }
}

#[test]
fn cpuid_describes_the_processors_of_the_host() {
    // cpuid; ret
    let code = [0x0f, 0xa2, 0xc3];
    let cpuid = |leaf: u32, subleaf: u32, fields: &[(u32, u32)]| {
        let mut m = Machine::new(&code, &Config::fast());
        fields.iter().for_each(|&(field, v)| m.set(field, v));
        m.set_reg(EAX, leaf);
        m.set_reg(ECX, subleaf);
        assert_eq!(m.run(CODE), Some(RETURN));
        [EAX, EBX, ECX, EDX].map(|r| m.reg(r))
    };
    const HTT: u32 = 1 << 28;
    let name: Vec<u8> = [1, 3, 2]
        .into_iter()
        .flat_map(|r| cpuid(0, 0, &[])[r].to_le_bytes())
        .collect();
    assert_eq!(name, b"GenuineIntel");
    assert_eq!(cpuid(0, 0, &[])[0], 4);

    // One processor, of the translator's own choice.
    let [signature, ebx, ecx, edx] = cpuid(1, 7, &[]);
    assert_eq!(
        (signature, ebx, ecx, edx & HTT),
        (0x0f29, 0x0001_0800, 0, 0)
    );
    assert_eq!(cpuid(4, 2, &[]), [0x0143, 0x03c0_003f, 4095, 1]);

    // The third of six.
    let six = [
        (cpu::CPU_SIGNATURE, 0x0673),
        (cpu::CPU_COUNT, 6),
        (cpu::CPU_NUMBER, 2),
    ];
    let [signature, ebx, _, features] = cpuid(1, 0, &six);
    assert_eq!((signature, ebx), (0x0673, 0x0206_0800));
    assert_eq!(features, edx | HTT);
    // Six cores, which share only the last cache.
    let cores = 5 << 26;
    assert_eq!(cpuid(4, 0, &six), [0x0121 | cores, 0x01c0_003f, 63, 1]);
    assert_eq!(cpuid(4, 1, &six), [0x0122 | cores, 0x01c0_003f, 63, 1]);
    let shared = 0x0143 | cores | 5 << 14;
    assert_eq!(cpuid(4, 2, &six), [shared, 0x03c0_003f, 4095, 1]);
    for (leaf, subleaf) in [(4, 3), (3, 0), (5, 0), (0x8000_0000, 0)] {
        assert_eq!(cpuid(leaf, subleaf, &six), [0; 4], "{leaf:x}.{subleaf}");
    }
}

/// The counter follows the clock, moves on every read in between, and goes on
/// from what another processor read.
#[test]
fn the_time_stamp_counter_is_one_for_all_processors() {
    // rdtsc; mov ebx, eax; mov esi, edx; rdtsc; ret
    let code = [0x0f, 0x31, 0x89, 0xc3, 0x89, 0xd6, 0x0f, 0x31, 0xc3];
    const PER_TICK: u64 = 3_000_000;
    let [checked, fast] = configs(PAGED);
    let one = [Config::default(), Config::fast(), checked, fast];
    let many = one.clone().map(|cfg| cfg.with_atomics(true));
    for cfg in one.into_iter().chain(many) {
        let mut m = Machine::new(&code, &cfg);
        let counter = |m: &mut Machine, tick: u32| {
            m.poke(TICK, tick);
            m.set_reg(ESP, STACK_TOP);
            assert_eq!(m.run(CODE), Some(RETURN));
            let [first, second] = [(EBX, ESI), (EAX, EDX)]
                .map(|(low, high)| (m.reg(high) as u64) << 32 | m.reg(low) as u64);
            assert_eq!(
                u64::from_le_bytes(read(&m.memory, TSC_LAST, 8).try_into().unwrap()),
                if m.get(cpu::TSC_LAST) == 0 { 0 } else { second }
            );
            (first, second)
        };
        // A host without the shared value.
        assert_eq!(counter(&mut m, 2000), (2000 * PER_TICK, 2000 * PER_TICK));

        m.set(cpu::TSC_LAST, TSC_LAST);
        let now = 2000 * PER_TICK;
        let (first, second) = counter(&mut m, 2000);
        assert_eq!(first, now);
        let step = second - first;
        assert!((1..=15).contains(&step), "{step}");
        assert_eq!(counter(&mut m, 2000), (now + 2 * step, now + 3 * step));
        assert_eq!(counter(&mut m, 2001).0, now + PER_TICK);

        // Another processor has read it across the border of 32 bits.
        let elsewhere = (now >> 32 << 32) + (2 << 32) - 1;
        write(&m.memory, TSC_LAST, &elsewhere.to_le_bytes());
        let expected = (elsewhere + step, elsewhere + 2 * step);
        assert_eq!(counter(&mut m, 2001), expected);
    }
}

#[test]
fn a_slice_ends_at_the_first_back_edge_after_its_instructions() {
    // again: inc eax; dec ecx; jnz again; ret
    let code = [0x40, 0x49, 0x75, 0xfc, 0xc3];
    for cfg in configs(PAGED) {
        // The count may wrap around within the slice.
        for start in [0, u32::MAX - 20] {
            let mut m = Machine::new(&code, &cfg);
            m.set(cpu::RETIRED_INSNS, start);
            m.set(cpu::PREEMPT_AT, start.wrapping_add(51));
            m.set_reg(ECX, 1000);
            assert_eq!(m.run(CODE), Some(addr::YIELD));
            assert_eq!(m.store.data().preempted_at, Some(CODE));
            // Of three instructions each.
            assert_eq!(m.retired().wrapping_sub(start), 51);
            assert_eq!((m.reg(EAX), m.reg(ECX)), (17, 983));

            m.set(cpu::PREEMPT_AT, m.retired().wrapping_add(i32::MAX as u32));
            assert_eq!(m.run(CODE), Some(RETURN));
            assert_eq!(m.reg(EAX), 1000);
            assert_eq!(m.retired().wrapping_sub(start), 3001);
        }
    }
}
