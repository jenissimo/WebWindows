//! Layer 6 — Generate WebAssembly.
//!
//! One WebAssembly function per x86 function, with type `(cpu: i32) -> i32`:
//! the result is the x86 address to continue at. With 64-bit memory
//! ([`CodegenConfig::mem64`]) the CPU pointer, native addresses and the
//! runtime-table globals are i64, and x86-64 code addresses are i64 too
//! (`(cpu) -> i64`, see [`ModuleGen::code64`]). Branches and loops are
//! rebuilt as structured control flow from the dominator tree (Ramsey,
//! "Beyond Relooper", 2022), after [`reducible`] gives every loop a single
//! entry; a graph that is still irreducible falls back to a dispatch loop.
//! Calls between functions in the module are direct; everything else goes
//! through the two-level address lookup into the shared function table.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use wasm_encoder::{
    BlockType, ConstExpr, ElementSection, Elements, Encode, EntityType, ExportKind, ExportSection,
    FunctionSection, GlobalType, ImportSection, Instruction as W, MemArg, MemoryType, Module,
    NameMap, NameSection, RefType, Section, SectionId, TableType, TypeSection, ValType,
};

use crate::abi::{
    self, addr::NULL_LIMIT, cpu, cpu64, fault, imports, native_layout, page_tlb, store_map,
};
use crate::discover::CodeSource;
use crate::flags::{self, E};
use crate::ir::*;
use crate::opt::cfg::{Cfg, UNREACHED};
use crate::opt::{self, Liveness, StateMask, ALL_STATE};
use crate::osr;
use crate::reducible;

mod encode;
mod locked;
mod page_walk;
mod registers;
mod store_spans;
mod tsc;

pub(crate) use registers::Registers;
use registers::{in_order, WriteBacks, NOT_DEFERRED, NO_BLOCK, UNASSIGNED};
use store_spans::StoreSpans;

/// Append-only order for the x86 per-CPU event snapshot. Counts wrap at 2^32.
#[derive(Clone, Copy)]
enum Event {
    Entry,
    DirectCall,
    ExternalCall,
    IndirectCall,
    TailLookup,
    DirectExit,
    ExternalExit,
    Return,
    StateStore,
    StateLoad,
    FlagStore,
    Fault,
    PreemptPoll,
}

/// Protected mode's settings for lifting and for code generation, which have
/// to agree (see `Config::with_protected`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Protected {
    /// Data accesses to pages mapped outside RAM go to the host
    /// (`imports::MMIO`).
    pub mmio: bool,
    /// The guest has no page tables, only a limit, which its stack accesses
    /// are held to as well.
    pub flat: bool,
}

#[derive(Debug, Clone)]
pub struct CodegenConfig {
    /// Makes modules for the protected machine (`abi::protected_abi_json`)
    /// instead of the fast one: accesses and instruction fetches follow the
    /// guest's page tables, faults show the exact machine state, instructions
    /// are counted, and a store that reaches code leaves the translation at
    /// once. For 32-bit x86 on a 32-bit memory.
    pub protected: Option<Protected>,
    pub mem_checks: bool,
    /// Fast mode: plain guest loads and stores have no explicit check and
    /// rely on the engine's bounds trap instead (see `Fun::trap_access`).
    /// The runtime turns the trap into an access violation at the right
    /// instruction, with the registers as last written back.
    pub mem_traps: bool,
    pub smc_checks: bool,
    /// With `smc_checks`, 32-bit x86 stores that reach translated code only
    /// mark their page for the host (`store_map::WRITTEN`). For code the
    /// guest cannot write: it is never stale itself, and the code the guest
    /// can write must be translated with `smc_deopt`, which has the host
    /// look at the marked pages before it runs.
    pub smc_record: bool,
    /// For 32-bit x86 the guest can write: leaves the translation when an
    /// instruction wrote to translated code, and has the host look at the
    /// pages other code marked on entry and after every call.
    pub smc_deopt: bool,
    /// Report which guest bytes a demand translation depends on.
    pub report_source_ranges: bool,
    /// Import a 64-bit (memory64) memory. Guest addresses narrower than the
    /// memory are zero-extended; with a 32-bit memory, x86-64 addresses are
    /// checked against the guest limit and wrapped.
    pub mem64: bool,
    /// The guest limit the module will run under, when the host knows it at
    /// translation time: checks then compare against a constant, which
    /// frees a register in V8's code. `None` reads the `guest_limit` import,
    /// so the module runs under any limit. Recorded in the module metadata;
    /// the runtime refuses a module made for another limit.
    pub guest_limit: Option<u32>,
    /// Let long-running loops re-enter their function (see `crate::osr`).
    pub osr: bool,
    /// For guest threads that run in parallel. Lowers `lock`-prefixed
    /// read-modify-writes and `cmpxchg` to WebAssembly atomics and `mfence`
    /// to a fence, keeps loads in order (see `opt::memfwd`), and has code the
    /// guest can write notice what another processor wrote to it. Without,
    /// they are a plain load and store: equivalent while guest threads never
    /// run in parallel (the runtimes run one at a time, and never in the
    /// middle of an instruction), and far cheaper than sequentially
    /// consistent atomics on shared memory. Two kinds of `lock`ed operations
    /// stay plain: misaligned ones on a 64-bit memory, and `cmpxchg16b`.
    pub atomics: bool,
    /// 32-bit x86 on a 32-bit memory: indirect calls the host does not know
    /// (see `ModuleGen::with_usual_targets`) note where they go in the CPU
    /// struct (`cpu::CALL_TARGETS`), for the host to learn those targets.
    pub record_calls: bool,
}

impl Default for CodegenConfig {
    fn default() -> Self {
        CodegenConfig {
            protected: None,
            mem_checks: true,
            mem_traps: false,
            smc_checks: true,
            smc_record: false,
            smc_deopt: false,
            report_source_ranges: false,
            mem64: false,
            guest_limit: None,
            osr: true,
            atomics: false,
            record_calls: false,
        }
    }
}

/// Largest memory64 size browsers allow (16 GB) in 64 KB pages.
pub const MAX_PAGES_64: u64 = 1 << 18;

// Type indices.
const T_FN: u32 = 0;
const T_FAULT: u32 = 1;
const T_MATH: u32 = 2;
const T_F64_F64: u32 = 3;
const T_PREEMPT: u32 = 4;
const T_FIRST_HELPER: u32 = 5;

// Imported function indices. Those of protected mode follow (see
// `Needs::mmio` and `Needs::port_out32`), then native implementations
// (`Term::Native`, `Term::NativeTry`), one import each, in the order of
// `Needs::natives`.
const F_FAULT: u32 = 0;
const F_MATH: u32 = 1;
/// Math.sin and Math.cos themselves, which engines call without going
/// through JavaScript (the other operations go through `math`).
const F_SIN: u32 = 2;
const F_COS: u32 = 3;
const F_PREEMPT: u32 = 4;
const F_FIRST_OPTIONAL: u32 = 5;

// Imported global indices.
const G_TABLE_BASE: u32 = 0;
const G_LOOKUP_L1: u32 = 1;
const G_GUEST_CHECK: u32 = 2;
const G_STORE_MAP: u32 = 3;
const G_ZERO_L2: u32 = 4;
const G_TICK: u32 = 5;
/// 64-bit code only.
const G_CODE_PAGES: u32 = 6;
/// Protected mode, with `Needs::port_out32`.
const G_HLE_OUT32_CONFIG: u32 = 6;

/// Translated calls nested in WebAssembly calls before one returns to the
/// dispatch loop instead (`call_depth_enter`). Browsers give a worker
/// about 1 MB of stack; translated frames take up to a few hundred bytes.
const MAX_CALL_DEPTH: u32 = 1000;

/// A function with its length in front: no locals, `unreachable`, `end`.
///
/// V8 inlines by call counts, but takes a module with few small functions for
/// one whose compiler has inlined already, and then lets a function grow to
/// twice its size or 600 bytes instead of five times or 6000
/// (`BudgetScaleFactor` in its `wasm/inlining-tree.h`). Translated functions
/// are hardly ever under the 50 bytes it calls small. With one of these for
/// each of them, half of a module is.
const SMALL_FUNCTION: [u8; 4] = [3, 0, 0x00, 0x0b];

/// How far (bytes) a load may be from an address that passed a check and
/// still skip its own (see `check_covered`).
const CHECK_WINDOW: u32 = 0x8000 - 16;
/// Largest index range `root + [0, r]` tracked for check elimination.
const MAX_INDEX: u32 = CHECK_WINDOW / 2;

fn val_type(t: Ty) -> ValType {
    match t {
        Ty::I32 => ValType::I32,
        Ty::I64 => ValType::I64,
        Ty::F32 => ValType::F32,
        Ty::F64 => ValType::F64,
        Ty::V128 => ValType::V128,
    }
}

fn memarg(offset: u32, align_log2: u32) -> MemArg {
    MemArg {
        offset: offset as u64,
        align: align_log2,
        memory_index: 0,
    }
}

/// Spreads x86 addresses over a hash table.
#[derive(Default)]
struct AddrHasher(u64);

impl Hasher for AddrHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("only for addresses");
    }

    fn write_u64(&mut self, addr: u64) {
        let h = addr.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ h >> 32;
    }
}

/// Builds one module from a set of lifted, optimized functions.
pub struct ModuleGen<'a> {
    pub cfg: &'a CodegenConfig,
    /// x86 entry address -> index among translated functions.
    func_index: HashMap<u64, u32, BuildHasherDefault<AddrHasher>>,
    /// Code addresses are 64-bit (x86-64 code on a 64-bit memory): functions
    /// return an i64, eip lives in [`cpu64::RIP`] and the lookup covers
    /// [`imports::CODE_PAGES`] pages. Otherwise code addresses are 32-bit
    /// (x86-64 images then sit below 4 GB).
    pub code64: bool,
    /// Symbol names by x86 address, for the name section.
    names: Option<&'a HashMap<u64, String>>,
    /// The x86 code, to describe trapping accesses' memory operands in
    /// `wwt.traps`.
    code: Option<&'a dyn CodeSource>,
    smc_ranges: Vec<(u32, u32)>,
    smc_pages: Option<Vec<u32>>,
    facts: Option<Vec<u8>>,
    /// See `with_usual_targets`.
    usual_targets: HashMap<u64, u64, BuildHasherDefault<AddrHasher>>,
}

/// What functions need of their module, each in the order of its first use.
#[derive(Default)]
struct Needs {
    helpers: Vec<Helper>,
    lazy_conditions: u8,
    /// Names of the native implementations the functions leave through or
    /// try, with the number of constant arguments they take after the CPU
    /// state.
    natives: Vec<(&'static str, usize)>,
    /// `out dx, eax` is tried with the import (`imports::HLE_OUT32`).
    port_out32: bool,
    // The same for all functions of a module in protected mode.
    /// The import for device accesses (`imports::MMIO`).
    mmio: bool,
    /// The function that walks the page tables.
    page_walk: bool,
}

impl Needs {
    fn of(f: &Function) -> Needs {
        let mut needs = Needs::default();
        for b in &f.blocks {
            match &b.term {
                Term::Native(n) => needs.native((*n, 0)),
                Term::NativeTry { name, args, .. } => needs.native((*name, args.len())),
                Term::Fault { code, .. } => needs.port_out32 |= *code == fault::PORT_OUT32,
                _ => {}
            }
            for (i, inst) in b.insts.iter().enumerate() {
                match &inst.op {
                    Op::CallHelper(h, args) => {
                        if *h == Helper::EvalCond {
                            let cc = b.insts[..i].iter().rfind(|inst| inst.dst == Some(args[0]));
                            needs.lazy_conditions |= match cc.map(|inst| &inst.op) {
                                Some(Op::Const(c)) => 1 << ((c & 15) >> 1),
                                _ => u8::MAX,
                            };
                        }
                        if *h == Helper::EvalCond64 {
                            needs.helper(Helper::Eflags64);
                        }
                        needs.helper(*h);
                    }
                    Op::AtomicRmw { .. } | Op::AtomicCmpxchg { .. } if f.parallel && !f.mem64 => {
                        needs.helper(Helper::Locked);
                    }
                    _ => {}
                }
            }
        }
        needs
    }

    /// Those of a module, from those of its functions in table order.
    fn of_module<'n>(functions: impl Iterator<Item = &'n Needs>) -> Needs {
        // The flag helpers come first, in every module.
        let mut all = Needs {
            helpers: vec![Helper::Eflags, Helper::EvalCond],
            ..Needs::default()
        };
        for needs in functions {
            all.lazy_conditions |= needs.lazy_conditions;
            needs.helpers.iter().for_each(|&h| all.helper(h));
            needs.natives.iter().for_each(|&n| all.native(n));
            all.port_out32 |= needs.port_out32;
            all.mmio |= needs.mmio;
            all.page_walk |= needs.page_walk;
        }
        all
    }

    fn helper(&mut self, h: Helper) {
        if !self.helpers.contains(&h) {
            self.helpers.push(h);
        }
    }

    fn native(&mut self, n: (&'static str, usize)) {
        if !self.natives.contains(&n) {
            self.natives.push(n);
        }
    }

    fn helper_position(&self, h: Helper) -> u32 {
        self.helpers.iter().position(|x| *x == h).unwrap() as u32
    }

    fn native_position(&self, name: &str) -> u32 {
        self.natives.iter().position(|n| n.0 == name).unwrap() as u32
    }

    // The numbers functions have in a module that needs this: natives, which
    // are its last imports, then helpers, the page walk and the translated
    // functions.

    fn port_out32_index(&self) -> u32 {
        F_FIRST_OPTIONAL + u32::from(self.mmio)
    }

    fn first_native(&self) -> u32 {
        self.port_out32_index() + u32::from(self.port_out32)
    }

    fn native_index(&self, name: &str) -> u32 {
        self.first_native() + self.native_position(name)
    }

    fn first_helper(&self) -> u32 {
        self.first_native() + self.natives.len() as u32
    }

    fn helper_index(&self, h: Helper) -> u32 {
        self.first_helper() + self.helper_position(h)
    }

    fn page_walk_index(&self) -> u32 {
        self.first_helper() + self.helpers.len() as u32
    }

    /// Of the translated function at position `i` of the table.
    fn function_index(&self, i: u32) -> u32 {
        self.page_walk_index() + u32::from(self.page_walk) + i
    }
}

/// A function whose number in the module depends on what all of the module's
/// functions need.
#[derive(Clone, Copy)]
enum Callee {
    /// By position in the `Needs` of the function that calls it.
    Helper(u32),
    Native(u32),
    PageWalk,
    /// By position in the table.
    Function(u32),
}

/// A call without the number of its callee, which belongs at `at` in the
/// code: [`ModuleGen::assemble`] puts it there.
#[derive(Clone, Copy)]
struct Call {
    at: u32,
    callee: Callee,
}

impl<'a> ModuleGen<'a> {
    pub fn new(cfg: &'a CodegenConfig, funcs: &[Function]) -> ModuleGen<'a> {
        let entries: Vec<u64> = funcs.iter().map(|f| f.entry).collect();
        ModuleGen::for_entries(cfg, &entries)
            .with_code64(cfg.mem64 && funcs.first().is_some_and(|f| f.mode == Mode::X64))
    }

    /// For the functions at `entries`, in table order.
    pub fn for_entries(cfg: &'a CodegenConfig, entries: &[u64]) -> ModuleGen<'a> {
        let mut func_index =
            HashMap::with_capacity_and_hasher(entries.len(), BuildHasherDefault::default());
        for (i, &entry) in entries.iter().enumerate() {
            func_index.insert(entry, i as u32);
        }
        ModuleGen {
            cfg,
            func_index,
            code64: false,
            names: None,
            code: None,
            smc_ranges: Vec::new(),
            smc_pages: None,
            facts: None,
            usual_targets: HashMap::default(),
        }
    }

    /// The x86 code the functions come from (see `ModuleGen::code`).
    pub fn with_code(mut self, code: &'a dyn CodeSource) -> Self {
        self.code = Some(code);
        self
    }

    /// Sets whether code addresses are 64-bit (`new` sets it when the first
    /// function is x86-64 code on a 64-bit memory).
    pub fn with_code64(mut self, code64: bool) -> Self {
        self.code64 = code64;
        self
    }

    /// Labels translated functions with these symbols in the name section
    /// (functions without one are named by address).
    pub fn with_names(mut self, names: &'a HashMap<u64, String>) -> Self {
        self.names = Some(names);
        self
    }

    /// Disables direct calls between the module's functions (for modules
    /// whose functions share entry addresses, like instruction tests).
    pub fn without_direct_calls(mut self) -> Self {
        self.func_index.clear();
        self
    }

    /// Where indirect calls mostly go, by return address: these compare and
    /// call the function directly when it is one of the module's. Otherwise
    /// the host knows that call, and it is not recorded either.
    pub fn with_usual_targets(mut self, calls: &[(u64, u64)]) -> Self {
        self.usual_targets = calls.iter().copied().collect();
        self
    }

    fn direct_target(&self, addr: u64) -> Option<Callee> {
        self.func_index.get(&addr).map(|&i| Callee::Function(i))
    }

    /// Of the indirect call that returns to `ret`.
    fn usual_target(&self, ret: u64) -> Option<(u64, Callee)> {
        let addr = *self.usual_targets.get(&ret)?;
        Some((addr, self.direct_target(addr)?))
    }

    /// Type of the CPU pointer and of addresses into the memory.
    fn addr_type(&self) -> ValType {
        if self.cfg.mem64 {
            ValType::I64
        } else {
            ValType::I32
        }
    }

    /// Type of x86 code addresses.
    fn code_type(&self) -> ValType {
        if self.code64 {
            ValType::I64
        } else {
            ValType::I32
        }
    }

    /// `abi::facts` of each function, in table order.
    pub fn with_facts(mut self, facts: Vec<u8>) -> Self {
        self.facts = Some(facts);
        self
    }

    pub fn with_smc_ranges(mut self, ranges: Vec<(u32, u32)>) -> Self {
        self.smc_ranges = ranges;
        self
    }

    /// The pages of `abi::SMC_PAGES_SECTION`.
    pub fn with_smc_pages(mut self, pages: Vec<u32>) -> Self {
        self.smc_pages = Some(pages);
        self
    }

    /// Whether the module has the import for device accesses.
    fn has_mmio(&self) -> bool {
        self.cfg.protected.is_some_and(|p| p.mmio)
    }

    fn walks_pages(&self) -> bool {
        self.cfg.protected.is_some_and(|p| !p.flat)
    }

    /// Generates the module of `funcs`.
    pub fn build(self, funcs: &[Function], meta_json: &str) -> Vec<u8> {
        let mut scratch = Scratch::default();
        let bodies = funcs
            .iter()
            .map(|f| self.function_code(Cow::Borrowed(f), &mut scratch))
            .collect();
        let entries: Vec<u64> = funcs.iter().map(|f| f.entry).collect();
        self.assemble(&entries, bodies, meta_json)
    }

    /// The module of the functions at `entries`, whose code is `bodies`, in
    /// the same order.
    pub fn assemble(&self, entries: &[u64], bodies: Vec<FunctionCode>, meta_json: &str) -> Vec<u8> {
        assert_eq!(bodies.len(), entries.len(), "every function has its code");
        let needs = Needs::of_module(bodies.iter().map(|b| &b.needs));
        let mut module = Module::new();
        let at = self.addr_type();
        let ct = self.code_type();

        // Types.
        let mut types = TypeSection::new();
        types.ty().function([at], [ct]);
        // fault(cpu, code, eip, info) -> where to continue
        types.ty().function([at, ValType::I32, ct, ct], [ct]);
        types
            .ty()
            .function([ValType::I32, ValType::F64, ValType::F64], [ValType::F64]);
        types.ty().function([ValType::F64], [ValType::F64]);
        // preempt(cpu, eip) -> yield?
        types.ty().function([at, ct], [ValType::I32]);
        let mut helper_types: Vec<(Vec<Ty>, Ty)> = vec![];
        let mut helper_type_idx = vec![];
        for h in &needs.helpers {
            let (params, ret) = h.signature();
            let key = (params.to_vec(), ret);
            let idx = match helper_types.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    helper_types.push(key.clone());
                    types
                        .ty()
                        .function(params.iter().map(|&t| val_type(t)), [val_type(ret)]);
                    helper_types.len() - 1
                }
            };
            helper_type_idx.push(T_FIRST_HELPER + idx as u32);
        }
        // Natives with constant arguments: (cpu, args...) -> next eip.
        let mut native_type_idx = vec![];
        for &(_, nargs) in &needs.natives {
            if nargs == 0 {
                native_type_idx.push(T_FN);
                continue;
            }
            let key = (vec![Ty::I32; 1 + nargs], Ty::I32);
            let idx = match helper_types.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    types
                        .ty()
                        .function(vec![ValType::I32; 1 + nargs], [ValType::I32]);
                    helper_types.push(key);
                    helper_types.len() - 1
                }
            };
            native_type_idx.push(T_FIRST_HELPER + idx as u32);
        }
        module.section(&types);

        // Imports.
        let mut imp = ImportSection::new();
        imp.import(
            imports::MODULE,
            imports::FAULT,
            EntityType::Function(T_FAULT),
        );
        imp.import(imports::MODULE, imports::MATH, EntityType::Function(T_MATH));
        imp.import(
            imports::MODULE,
            imports::SIN,
            EntityType::Function(T_F64_F64),
        );
        imp.import(
            imports::MODULE,
            imports::COS,
            EntityType::Function(T_F64_F64),
        );
        imp.import(
            imports::MODULE,
            imports::PREEMPT,
            EntityType::Function(T_PREEMPT),
        );
        if needs.mmio {
            // mmio(cpu, address, size, write) has the type of `fault`.
            imp.import(
                imports::MODULE,
                imports::MMIO,
                EntityType::Function(T_FAULT),
            );
        }
        if needs.port_out32 {
            // hle_out32(config, cpu) has the type of `preempt`.
            imp.import(
                imports::MODULE,
                imports::HLE_OUT32,
                EntityType::Function(T_PREEMPT),
            );
        }
        for (&(n, _), &t) in needs.natives.iter().zip(&native_type_idx) {
            imp.import(imports::MODULE, n, EntityType::Function(t));
        }
        imp.import(
            imports::MODULE,
            imports::MEMORY,
            MemoryType {
                minimum: 1,
                maximum: Some(if self.cfg.mem64 { MAX_PAGES_64 } else { 65536 }),
                memory64: self.cfg.mem64,
                shared: true,
                page_size_log2: None,
            },
        );
        imp.import(
            imports::MODULE,
            imports::TABLE,
            TableType {
                element_type: RefType::FUNCREF,
                minimum: 1,
                maximum: None,
                table64: false,
                shared: false,
            },
        );
        let mut globals = vec![
            imports::TABLE_BASE,
            imports::LOOKUP_L1,
            imports::GUEST_LIMIT,
            imports::STORE_MAP,
            imports::ZERO_L2,
            imports::TICK,
        ];
        if self.code64 {
            globals.push(imports::CODE_PAGES);
        }
        if needs.port_out32 {
            globals.push(imports::HLE_OUT32_CONFIG);
        }
        for name in globals {
            imp.import(
                imports::MODULE,
                name,
                GlobalType {
                    val_type: if name == imports::TABLE_BASE {
                        ValType::I32
                    } else {
                        at
                    },
                    mutable: false,
                    shared: false,
                },
            );
        }
        module.section(&imp);

        // Functions.
        let mut fsec = FunctionSection::new();
        for &t in &helper_type_idx {
            fsec.function(t);
        }
        if needs.page_walk {
            fsec.function(T_FAULT);
        }
        for _ in entries {
            fsec.function(T_FN);
        }
        // As many again that nobody calls (see `SMALL_FUNCTION`).
        let count = needs.helpers.len() + usize::from(needs.page_walk) + entries.len();
        for _ in 0..count {
            fsec.function(T_FN);
        }
        module.section(&fsec);

        // Element segment placing translated functions at table_base.
        let mut elems = ElementSection::new();
        let idxs: Vec<u32> = (0..entries.len() as u32)
            .map(|i| needs.function_index(i))
            .collect();
        if !idxs.is_empty() {
            elems.active(
                Some(0),
                &ConstExpr::global_get(G_TABLE_BASE),
                Elements::Functions(Cow::Borrowed(&idxs)),
            );
        }
        // The lazy-flags evaluator, for the host to build CONTEXT records.
        let mut exports = ExportSection::new();
        exports.export(
            abi::EFLAGS_EXPORT,
            ExportKind::Func,
            needs.helper_index(Helper::Eflags),
        );
        module.section(&exports);

        module.section(&elems);

        let start = module.finish();

        let mut helpers = vec![];
        let eflags = needs.helper_index(Helper::Eflags);
        let memory = HelperMemory {
            wide: self.cfg.mem64,
            parallel: self.cfg.atomics,
        };
        for &h in &needs.helpers {
            let eflags = match h {
                Helper::EvalCond64 => needs.helper_index(Helper::Eflags64),
                _ => eflags,
            };
            HELPER_BODIES.with(|cache| {
                let mut cache = cache.borrow_mut();
                let body = cache
                    .entry((h, eflags, needs.lazy_conditions, memory))
                    .or_insert_with(|| {
                        gen_helper(h, eflags, needs.lazy_conditions, memory).into_raw_body()
                    });
                encode::index(&mut helpers, body.len() as u32);
                helpers.extend_from_slice(body);
            });
        }
        if needs.page_walk {
            let body = page_walk::generate().into_raw_body();
            encode::index(&mut helpers, body.len() as u32);
            helpers.extend_from_slice(&body);
        }

        // Names, for profilers and debuggers: `symbol@address` or
        // `x86_address`.
        let mut fnames = NameMap::new();
        for (i, h) in needs.helpers.iter().enumerate() {
            fnames.append(needs.first_helper() + i as u32, &format!("helper_{h:?}"));
        }
        if needs.page_walk {
            fnames.append(needs.page_walk_index(), "page_walk");
        }
        for (i, entry) in entries.iter().enumerate() {
            let name = match self.names.and_then(|names| names.get(entry)) {
                Some(n) => format!("{n}@{entry:x}"),
                None => format!("x86_{entry:x}"),
            };
            fnames.append(needs.function_index(i as u32), &name);
        }
        let mut names = NameSection::new();
        names.functions(&fnames);
        let mut end = vec![];
        names.append_to(&mut end);

        // Function address map and metadata.
        let mut map = Vec::with_capacity(4 + entries.len() * 8);
        map.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for &entry in entries {
            if self.code64 {
                map.extend_from_slice(&entry.to_le_bytes());
            } else {
                map.extend_from_slice(&(entry as u32).to_le_bytes());
            }
        }
        let name = if self.code64 {
            abi::FUNCS64_SECTION
        } else {
            abi::FUNCS_SECTION
        };
        custom_section(&mut end, name, &map);
        custom_section(&mut end, abi::META_SECTION, meta_json.as_bytes());
        if !self.smc_ranges.is_empty() {
            let mut data = Vec::with_capacity(self.smc_ranges.len() * 8);
            for (start, end) in &self.smc_ranges {
                data.extend_from_slice(&start.to_le_bytes());
                data.extend_from_slice(&end.to_le_bytes());
            }
            custom_section(&mut end, "wwt.smc_ranges", &data);
        }
        if let Some(pages) = &self.smc_pages {
            let data: Vec<u8> = pages.iter().flat_map(|page| page.to_le_bytes()).collect();
            custom_section(&mut end, abi::SMC_PAGES_SECTION, &data);
        }
        if let Some(facts) = &self.facts {
            custom_section(&mut end, abi::FACTS_SECTION, facts);
        }
        // Per function, in table order (see `Residue`).
        let residue: Vec<Residue> = bodies.iter().map(|b| b.residue).collect();
        let residue = serde_json::to_vec(&residue).unwrap();
        custom_section(&mut end, abi::RESIDUE_SECTION, &residue);
        let traps: usize = bodies.iter().map(|b| b.traps().len()).sum();
        if traps != 0 {
            custom_section_header(&mut end, abi::TRAPS_SECTION, 4 + traps);
            end.extend_from_slice(&((traps / TRAP_ROW) as u32).to_le_bytes());
        }

        let hints = branch_hints(&bodies, &needs);

        // The module may be large: it is allocated once, with four bytes to
        // spare, so that a host can put the length in front without a copy.
        let small = SMALL_FUNCTION.repeat(count);
        let sizes: Vec<usize> = bodies.iter().map(|b| b.size(&needs)).collect();
        let entry_bytes: usize = sizes.iter().map(|&size| leb_len(size) + size).sum();
        let code = leb_len(2 * count) + helpers.len() + entry_bytes + small.len();
        let size = start.len() + hints.len() + 1 + leb_len(code) + code + end.len() + traps;
        let mut out = Vec::with_capacity(size + 4);
        out.extend_from_slice(&start);
        out.extend_from_slice(&hints);
        out.push(SectionId::Code as u8);
        code.encode(&mut out);
        (2 * count).encode(&mut out);
        out.extend_from_slice(&helpers);
        let mut at = out.len();
        for (body, &size) in bodies.iter().zip(&sizes) {
            encode::index(&mut out, size as u32);
            let mut copied = 0;
            for (place, number) in body.numbers(&needs) {
                out.extend_from_slice(&body.code()[copied..place]);
                encode::index(&mut out, number);
                copied = place;
            }
            out.extend_from_slice(&body.code()[copied..]);
        }
        out.extend_from_slice(&small);
        out.extend_from_slice(&end);
        for (body, &size) in bodies.iter().zip(&sizes) {
            at += leb_len(size);
            // The numbers put in before an access moved it.
            let mut numbers = body.numbers(&needs).peekable();
            let mut moved = 0;
            for row in body.traps().as_chunks::<TRAP_ROW>().0 {
                let offset = u32::from_le_bytes([row[0], row[1], row[2], row[3]]);
                while let Some((_, n)) = numbers.next_if(|&(place, _)| place <= offset as usize) {
                    moved += leb_len(n as usize);
                }
                let offset = at + offset as usize + moved;
                out.extend_from_slice(&(offset as u32).to_le_bytes());
                out.extend_from_slice(&row[4..]);
            }
            at += size;
        }
        debug_assert_eq!(out.len(), size);
        out
    }

    /// Generates the code of one of the module's functions, which depends on
    /// the others only in which entries the module has. Any number of threads
    /// can do this at a time, each with its own `scratch`. A caller
    /// that is done with the function had better pass it owned: it is freed
    /// here, and most are changed first, which copies one that is not.
    pub fn function_code(&self, mut f: Cow<Function>, scratch: &mut Scratch) -> FunctionCode {
        assert_eq!(
            f.mem64, self.cfg.mem64,
            "function and module memory width differ"
        );
        assert_eq!(
            f.mode == Mode::X64 && f.mem64,
            self.code64,
            "function and module code width differ"
        );
        assert_eq!(
            f.protected,
            self.cfg.protected.is_some(),
            "function and module protection differ"
        );
        let Scratch {
            cfg,
            next_cfg,
            live,
            tables,
        } = scratch;
        if opt::maskmem::applies(&f) {
            opt::maskmem::masks_to_memory(f.to_mut());
        }
        cfg.build_with_dominators(&f);
        // Where the optimizer kept the state a preemption check writes back.
        let lifted = Lifted {
            blocks: f.blocks.len(),
            preempt: cfg.preempt.clone(),
            irreducible: !cfg.reducible,
            needs: Needs {
                mmio: self.has_mmio(),
                page_walk: self.walks_pages(),
                ..Needs::of(&f)
            },
        };
        if lifted.irreducible {
            let f = f.to_mut();
            reducible::merge_switches(f);
            reducible::make_reducible(f);
            cfg.build_with_dominators(f);
        }
        tables.regs.read(&f);
        let mut analyzed = false;
        let mut reentry = None;
        // Never trade structured code for re-entry.
        if self.cfg.osr && cfg.reducible {
            let headers;
            (headers, analyzed) = osr::headers(&f, cfg, &tables.regs, live);
            if !headers.is_empty() {
                analyzed = false;
                let f = f.to_mut();
                reentry = Some(osr::add_reentry(f, cfg, &headers));
                tables.regs.reenter(f);
                next_cfg.build_with_dominators(f);
                std::mem::swap(cfg, next_cfg);
                debug_assert!(cfg.reducible);
            }
        }
        if !analyzed {
            live.analyze(&f, cfg);
        }
        let mut g = FnGen::new(self, &f, live, cfg, tables, lifted, reentry);
        g.run();
        g.finish()
    }
}

fn custom_section(out: &mut Vec<u8>, name: &str, data: &[u8]) {
    custom_section_header(out, name, data.len());
    out.extend_from_slice(data);
}

/// The section that tells the engine which branches are hardly ever taken, so
/// that it keeps their code, and what registers it spills around their calls,
/// off the common path. It has to come before the code.
fn branch_hints(bodies: &[FunctionCode], needs: &Needs) -> Vec<u8> {
    let mut data = vec![];
    let hinted = bodies.iter().filter(|b| !b.unlikely.is_empty()).count();
    encode::index(&mut data, hinted as u32);
    for (i, body) in bodies.iter().enumerate() {
        if body.unlikely.is_empty() {
            continue;
        }
        encode::index(&mut data, needs.function_index(i as u32));
        encode::index(&mut data, body.unlikely.len() as u32);
        // The numbers put in before a branch moved it.
        let mut numbers = body.numbers(needs).peekable();
        let mut moved = 0;
        for &at in &body.unlikely {
            while let Some((_, n)) = numbers.next_if(|&(place, _)| place <= at as usize) {
                moved += leb_len(n as usize);
            }
            encode::index(&mut data, at + moved as u32);
            data.extend_from_slice(&[1, 0]);
        }
    }
    let mut out = vec![];
    if hinted != 0 {
        custom_section(&mut out, "metadata.code.branch_hint", &data);
    }
    out
}

/// Everything before the `len` bytes of data of a custom section.
fn custom_section_header(out: &mut Vec<u8>, name: &str, len: usize) {
    out.push(SectionId::Custom as u8);
    (leb_len(name.len()) + name.len() + len).encode(out);
    name.encode(out);
}

/// A function's code, with what the module says about it.
pub struct FunctionCode {
    /// Its code but for the numbers of `calls`, then its rows of
    /// `wwt.traps`, with offsets into that code.
    bytes: Vec<u8>,
    code_len: usize,
    /// In the order of their places.
    calls: Box<[Call]>,
    /// The places of branches the engine should take for unlikely.
    unlikely: Box<[u32]>,
    needs: Needs,
    residue: Residue,
}

/// Length of a row in `wwt.traps`.
const TRAP_ROW: usize = 16;

impl FunctionCode {
    fn code(&self) -> &[u8] {
        &self.bytes[..self.code_len]
    }

    fn traps(&self) -> &[u8] {
        &self.bytes[self.code_len..]
    }

    /// The numbers its code lacks in a module that needs `module`, with
    /// their places.
    fn numbers<'a>(&'a self, module: &'a Needs) -> impl Iterator<Item = (usize, u32)> + 'a {
        self.calls.iter().map(|call| {
            let number = match call.callee {
                Callee::Helper(i) => module.helper_index(self.needs.helpers[i as usize]),
                Callee::Native(i) => module.native_index(self.needs.natives[i as usize].0),
                Callee::PageWalk => module.page_walk_index(),
                Callee::Function(i) => module.function_index(i),
            };
            (call.at as usize, number)
        })
    }

    /// The length of its code in a module that needs `module`.
    fn size(&self, module: &Needs) -> usize {
        let numbers = self.numbers(module).map(|(_, n)| leb_len(n as usize));
        self.code_len + numbers.sum::<usize>()
    }

    /// The most its code can take in any module: a number has up to five
    /// bytes.
    pub fn max_size(&self) -> usize {
        self.code_len + 5 * self.calls.len()
    }
}

/// Working memory of [`ModuleGen::function_code`], reused from one function to
/// the next.
#[derive(Default)]
pub struct Scratch {
    cfg: Cfg,
    next_cfg: Cfg,
    live: Liveness,
    tables: Tables,
}

/// What code generation needs to know of the function as it was before its
/// own passes (`reducible`, `osr`).
struct Lifted {
    /// The number of blocks: those numbered from here on were added.
    blocks: usize,
    /// `Cfg::preempt`, and whether it was irreducible: where its back
    /// edges' state survived the optimizer.
    preempt: Vec<StateMask>,
    irreducible: bool,
    needs: Needs,
}

/// A guest access that relies on the engine's bounds trap (fast mode).
struct TrapSite {
    /// Where its load or store instruction starts in the function's body.
    at: usize,
    /// The x86 instruction it belongs to.
    eip: u64,
    write: bool,
}

/// Bytes to look up in the page tables.
#[derive(Clone, Copy)]
enum Span {
    /// The instruction.
    Code {
        size: u8,
    },
    Access {
        addr: V,
        offset: u32,
        size: u8,
    },
    /// `len` can be 0.
    Range {
        addr: V,
        len: V,
    },
}

/// The memory operand of the 32-bit instruction at `eip`, for `wwt.traps`
/// (see `abi::trap`): its registers, scale and segment, and displacement.
fn mem_operand(code: &dyn CodeSource, eip: u64) -> Option<(u32, u32)> {
    use iced_x86::{Decoder, DecoderOptions, OpKind, Register};
    let i = Decoder::with_ip(32, code.bytes(eip), eip, DecoderOptions::NONE).decode();
    if i.is_invalid() || !(0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Memory) {
        return None;
    }
    let reg = |r: Register| match r {
        Register::None => Some(0),
        // 16-bit addressing wraps at 64 KB: not described.
        r if r.is_gpr32() => Some(r.number() as u32 + 1),
        _ => None,
    };
    let seg = match i.memory_segment() {
        Register::FS => 1,
        Register::GS => 2,
        _ => 0,
    };
    let scale = i.memory_index_scale().trailing_zeros();
    let packed = reg(i.memory_base())? << abi::trap::BASE_SHIFT
        | reg(i.memory_index())? << abi::trap::INDEX_SHIFT
        | scale << abi::trap::SCALE_SHIFT
        | seg << abi::trap::SEG_SHIFT;
    Some((packed, i.memory_displacement32()))
}

/// The length of `n` as an unsigned LEB128.
fn leb_len(n: usize) -> usize {
    (usize::BITS - (n | 1).leading_zeros()).div_ceil(7) as usize
}

// ---- Function generation ------------------------------------------------------

/// Emulation left in a translated function, counted as emitted (outside
/// the shared fault blocks, which run only on a fault): what an optimizer
/// would remove, listed per function in the `wwt.residue` section.
#[derive(Default, Clone, Copy, Debug, serde::Serialize)]
pub struct Residue {
    /// x86 registers written back to the CPU state (at calls, exits, ...).
    pub state_stores: u32,
    /// ... of which lazy-flag state.
    pub flag_stores: u32,
    /// x86 registers loaded from the CPU state (at entry, after calls).
    pub state_loads: u32,
    /// Guest-limit checks on memory accesses.
    pub checks: u32,
    /// Accesses relying on the engine's bounds trap instead (fast mode).
    #[serde(skip_serializing_if = "is_zero")]
    pub traps: u32,
    /// Store-map lookups (taken while code is writable).
    pub store_maps: u32,
    /// Calls and jumps through the address lookup (indirect, or to code
    /// outside the module).
    pub lookups: u32,
    /// Direct calls between translated functions.
    pub calls: u32,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

enum BodyStep {
    Block(BlockId),
    Branch(BlockId, BlockId),
    Else,
    End,
    RestoreScope { facts: usize, aliases: usize },
}

/// The state vregs in `mask` that have a home in the CPU struct.
fn state_vregs(mask: StateMask) -> impl Iterator<Item = V> {
    let mut left = mask & ALL_STATE & ((1 << NUM_STATE) - 1);
    std::iter::from_fn(move || {
        let v = left.trailing_zeros();
        (left != 0).then(|| {
            left &= left - 1;
            v
        })
    })
}

/// When the back edges of a loop look at the thread's slice deadline.
#[derive(Clone, Copy, PartialEq)]
enum Polls {
    Always,
    /// Every [`ROUNDS`] times, counted in `label_local`.
    Counted,
    /// When the counter of its re-entry point runs out (see `osr`).
    Reentry,
}

/// Rounds of a short loop between two looks at the slice deadline.
const ROUNDS: i32 = 64;
/// A loop with more instructions is not short. The look is a small part of its
/// time, and longer loops can get slower with a counter and a loop around them.
const SHORT_LOOP: usize = 128;

#[derive(Clone, Copy)]
struct BlockState {
    loop_header: bool,
    polls: Polls,
    /// Reached by several forward edges or from a jump table: gets a label
    /// around the code before it.
    merge: bool,
    emitted: bool,
    /// The number of open labels right inside the block's loop and inside
    /// the label that ends where it starts.
    loop_label: u32,
    merge_label: u32,
    /// The same for the loop around a short loop, where a back edge goes that
    /// looked at the slice deadline. The host is called outside of the short
    /// loop then: engines unroll only loops without calls.
    around_label: u32,
    /// The last of the merge blocks it dominates immediately, in reverse
    /// postorder, and the one before this block in such a list.
    last_merge: BlockId,
    previous_merge: BlockId,
}

/// A guest-limit check that passed: some address in `root + [lo, hi]`
/// (lo = hi: that one).
struct Fact {
    root: V,
    lo: u32,
    hi: u32,
    /// When it was found (see `FnGen::now`), or `ALWAYS`.
    at: u32,
    /// The root's fact before this one, as index + 1.
    previous: u32,
}

/// A register that equals `root + off + x` for some x in [0, range]
/// (range = 0: exactly `root + off`).
struct Alias {
    v: V,
    root: V,
    off: u32,
    range: u32,
    /// As in `Fact`.
    at: u32,
    /// The register's alias before this one, as index + 1.
    previous: u32,
}

/// In `Fact::at` and `Alias::at`: it is about temporaries with a single
/// definition, and holds in all blocks the current one dominates.
const ALWAYS: u32 = u32::MAX;

/// A part of an expression that instructions emitted at their use make up.
enum Part {
    /// What gives this register its value.
    Value(V),
    /// What instruction `k` of the block does with the operands before it.
    Operation(u32),
}

/// [`FnGen`]'s tables.
#[derive(Default)]
struct Tables {
    /// The function's body so far, and what comes before it.
    out: Vec<u8>,
    head: Vec<u8>,
    regs: Registers,
    blocks: Vec<BlockState>,
    steps: Vec<BodyStep>,
    calls: Vec<Call>,
    trap_sites: Vec<TrapSite>,
    /// Where the `if`s start that are hardly ever taken (see `if_unlikely`).
    unlikely: Vec<u32>,
    /// The last `local.set`: where it starts and ends, and its local.
    last_set: Option<(usize, usize, u32)>,
    /// Shared fault blocks: (state mask, fault code), in creation order.
    fault_blocks: Vec<(StateMask, u32)>,
    /// What is left of the expression being emitted, last part first.
    expression: Vec<Part>,
    /// Addresses that passed a check. Loads near them skip theirs (see
    /// `check_covered`). Those of single-definition temporaries hold in the
    /// dominator subtree being emitted, others until the end of the block or
    /// the root's next definition. A block can have as many as it has
    /// instructions: they are only found through their root, and a
    /// definition or a block's end does not touch them (see
    /// `FnGen::holds`).
    facts: Vec<Fact>,
    /// Known sums, in the same way. The next definition of either register
    /// ends one.
    alias: Vec<Alias>,
    store_spans: StoreSpans,
    /// How many entries of `facts` and `alias` were looked at.
    #[cfg(test)]
    looked_at: std::cell::Cell<usize>,
}

impl Tables {
    /// Counts a step of a search through `facts` or `alias`.
    fn looks_at_entry(&self) {
        #[cfg(test)]
        self.looked_at.set(self.looked_at.get() + 1);
    }
}

struct FnGen<'g, 'a> {
    m: &'g ModuleGen<'a>,
    f: &'g Function,
    a: &'g Liveness,
    cfg: &'g Cfg,
    t: &'g mut Tables,
    residue: Residue,
    /// Emitting a fault block: not counted in `residue`.
    in_fault: bool,
    /// Scratch locals.
    tmp_i32: u32,
    /// The thread's call depth before a call (see `call_depth_enter`).
    depth_local: u32,
    /// Labels open at the current point of the body (blocks, loops, ifs).
    open_labels: u32,
    /// The faulting instruction's address, for the shared fault blocks.
    fault_eip: u32,
    /// State a preemption check reloads after the host's answer.
    reload_after: StateMask,
    /// Scratch for the store-map byte in code-write checks.
    tmp_map: u32,
    smc_pending: u32,
    /// What code the guest can write looks at when it runs in parallel with
    /// other code (see `written_marks`).
    own_marks: Vec<(u32, u64)>,
    /// `CodegenConfig::smc_record`, in a function it applies to.
    smc_record: bool,
    /// The entry in `StoreSpans` of the current store.
    record_span: Option<(i32, i32)>,
    tmp_i32b: u32,
    /// Protected mode: the page cache.
    page_tlb: u32,
    /// Protected mode, for accesses the host may have to serve: whether it
    /// does, and the address.
    mmio_access: u32,
    mmio_address: u32,
    tmp_i64: u32,
    tmp_i64b: u32,
    /// Scratch address in the memory's address type.
    tmp_ma: u32,
    /// The block to go to in the irreducible fallback, otherwise the rounds
    /// a short loop has left (see `Polls`).
    label_local: u32,
    lifted: Lifted,
    osr_reentry: Option<osr::Reentry>,
    /// Whether blocks nest as in the dominator tree, instead of inside the
    /// dispatch loop of the irreducible fallback, whose label this is.
    structured: bool,
    dispatch_label: u32,
    cur_block: BlockId,
    /// The dirty state at the instructions left to the next use. They write
    /// temporaries: it is the same for all of them.
    deferred_dirty: StateMask,
    /// Counts blocks and definitions as they are emitted, and its value at the
    /// start of the current block: what tells whether a fact or alias found
    /// earlier still holds.
    now: u32,
    block_start: u32,
    /// Inside a run emitted by `pc_region`: whether this copy rounds x87 results
    /// to 24 bits.
    pc_mode: Option<bool>,
    /// Scratch for `round_significand24`: a binary32 value and a value's bits.
    rounding: Option<(u32, u32)>,
}

impl<'g, 'a> FnGen<'g, 'a> {
    fn new(
        m: &'g ModuleGen<'a>,
        f: &'g Function,
        a: &'g Liveness,
        cfg: &'g Cfg,
        t: &'g mut Tables,
        lifted: Lifted,
        osr_reentry: Option<osr::Reentry>,
    ) -> Self {
        t.out.clear();
        t.calls.clear();
        t.trap_sites.clear();
        t.unlikely.clear();
        t.last_set = None;
        t.fault_blocks.clear();
        t.facts.clear();
        t.alias.clear();
        debug_assert!(t.expression.is_empty() && t.steps.is_empty());
        let mut g = FnGen {
            m,
            f,
            a,
            cfg,
            t,
            residue: Residue::default(),
            in_fault: false,
            tmp_i32: 0,
            depth_local: 0,
            open_labels: 0,
            fault_eip: 0,
            tmp_map: 0,
            smc_pending: UNASSIGNED,
            own_marks: vec![],
            smc_record: m.cfg.smc_checks && m.cfg.smc_record && f.mode == Mode::X86 && !m.cfg.mem64,
            record_span: None,
            tmp_i32b: 0,
            reload_after: 0,
            page_tlb: UNASSIGNED,
            mmio_access: UNASSIGNED,
            mmio_address: UNASSIGNED,
            tmp_i64: 0,
            tmp_i64b: UNASSIGNED,
            tmp_ma: UNASSIGNED,
            label_local: 0,
            lifted,
            osr_reentry,
            structured: true,
            dispatch_label: 0,
            cur_block: 0,
            deferred_dirty: 0,
            now: 0,
            block_start: 0,
            pc_mode: None,
            rounding: None,
        };
        let mut regs = std::mem::take(&mut g.t.regs);
        let write_backs = WriteBacks {
            last: |b| g.last_write_back(b),
            checks: m.cfg.mem_checks && !m.cfg.mem_traps,
        };
        regs.assign(f, a.global(), write_backs);
        g.t.regs = regs;
        g.bound_values();
        let occurs = g.t.regs.occurs;
        g.tmp_i32 = g.new_local(ValType::I32);
        if occurs.calls {
            g.depth_local = g.new_local(ValType::I32);
        }
        g.fault_eip = g.new_local(m.code_type());
        g.tmp_map = g.new_local(ValType::I32);
        if m.cfg.smc_deopt && f.mode == Mode::X86 && !m.cfg.mem64 {
            g.smc_pending = g.new_local(ValType::I32);
            if f.parallel {
                g.own_marks = written_marks(f);
            }
        }
        g.tmp_i32b = g.new_local(ValType::I32);
        if m.walks_pages() {
            g.page_tlb = g.new_local(ValType::I32);
        }
        if m.has_mmio() {
            g.mmio_access = g.new_local(ValType::I32);
            g.mmio_address = g.new_local(ValType::I32);
        }
        g.tmp_i64 = g.new_local(ValType::I64);
        // Scratch for 64-bit addresses, only in code that has them (keeps
        // 32-bit output unchanged).
        let wide = f.mode == Mode::X64 || m.cfg.mem64;
        if wide {
            g.tmp_i64b = g.new_local(ValType::I64);
        }
        g.label_local = g.new_local(ValType::I32);
        if wide {
            g.tmp_ma = g.new_local(m.addr_type());
        }
        g
    }

    fn new_local(&mut self, t: ValType) -> u32 {
        self.t.regs.locals.add(t)
    }

    /// The function's code: its body wrapped in one block per fault block,
    /// innermost first, with each fault block's code after its block's end.
    fn finish(mut self) -> FunctionCode {
        let len = self.t.out.len();
        for k in 0..self.t.fault_blocks.len() {
            let (mask, code) = self.t.fault_blocks[k];
            encode::put(&mut self.t.out, &W::End);
            self.fault_block(mask, code);
        }
        encode::put(&mut self.t.out, &W::End);
        let Tables {
            out,
            head,
            regs,
            fault_blocks,
            calls,
            trap_sites,
            unlikely,
            ..
        } = self.t;
        debug_assert!(trap_sites.last().is_none_or(|s| s.at < len));
        let locals = &regs.locals.runs;
        head.clear();
        locals.len().encode(head);
        for (n, ty) in locals {
            n.encode(head);
            ty.encode(head);
        }
        for _ in &*fault_blocks {
            encode::put(head, &W::Block(BlockType::Empty));
        }
        let body = head.len();
        let code_len = body + out.len();
        let mut bytes = Vec::with_capacity(code_len + trap_sites.len() * TRAP_ROW);
        bytes.extend_from_slice(head);
        bytes.extend_from_slice(out);
        for call in &mut *calls {
            call.at += body as u32;
        }
        for at in &mut *unlikely {
            *at += body as u32;
        }
        for s in &*trap_sites {
            let (operand, disp) = match self.m.code.and_then(|c| mem_operand(c, s.eip)) {
                Some((o, d)) => (abi::trap::OPERAND | o, d),
                None => (0, 0),
            };
            let flags = operand | if s.write { abi::trap::WRITE } else { 0 };
            for field in [(body + s.at) as u32, s.eip as u32, flags, disp] {
                bytes.extend_from_slice(&field.to_le_bytes());
            }
        }
        FunctionCode {
            bytes,
            code_len,
            calls: calls.as_slice().into(),
            unlikely: unlikely.as_slice().into(),
            needs: self.lifted.needs,
            residue: self.residue,
        }
    }

    fn count(&mut self, event: Event, amount: i32) {
        #[cfg(feature = "event-counters")]
        if self.f.mode == Mode::X86 && amount != 0 {
            let offset = cpu::EVENT_COUNTERS + 4 * event as u32;
            self.emit(W::LocalGet(0));
            self.emit(W::LocalGet(0));
            self.emit(W::I32Load(memarg(offset, 2)));
            self.emit(W::I32Const(amount));
            self.emit(W::I32Add);
            self.emit(W::I32Store(memarg(offset, 2)));
        }
        #[cfg(not(feature = "event-counters"))]
        let _ = (event, amount);
    }

    /// Sample after the depth check and before lookup. The event count is
    /// already incremented, so sample one occupies slot one, not slot zero.
    #[cfg(feature = "call-samples")]
    fn sample_call(&mut self, target: u32, ret: u64, dirty: StateMask, cont: BlockId) {
        if self.mem64() || self.f.mode != Mode::X86 {
            return;
        }
        let scratch = self.tmp_i32b;
        debug_assert_ne!(scratch, target);
        let offset = cpu::EVENT_COUNTERS + 4 * Event::IndirectCall as u32;
        let period = cpu::CALL_SAMPLE_PERIOD;
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(offset, 2)));
        self.emit(W::LocalTee(scratch));
        self.emit(W::I32Const((period - 1) as i32));
        self.emit(W::I32And);
        self.emit(W::I32Eqz);
        self.emit(W::If(BlockType::Empty));
        // Scale the sample number to a 16-byte offset in a single shift.
        self.emit(W::LocalGet(0));
        self.local_get(scratch);
        self.emit(W::I32Const(period.trailing_zeros() as i32 - 4));
        self.emit(W::I32ShrU);
        self.emit(W::I32Const(((cpu::CALL_SAMPLE_CAPACITY - 1) * 16) as i32));
        self.emit(W::I32And);
        self.emit(W::I32Add);
        self.local_set(scratch);
        let live = self.a.state_live_in(cont) & ALL_STATE & !opt::call_preserved(self.f);
        let masks = (dirty & 0xff) | ((live & 0xff) << 16);
        for (i, value) in [
            W::I32Const(ret as i32),
            W::LocalGet(target),
            W::I32Const(masks as i32),
            W::I32Const(self.f.entry as i32),
        ]
        .into_iter()
        .enumerate()
        {
            self.local_get(scratch);
            self.emit(value);
            self.emit(W::I32Store(memarg(cpu::CALL_SAMPLES + i as u32 * 4, 2)));
        }
        self.emit(W::End);
    }

    /// Notes an indirect call and where it goes (`CodegenConfig::record_calls`).
    fn record_call(&mut self, target: u32, ret: u64) {
        if !self.m.cfg.record_calls
            || self.m.usual_targets.contains_key(&ret)
            || self.mem64()
            || self.f.mode != Mode::X86
        {
            return;
        }
        let slot = cpu::call_target_slot(ret as u32);
        for (at, value) in [
            (slot, W::I32Const(ret as i32)),
            (slot + 4, W::LocalGet(target)),
        ] {
            self.emit(W::LocalGet(0));
            self.emit(value);
            self.emit(W::I32Store(memarg(at, 2)));
        }
    }

    /// Lets the instruction before leave its value on the stack as well, if it
    /// is the `local.set` of `local`. An engine generates the same code for
    /// both forms, but V8 inlines by the length of a body.
    #[inline(always)]
    fn keep_last_set(&mut self, local: u32) -> bool {
        match self.t.last_set.take() {
            Some((at, end, set)) if (end, set) == (self.t.out.len(), local) => {
                self.t.out[at] = encode::LOCAL_TEE;
                true
            }
            _ => false,
        }
    }

    /// Pushes the address `v`, which the code of its use reads nowhere else.
    /// If the instruction before puts it into its local, it stays on the
    /// stack instead, unless something else uses it.
    fn get_address(&mut self, v: V, local: u32) {
        let vreg = &self.t.regs.vregs[v as usize];
        match self.t.last_set {
            Some((at, end, set))
                if vreg.used_once
                    && vreg.local == local
                    && (end, set) == (self.t.out.len(), local) =>
            {
                self.t.last_set = None;
                self.t.out.truncate(at);
            }
            _ => self.local_get(local),
        }
    }

    fn local_get(&mut self, local: u32) {
        if !self.keep_last_set(local) {
            encode::put(&mut self.t.out, &W::LocalGet(local));
        }
    }

    fn local_set(&mut self, local: u32) {
        let at = self.t.out.len();
        encode::put(&mut self.t.out, &W::LocalSet(local));
        self.t.last_set = Some((at, self.t.out.len(), local));
    }

    /// Emits `i`, which owns no memory (see `branch_table`).
    #[inline(always)]
    fn emit(&mut self, i: W<'static>) {
        match i {
            W::Block(_) | W::Loop(_) | W::If(_) => self.open_labels += 1,
            W::End => self.open_labels -= 1,
            _ => {}
        }
        encode::put(&mut self.t.out, &i);
        // Dropping it would first find out that there is nothing to free.
        std::mem::forget(i);
    }

    /// An `if` whose code hardly ever runs: checks that fail, calls to the
    /// host.
    fn if_unlikely(&mut self) {
        self.if_unlikely_to(BlockType::Empty);
    }

    fn if_unlikely_to(&mut self, result: BlockType) {
        self.t.unlikely.push(self.t.out.len() as u32);
        self.emit(W::If(result));
    }

    /// Emits a call or, with `tail`, a tail call.
    fn call(&mut self, callee: Callee, tail: bool) {
        encode::unnumbered_call(&mut self.t.out, tail);
        let at = self.t.out.len() as u32;
        self.t.calls.push(Call { at, callee });
    }

    fn call_helper(&mut self, h: Helper) {
        let position = self.lifted.needs.helper_position(h);
        self.call(Callee::Helper(position), false);
    }

    fn call_native(&mut self, name: &str, tail: bool) {
        let position = self.lifted.needs.native_position(name);
        self.call(Callee::Native(position), tail);
    }

    fn branch_table(&mut self, labels: &[u32], default: u32) {
        let table = W::BrTable(Cow::Borrowed(labels), default);
        encode::put(&mut self.t.out, &table);
    }

    fn local_of(&self, v: V) -> u32 {
        self.t.regs.vregs[v as usize].local
    }

    fn get(&mut self, v: V) {
        let vreg = &self.t.regs.vregs[v as usize];
        if vreg.deferred != NOT_DEFERRED {
            return self.expression(v);
        }
        debug_assert!(vreg.local != UNASSIGNED, "vreg {v} has no local");
        let l = vreg.local;
        self.local_get(l);
    }

    /// Emits the deferred value `v` and those it is made of. They can be all
    /// of a long block, so what is left of them is kept on the heap.
    fn expression(&mut self, v: V) {
        let block = &self.f.blocks[self.cur_block as usize];
        debug_assert!(self.t.expression.is_empty());
        self.t.expression.push(Part::Value(v));
        while let Some(part) = self.t.expression.pop() {
            let v = match part {
                Part::Value(v) => v,
                Part::Operation(k) => {
                    self.operation(&block.insts[k as usize].op);
                    continue;
                }
            };
            let k = self.t.regs.vregs[v as usize].deferred;
            if k == NOT_DEFERRED {
                self.get(v);
                continue;
            }
            let inst = &block.insts[k as usize];
            let mut buf = [0; 3];
            match in_order(&inst.op, &mut buf) {
                Some(operands) => {
                    self.t.expression.push(Part::Operation(k));
                    let operands = operands.iter().rev().map(|&v| Part::Value(v));
                    self.t.expression.extend(operands);
                }
                None => self.inst_value(inst, self.deferred_dirty, true),
            }
        }
    }

    /// Emits what `op` does with its operands, if it reads them in order.
    fn operation(&mut self, op: &Op) {
        match op {
            Op::Bin(op, ..) => self.emit(bin_instr(*op)),
            Op::Un(op, _) => self.emit(un_instr(*op)),
            Op::Select { .. } => self.emit(W::Select),
            _ => {}
        }
    }

    fn set(&mut self, v: V) {
        let l = self.local_of(v);
        self.local_set(l);
    }

    // ---- State write-back ----------------------------------------------------

    fn sync(&mut self, mask: StateMask) {
        let (mut stores, mut flags) = (0, 0);
        for v in state_vregs(mask) {
            if self.local_of(v) == UNASSIGNED {
                continue;
            }
            stores += 1;
            flags += i32::from(FLAG_STATE.contains(&v));
            if !self.in_fault {
                self.residue.state_stores += 1;
                if FLAG_STATE.contains(&v) {
                    self.residue.flag_stores += 1;
                }
            }
            let (off, ty) = self.f.state_home(v).unwrap();
            self.emit(W::LocalGet(0));
            self.get(v);
            match (ty, state_home_size(v, self.f.mode)) {
                (Ty::V128, _) => self.emit(W::V128Store(memarg(off, 4))),
                (Ty::I64, _) => self.emit(W::I64Store(memarg(off, 3))),
                (_, 2) => self.emit(W::I32Store16(memarg(off, 1))),
                (_, 1) => self.emit(W::I32Store8(memarg(off, 0))),
                _ => self.emit(W::I32Store(memarg(off, 2))),
            }
        }
        self.count(Event::StateStore, stores);
        self.count(Event::FlagStore, flags);
    }

    /// The state block `b` writes back before it leaves the function or calls
    /// another, as far as no code reads its locals after that.
    fn last_write_back(&self, b: BlockId) -> StateMask {
        let f = self.f;
        if f.protected || f.mode != Mode::X86 || self.mem64() {
            return 0;
        }
        if let Some(reentry) = &self.osr_reentry {
            if reentry.latches.contains(&b) {
                return 0;
            }
        }
        let block = &f.blocks[b as usize];
        let kept = match block.term {
            Term::Ret(_) | Term::JmpInd(..) | Term::Native(_) => 0,
            Term::Exit(addr) if addr > block.addr => 0,
            Term::Call { cont, .. } if !self.retreats(b, cont) => {
                self.a.state_live_in(cont) & opt::call_preserved(f)
            }
            _ => return 0,
        };
        self.a.dirty_end(b) & self.cfg.sync(f, b) & !kept
    }

    /// The write-back at the end of block `b`.
    fn write_back(&mut self, b: BlockId, mask: StateMask) {
        self.t.regs.write_back(b, true);
        self.sync(mask);
        self.t.regs.write_back(b, false);
    }

    fn reload(&mut self, mask: StateMask) {
        let mut loads = 0;
        for v in state_vregs(mask) {
            if self.local_of(v) == UNASSIGNED {
                continue;
            }
            if !self.in_fault {
                self.residue.state_loads += 1;
            }
            let (off, ty) = self.f.state_home(v).unwrap();
            self.emit(W::LocalGet(0));
            match (ty, state_home_size(v, self.f.mode)) {
                (Ty::V128, _) => self.emit(W::V128Load(memarg(off, 4))),
                (Ty::I64, _) => self.emit(W::I64Load(memarg(off, 3))),
                (_, 2) => self.emit(W::I32Load16U(memarg(off, 1))),
                (_, 1) => self.emit(W::I32Load8U(memarg(off, 0))),
                _ => self.emit(W::I32Load(memarg(off, 2))),
            }
            self.set(v);
            loads += 1;
        }
        self.count(Event::StateLoad, loads);
    }

    /// Lab: 1 x87 after calls, 2 x87 at the entry, 4 esp, 8 ebx ebp esi edi.
    const EXPECT: u32 = match option_env!("WWT_EXPECT") {
        Some(s) => s.as_bytes()[0] as u32 - 65,
        None => 0,
    };

    /// The stack top that the code from block `b` on expects, by its first use of it.
    fn expected_top(&self, b: BlockId) -> Option<i32> {
        let (mut seen, mut todo) = (vec![b], vec![b]);
        while let Some(b) = todo.pop() {
            let block = &self.f.blocks[b as usize];
            for inst in &block.insts {
                match inst.op {
                    Op::Bin(BinOp::I32Sub, FPU_TOP, _) => return Some(0),
                    Op::Bin(_, FPU_TOP, _) | Op::Bin(_, _, FPU_TOP) => return Some(7),
                    Op::Copy(FPU_TOP) => return None,
                    _ if inst.dst == Some(FPU_TOP) => return None,
                    _ => {}
                }
            }
            if !matches!(block.term, Term::Call { .. }) && seen.len() < 16 {
                for s in block.term.successors() {
                    if !seen.contains(&s) {
                        seen.push(s);
                        todo.push(s);
                    }
                }
            }
        }
        None
    }

    /// Loads the state `mask` where block `b` begins, after a call or at the function's entry.
    fn reload_expected(&mut self, mask: StateMask, b: BlockId, after_call: bool) {
        let bit = |v: V| (1 as StateMask) << v;
        if self.f.mode != Mode::X86 || self.f.protected || self.mem64() {
            return self.reload(mask);
        }
        let x87 = bit(FPU_TOP) | bit(FPU_TAG) | bit(FPU_I64_VALID);
        let mut rest = mask;
        if Self::EXPECT & if after_call { 1 } else { 2 } != 0 && mask & x87 != 0 {
            if let Some(top) = self.expected_top(b) {
                for (v, expected) in [
                    (FPU_TOP, top),
                    (FPU_TAG, if top == 7 { 0x80 } else { 0 }),
                    (FPU_I64_VALID, 0),
                ] {
                    if mask & bit(v) != 0 && self.local_of(v) != UNASSIGNED {
                        rest &= !bit(v);
                        self.reload(bit(v));
                        self.get(v);
                        self.emit(W::I32Const(expected));
                        self.emit(W::I32Eq);
                        self.emit(W::If(BlockType::Empty));
                        self.emit(W::I32Const(expected));
                        self.set(v);
                        self.emit(W::End);
                    }
                }
            }
        }
        if after_call {
            for v in [ESP, EBX, EBP, ESI, EDI] {
                let on = if v == ESP { 4 } else { 8 };
                if Self::EXPECT & on == 0 || mask & bit(v) == 0 || self.local_of(v) == UNASSIGNED {
                    continue;
                }
                rest &= !bit(v);
                let (home, _) = self.f.state_home(v).unwrap();
                if v == ESP {
                    self.get(v);
                    self.emit(W::I32Const(4));
                    self.emit(W::I32Add);
                    self.set(v);
                }
                self.emit(W::LocalGet(0));
                self.emit(W::I32Load(memarg(home, 2)));
                self.emit(W::LocalTee(self.tmp_i32));
                self.get(v);
                self.emit(W::I32Ne);
                self.if_unlikely();
                self.local_get(self.tmp_i32);
                self.set(v);
                self.emit(W::End);
            }
        }
        self.reload(rest);
    }

    fn code64(&self) -> bool {
        self.m.code64
    }

    /// A scratch local of the code address type.
    fn tmp_code(&self) -> u32 {
        if self.code64() {
            self.tmp_i64
        } else {
            self.tmp_i32
        }
    }

    /// Pushes the code address `a`.
    fn code_const(&mut self, a: u64) {
        if self.code64() {
            self.emit(W::I64Const(a as i64));
        } else {
            self.emit(W::I32Const(a as i32));
        }
    }

    /// Whether a thread that leaves at `resume` may be on its way to a loop
    /// header (see `osr`).
    fn may_reenter(&self, resume: u64) -> bool {
        self.osr_reentry.is_some() && resume == self.f.entry
    }

    /// Pushes the address at which a thread that leaves at `resume` goes on.
    fn resume_address(&mut self, resume: u64) {
        self.code_const(resume);
        if self.may_reenter(resume) {
            self.emit(W::LocalGet(0));
            self.emit(W::I32Load(memarg(cpu::RESUME, 2)));
            if self.code64() {
                self.emit(W::I64ExtendI32S);
                self.emit(W::I64Add);
            } else {
                self.emit(W::I32Add);
            }
        }
    }

    /// Where the thread leaves for `resume_address`: the next function
    /// entered on the CPU starts at its beginning.
    fn leave_reentry(&mut self, resume: u64) {
        if self.may_reenter(resume) {
            self.emit(W::LocalGet(0));
            self.emit(W::I32Const(0));
            self.emit(W::I32Store(memarg(cpu::RESUME, 2)));
        }
    }

    /// Pushes vreg `v` as a code address. With 32-bit code addresses a
    /// 64-bit value above 4 GB becomes 0, which faults in the dispatcher.
    fn get_code(&mut self, v: V) {
        self.get(v);
        match (self.f.ty(v), self.code64()) {
            (Ty::I32, true) => self.emit(W::I64ExtendI32U),
            (Ty::I64, false) => {
                self.emit(W::LocalTee(self.tmp_i64));
                self.emit(W::I32WrapI64);
                self.emit(W::I32Const(0));
                self.local_get(self.tmp_i64);
                self.emit(W::I64Const(32));
                self.emit(W::I64ShrU);
                self.emit(W::I64Eqz);
                self.emit(W::Select);
            }
            _ => {}
        }
    }

    /// Stores the code address on the stack (after the CPU pointer) as eip.
    fn store_eip(&mut self) {
        if self.code64() {
            self.emit(W::I64Store(memarg(cpu64::RIP, 3)));
        } else {
            self.emit(W::I32Store(memarg(cpu::EIP, 2)));
        }
    }

    /// The local holding the fault information for `raise`: `tmp_i32b`, or
    /// `tmp_i64b` for 64-bit code.
    fn fault_info(&self) -> u32 {
        if self.code64() {
            self.tmp_i64b
        } else {
            self.tmp_i32b
        }
    }

    /// Sets the fault information from the value of type `t` on the stack.
    fn set_fault_info(&mut self, t: Ty) {
        if self.code64() {
            if t == Ty::I32 {
                self.emit(W::I64ExtendI32U);
            }
        } else if t == Ty::I64 {
            self.emit(W::I32WrapI64);
        }
        self.local_set(self.fault_info());
    }

    /// Raises a fault: branches to the function's shared fault block for
    /// this state mask and code, which writes back `mask`, records eip and
    /// calls the host. Sharing these blocks (one per distinct mask and code,
    /// instead of a copy at every check) makes modules 10-15% smaller,
    /// which shortens compilation. The fault blocks wrap the body
    /// (see `run`); block k is `open_labels + k` labels out. The
    /// address/info value must already be in `fault_info()`.
    fn raise(&mut self, mask: StateMask, code: u32, eip: u64) {
        let k = match self
            .t
            .fault_blocks
            .iter()
            .position(|&(m, c)| m == mask && c == code)
        {
            Some(k) => k,
            None => {
                self.t.fault_blocks.push((mask, code));
                self.t.fault_blocks.len() - 1
            }
        } as u32;
        self.code_const(eip);
        self.local_set(self.fault_eip);
        self.emit(W::Br(self.open_labels + k));
    }

    /// The code of a shared fault block: writes back `mask`, records eip
    /// and calls the host, which returns where to continue (a Windows
    /// exception dispatcher, with the guest stack set up for it).
    fn fault_block(&mut self, mask: StateMask, code: u32) {
        self.count(Event::Fault, 1);
        self.in_fault = true;
        self.sync(mask);
        self.emit(W::LocalGet(0));
        self.local_get(self.fault_eip);
        self.store_eip();
        let info = if code == fault::PORT_OUT32 {
            self.port_out32()
        } else {
            self.fault_info()
        };
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(code as i32));
        self.local_get(self.fault_eip);
        self.local_get(info);
        self.emit(W::Call(F_FAULT));
        self.emit(W::Return);
    }

    /// At `out dx, eax`: has the host's WebAssembly function complete it, and
    /// goes on after it. Returns the local with the fault information for when
    /// that declined, which changed nothing.
    fn port_out32(&mut self) -> u32 {
        let answer = self.tmp_i32;
        self.emit(W::GlobalGet(G_HLE_OUT32_CONFIG));
        self.emit(W::LocalGet(0));
        self.emit(W::Call(F_FIRST_OPTIONAL + u32::from(self.m.has_mmio())));
        self.emit(W::LocalTee(answer));
        self.emit(W::I32Const(1));
        self.emit(W::I32Eq);
        self.emit(W::If(BlockType::Empty));
        self.local_get(self.fault_eip);
        self.emit(W::I32Const(1));
        self.emit(W::I32Add);
        self.local_set(self.tmp_i32b);
        self.call_lookup(self.tmp_i32b, true);
        self.emit(W::End);
        answer
    }

    // ---- Lookup --------------------------------------------------------------

    /// With the value on the stack as an index into one of the runtime's
    /// tables (`global` names its base), returns the memory offset to
    /// access it with: the table's constant address when the guest limit is
    /// known at translation time, else 0 after adding the imported base.
    fn native_table(&mut self, global: u32) -> u32 {
        match self.m.cfg.guest_limit {
            Some(l) if !self.mem64() => {
                let off = match global {
                    G_LOOKUP_L1 => native_layout::LOOKUP_L1,
                    G_ZERO_L2 => native_layout::ZERO_L2,
                    _ => native_layout::STORE_MAP,
                };
                l + off
            }
            _ => {
                self.emit(W::GlobalGet(global));
                self.emit(if self.mem64() { W::I64Add } else { W::I32Add });
                0
            }
        }
    }

    /// Pushes the table index for the address in local `t`.
    fn lookup_index(&mut self, t: u32) {
        if self.code64() {
            // page = min(t >> 12, code_pages); L1 entries are 8-byte
            // pointers to the L2 pages.
            self.emit(W::GlobalGet(G_LOOKUP_L1));
            self.local_get(t);
            self.emit(W::I64Const(12));
            self.emit(W::I64ShrU);
            self.emit(W::LocalTee(self.tmp_i64b));
            self.emit(W::GlobalGet(G_CODE_PAGES));
            self.local_get(self.tmp_i64b);
            self.emit(W::GlobalGet(G_CODE_PAGES));
            self.emit(W::I64LtU);
            self.emit(W::Select);
            self.emit(W::I64Const(3));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::I64Load(memarg(0, 3)));
            self.local_get(t);
            self.emit(W::I64Const(0xfff));
            self.emit(W::I64And);
            self.emit(W::I64Const(2));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::I32Load(memarg(0, 2)));
            return;
        }
        if self.mem64() {
            // L1 entries are 8-byte pointers to the L2 pages.
            self.emit(W::GlobalGet(G_LOOKUP_L1));
            self.local_get(t);
            self.emit(W::I32Const(12));
            self.emit(W::I32ShrU);
            self.emit(W::I64ExtendI32U);
            self.emit(W::I64Const(3));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::I64Load(memarg(0, 3)));
            self.local_get(t);
            self.emit(W::I32Const(0xfff));
            self.emit(W::I32And);
            self.emit(W::I32Const(2));
            self.emit(W::I32Shl);
            self.emit(W::I64ExtendI32U);
            self.emit(W::I64Add);
            self.emit(W::I32Load(memarg(0, 2)));
            return;
        }
        self.local_get(t);
        self.emit(W::I32Const(12));
        self.emit(W::I32ShrU);
        self.emit(W::I32Const(2));
        self.emit(W::I32Shl);
        let o = self.native_table(G_LOOKUP_L1);
        self.emit(W::I32Load(memarg(o, 2)));
        self.local_get(t);
        self.emit(W::I32Const(0xfff));
        self.emit(W::I32And);
        self.emit(W::I32Const(2));
        self.emit(W::I32Shl);
        self.emit(W::I32Add);
        self.emit(W::I32Load(memarg(0, 2)));
    }

    /// Calls (or tail-calls) the x86 address in local `t` through the table.
    /// Before a call that nests a WebAssembly call: past `MAX_CALL_DEPTH`
    /// nested calls, leaves with the callee's address instead, so the
    /// frames unwind to the dispatch loop, which calls it from there (the
    /// state is written back and the return address is on the guest
    /// stack). Deep guest recursion then fits the WebAssembly stack.
    fn call_depth_enter(&mut self, target: &CallTarget) {
        let d = self.depth_local;
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::CALL_DEPTH, 2)));
        self.emit(W::LocalTee(d));
        self.emit(W::I32Const(MAX_CALL_DEPTH as i32));
        self.emit(W::I32GeU);
        self.if_unlikely();
        match target {
            CallTarget::Direct(addr) => self.code_const(*addr),
            CallTarget::Indirect(v) => self.get_code(*v),
        }
        self.emit(W::Return);
        self.emit(W::End);
        self.emit(W::LocalGet(0));
        self.local_get(d);
        self.emit(W::I32Const(1));
        self.emit(W::I32Add);
        self.emit(W::I32Store(memarg(cpu::CALL_DEPTH, 2)));
    }

    /// After the call: the depth from before it (also right when frames
    /// below unwound without restoring theirs).
    fn call_depth_leave(&mut self) {
        self.emit(W::LocalGet(0));
        self.local_get(self.depth_local);
        self.emit(W::I32Store(memarg(cpu::CALL_DEPTH, 2)));
    }

    fn call_lookup(&mut self, t: u32, tail: bool) {
        if tail {
            self.count(Event::TailLookup, 1);
        }
        self.residue.lookups += 1;
        self.emit(W::LocalGet(0));
        self.local_get(t);
        self.store_eip();
        self.emit(W::LocalGet(0));
        self.lookup_index(t);
        if tail {
            self.emit(W::ReturnCallIndirect {
                type_index: T_FN,
                table_index: 0,
            });
        } else {
            self.emit(W::CallIndirect {
                type_index: T_FN,
                table_index: 0,
            });
        }
    }

    // ---- Structure -----------------------------------------------------------

    fn run(&mut self) {
        let f = self.f;
        self.find_labels();
        self.count(Event::Entry, 1);
        if f.protected {
            // Code can go round through functions without a loop in any.
            self.preempt_at(f.entry, 0);
        } else {
            self.smc_poll(f.entry);
        }
        // Entry: load live state.
        let live = self.a.state_live_in(0) & ALL_STATE;
        self.reload_expected(live, 0, false);
        if self.cfg.reducible {
            self.t.steps.push(BodyStep::Block(0));
            self.emit_body();
        } else {
            self.structured = false;
            self.dispatch_loop();
        }
        self.emit(W::Unreachable);
    }

    /// Finds the loop headers and merge blocks.
    fn find_labels(&mut self) {
        let cfg = self.cfg;
        let blocks = &mut self.t.blocks;
        blocks.clear();
        blocks.resize(
            self.f.blocks.len(),
            BlockState {
                loop_header: false,
                polls: Polls::Always,
                merge: false,
                emitted: false,
                loop_label: 0,
                merge_label: 0,
                around_label: 0,
                last_merge: NO_BLOCK,
                previous_merge: NO_BLOCK,
            },
        );
        for (i, &b) in cfg.order.iter().enumerate() {
            let mut forward = 0;
            for &p in cfg.preds(b) {
                match cfg.pos[p as usize] {
                    at if (at as usize) < i => forward += 1,
                    at => blocks[b as usize].loop_header |= at != UNREACHED,
                }
            }
            blocks[b as usize].merge |= forward >= 2;
            if let Term::Switch { targets, .. } = &self.f.blocks[b as usize].term {
                for &t in targets {
                    blocks[t as usize].merge = true;
                }
            }
        }
        for &b in &cfg.order[1..] {
            if blocks[b as usize].merge {
                let d = cfg.idom(b) as usize;
                blocks[b as usize].previous_merge = blocks[d].last_merge;
                blocks[d].last_merge = b;
            }
        }
        if cfg.reducible && !self.f.protected {
            for &h in &cfg.order {
                if self.t.blocks[h as usize].loop_header && self.is_short_loop(h) {
                    self.t.blocks[h as usize].polls = self.short_loop_polls(h);
                }
            }
        }
    }

    /// Whether the loop at `h` has few instructions and neither a loop nor a
    /// call in it, so that a round cannot take long. A string instruction with
    /// a `rep` prefix has a loop.
    fn is_short_loop(&self, h: BlockId) -> bool {
        let mut body: Vec<BlockId> = vec![h];
        let mut size = 0;
        let mut at = 0;
        while let Some(&b) = body.get(at) {
            at += 1;
            let block = &self.f.blocks[b as usize];
            size += block.insts.len() + 1;
            if size > SHORT_LOOP
                || matches!(block.term, Term::Call { .. })
                || (b != h && self.t.blocks[b as usize].loop_header)
            {
                return false;
            }
            for &p in self.cfg.preds(b) {
                if self.cfg.is_reachable(p) && (b != h || self.retreats(p, h)) && !body.contains(&p)
                {
                    body.push(p);
                }
            }
        }
        true
    }

    fn short_loop_polls(&self, h: BlockId) -> Polls {
        let mut edges = self.cfg.retreating_into(h);
        if edges.any(|p| self.is_reentry_poll(p)) {
            Polls::Reentry
        } else if self
            .cfg
            .retreating_into(h)
            .any(|p| self.resume_block(p, h).is_some())
        {
            Polls::Counted
        } else {
            Polls::Always
        }
    }

    /// Whether `b` looks at the slice deadline for a loop with a re-entry
    /// point.
    fn is_reentry_poll(&self, b: BlockId) -> bool {
        self.osr_reentry
            .as_ref()
            .is_some_and(|reentry| reentry.latches.contains(&b))
    }

    fn emit_body(&mut self) {
        // Keep pending control flow on the heap: a deep dominator tree can
        // exhaust the browser's Wasm call stack during translation.
        while let Some(step) = self.t.steps.pop() {
            match step {
                BodyStep::Block(x) => self.enter_block(x),
                BodyStep::Branch(src, tgt) => self.do_branch(src, tgt),
                BodyStep::Else => self.emit(W::Else),
                BodyStep::End => self.emit(W::End),
                BodyStep::RestoreScope { facts, aliases } => self.restore_scope(facts, aliases),
            }
        }
    }

    /// Forgets the facts and aliases after the first `facts` and `aliases`.
    fn restore_scope(&mut self, facts: usize, aliases: usize) {
        for fact in self.t.facts.drain(facts..).rev() {
            self.t.regs.vregs[fact.root as usize].fact = fact.previous;
        }
        for alias in self.t.alias.drain(aliases..).rev() {
            self.t.regs.vregs[alias.v as usize].alias = alias.previous;
        }
    }

    fn enter_block(&mut self, x: BlockId) {
        let state = &mut self.t.blocks[x as usize];
        assert!(!state.emitted, "block emitted twice");
        state.emitted = true;
        let (loop_header, mut merge) = (state.loop_header, state.last_merge);
        // Facts established in x hold through its dominated descendants.
        self.t.steps.push(BodyStep::RestoreScope {
            facts: self.t.facts.len(),
            aliases: self.t.alias.len(),
        });
        if loop_header {
            let polls = self.t.blocks[x as usize].polls;
            if polls != Polls::Always {
                self.emit(W::Loop(BlockType::Empty));
                self.t.blocks[x as usize].around_label = self.open_labels;
                self.t.steps.push(BodyStep::End);
            }
            if polls == Polls::Counted {
                self.emit(W::I32Const(ROUNDS));
                self.local_set(self.label_local);
            }
            self.emit(W::Loop(BlockType::Empty));
            self.t.blocks[x as usize].loop_label = self.open_labels;
            self.t.steps.push(BodyStep::End);
        }
        // Open the merge labels outside-in, last in reverse postorder first.
        // Each target is visited after closing its label, with the innermost
        // target visited first.
        while merge != NO_BLOCK {
            self.emit(W::Block(BlockType::Empty));
            let state = &mut self.t.blocks[merge as usize];
            state.merge_label = self.open_labels;
            self.t.steps.push(BodyStep::Block(merge));
            self.t.steps.push(BodyStep::End);
            merge = state.previous_merge;
        }
        self.block_body(x);
        self.terminator(x);
    }

    /// Whether an edge from `src` to `tgt` does not go forward.
    fn retreats(&self, src: BlockId, tgt: BlockId) -> bool {
        self.cfg.pos[tgt as usize] <= self.cfg.pos[src as usize]
    }

    /// The label to branch to for the edge from `src` to `tgt`, which is a
    /// loop header or a merge block.
    fn label(&self, src: BlockId, tgt: BlockId) -> u32 {
        let state = &self.t.blocks[tgt as usize];
        let opened = if self.retreats(src, tgt) {
            state.loop_label
        } else {
            state.merge_label
        };
        assert!(opened != 0, "no label for the edge from {src} to {tgt}");
        self.open_labels - opened
    }

    /// At a loop's back edge: once the thread's slice deadline has passed,
    /// writes the state back and asks the host whether to switch threads;
    /// if so, the loop's frames return the yield address and the thread
    /// resumes at the loop header later. Two loads and a compare otherwise.
    fn preempt_check(&mut self, src: BlockId, tgt: BlockId) {
        let Some(resume) = self.resume_block(src, tgt) else {
            return;
        };
        let dirty = self.a.dirty_end(src) & opt::resume_sync(self.f, resume);
        self.reload_after = self.a.state_live_in(tgt) & ALL_STATE;
        self.preempt_at(self.f.blocks[resume as usize].addr, dirty);
        self.reload_after = 0;
    }

    fn preempt_at(&mut self, resume: u64, dirty: StateMask) {
        self.count(Event::PreemptPoll, 1);
        if self.f.protected {
            // The slice is a number of instructions. Their count can wrap
            // around within one.
            if dirty & opt::state_bit(RETIRED) != 0 {
                self.get(RETIRED);
            } else {
                self.emit(W::LocalGet(0));
                self.emit(W::I32Load(memarg(cpu::RETIRED_INSNS, 2)));
            }
            self.emit(W::LocalGet(0));
            self.emit(W::I32Load(memarg(cpu::PREEMPT_AT, 2)));
            self.emit(W::I32Sub);
            self.emit(W::I32Const(0));
            self.emit(W::I32GeS);
        } else {
            self.emit(W::GlobalGet(G_TICK));
            self.emit(W::I32Load(memarg(0, 2)));
            self.emit(W::LocalGet(0));
            self.emit(W::I32Load(memarg(cpu::PREEMPT_AT, 2)));
            self.emit(W::I32GeU);
        }
        self.if_unlikely();
        self.sync(dirty);
        self.emit(W::LocalGet(0));
        self.resume_address(resume);
        self.emit(W::Call(F_PREEMPT));
        self.emit(W::If(BlockType::Empty));
        self.leave_reentry(resume);
        self.code_const(if self.code64() {
            abi::addr::YIELD64
        } else {
            abi::addr::YIELD as u64
        });
        self.emit(W::Return);
        self.emit(W::End);
        self.reload(self.reload_after);
        self.emit(W::End);
    }

    /// The block whose x86 address a back edge continues at, where a preempted
    /// thread resumes. A block made by restructuring has none of its own: a
    /// multi-entry loop's dispatch header carries its first entry's address
    /// whichever entry the label selects, and a merged jump table's block
    /// that of one of the table jumps. An edge into one resumes at the entry
    /// it was meant for when that is known (the label setter in front of a
    /// dispatch header carries its entry's address); otherwise it gets no
    /// check.
    ///
    /// The edge must also leave a block whose dirty state the optimizer kept
    /// for it (`Cfg::preempt`): a lifted block it marked, or a label
    /// setter, whose predecessors' edges into the loop entry it marked.
    fn resume_block(&self, src: BlockId, tgt: BlockId) -> Option<BlockId> {
        let s = &self.f.blocks[src as usize];
        let moved_entry = self.osr_reentry.as_ref().map(|reentry| reentry.moved_entry);
        // OSR replaces block zero with a dispatcher. Its moved entry still
        // represents the original lifted x86 block at both ends of an edge.
        if src == 0 && moved_entry.is_some() {
            return None;
        }
        let lifted_src = if Some(src) == moved_entry {
            0
        } else {
            src as usize
        };
        if lifted_src < self.lifted.blocks {
            if self.lifted.preempt[lifted_src] == 0
                || (tgt as usize >= self.lifted.blocks && Some(tgt) != moved_entry)
            {
                return None;
            }
            return Some(tgt);
        }
        let setter = self.lifted.irreducible
            && matches!(s.term, Term::Jump(t) if t == tgt)
            && matches!(
                s.insts.as_slice(),
                [Inst {
                    dst: Some(_),
                    op: Op::Const(_),
                    ..
                }]
            );
        setter.then_some(src)
    }

    fn dispatch_branch(&mut self, src: BlockId, tgt: BlockId) {
        if self.retreats(src, tgt) {
            self.preempt_check(src, tgt);
        }
        self.emit(W::I32Const(tgt as i32));
        self.local_set(self.label_local);
        self.emit(W::Br(self.open_labels - self.dispatch_label));
    }

    fn do_branch(&mut self, src: BlockId, tgt: BlockId) {
        if !self.structured {
            self.dispatch_branch(src, tgt);
        } else if self.retreats(src, tgt) {
            self.back_edge(src, tgt);
        } else if self.t.blocks[tgt as usize].merge {
            self.emit(W::Br(self.label(src, tgt)));
        } else {
            self.t.steps.push(BodyStep::Block(tgt));
        }
    }

    fn back_edge(&mut self, src: BlockId, tgt: BlockId) {
        let BlockState {
            polls,
            around_label,
            ..
        } = self.t.blocks[tgt as usize];
        match polls {
            Polls::Always => self.preempt_check(src, tgt),
            Polls::Counted => {
                if self.resume_block(src, tgt).is_some() {
                    self.local_get(self.label_local);
                    self.emit(W::I32Const(1));
                    self.emit(W::I32Sub);
                    self.emit(W::LocalTee(self.label_local));
                    self.emit(W::I32Eqz);
                    self.if_unlikely();
                    self.preempt_check(src, tgt);
                    self.emit(W::Br(self.open_labels - around_label));
                    self.emit(W::End);
                }
            }
            Polls::Reentry => {
                if self.is_reentry_poll(src) {
                    self.emit(W::Br(self.open_labels - around_label));
                    return;
                }
            }
        }
        self.emit(W::Br(self.label(src, tgt)));
    }

    /// A non-merge successor whose code always leaves the function.
    fn is_dead_end(&self, src: BlockId, b: BlockId) -> bool {
        let state = &self.t.blocks[b as usize];
        self.structured
            && !state.merge
            && !state.loop_header
            && !self.retreats(src, b)
            && self.cfg.succs(b).is_empty()
    }

    fn terminator(&mut self, x: BlockId) {
        let f = self.f;
        let blk = &f.blocks[x as usize];
        let dirty = self.a.dirty_end(x) & self.cfg.sync(self.f, x);
        if self.is_reentry_poll(x) {
            // The synthetic latch replaced a checked x86 back edge. At this
            // point RESUME is still clear and blk.addr is the x86 loop header.
            self.preempt_at(blk.addr, self.a.dirty_end(x));
        }
        match &blk.term {
            Term::Jump(t) => self.do_branch(x, *t),
            Term::Branch { t, f, .. } if t == f => self.do_branch(x, *t),
            Term::Branch { cond, t, f } => {
                let (cond, t, f) = (*cond, *t, *f);
                let dead_end = if self.is_dead_end(x, t) {
                    Some((t, f))
                } else if self.is_dead_end(x, f) {
                    Some((f, t))
                } else {
                    None
                };
                // To a block that has a label it is one instruction.
                let jumps = |b: BlockId| {
                    self.structured && !self.retreats(x, b) && self.t.blocks[b as usize].merge
                };
                if dead_end.is_none() && (jumps(t) || jumps(f)) {
                    let (taken, next) = if jumps(t) { (t, f) } else { (f, t) };
                    self.get(cond);
                    if taken == f {
                        self.emit(W::I32Eqz);
                    }
                    self.emit(W::BrIf(self.label(x, taken)));
                    self.t.steps.push(BodyStep::Branch(x, next));
                    return;
                }
                self.get(cond);
                if dead_end.is_some_and(|(first, _)| first == f) {
                    self.emit(W::I32Eqz);
                }
                self.emit(W::If(BlockType::Empty));
                if let Some((first, next)) = dead_end {
                    self.t.steps.extend([
                        BodyStep::Branch(x, next),
                        BodyStep::End,
                        BodyStep::Block(first),
                    ]);
                } else {
                    self.t.steps.extend([
                        BodyStep::End,
                        BodyStep::Branch(x, f),
                        BodyStep::Else,
                        BodyStep::Branch(x, t),
                    ]);
                }
            }
            Term::Switch {
                index,
                targets,
                fallback,
            } => {
                self.get(*index);
                self.emit(W::I32Const(targets.len() as i32));
                self.emit(W::I32LtU);
                self.emit(W::If(BlockType::Empty));
                if self.structured {
                    let labels: Vec<u32> = targets.iter().map(|&t| self.label(x, t)).collect();
                    self.get(*index);
                    let default = labels[0];
                    self.branch_table(&labels, default);
                } else {
                    // Irreducible fallback: set the label from a table.
                    for (k, &t) in targets.iter().enumerate() {
                        self.get(*index);
                        self.emit(W::I32Const(k as i32));
                        self.emit(W::I32Eq);
                        self.emit(W::If(BlockType::Empty));
                        self.dispatch_branch(x, t);
                        self.emit(W::End);
                    }
                }
                self.emit(W::End);
                self.sync(dirty);
                self.get_code(*fallback);
                let t = self.tmp_code();
                self.local_set(t);
                self.call_lookup(t, true);
            }
            Term::Call { target, ret, cont } => {
                let (ret, cont) = (*ret, *cont);
                self.write_back(x, dirty);
                self.call_depth_enter(target);
                match target {
                    CallTarget::Direct(addr) => match self.m.direct_target(*addr) {
                        Some(callee) => {
                            self.count(Event::DirectCall, 1);
                            self.residue.calls += 1;
                            self.emit(W::LocalGet(0));
                            self.call(callee, false);
                        }
                        None => {
                            self.code_const(*addr);
                            let t = self.tmp_code();
                            self.local_set(t);
                            self.count(Event::ExternalCall, 1);
                            self.call_lookup(t, false);
                        }
                    },
                    CallTarget::Indirect(v) => {
                        self.get_code(*v);
                        let t = self.tmp_code();
                        self.local_set(t);
                        self.count(Event::IndirectCall, 1);
                        #[cfg(feature = "call-samples")]
                        self.sample_call(t, ret, dirty, cont);
                        match self.m.usual_target(ret) {
                            Some((addr, callee)) => {
                                self.local_get(t);
                                self.code_const(addr);
                                self.emit(if self.code64() { W::I64Ne } else { W::I32Ne });
                                self.if_unlikely_to(BlockType::Result(self.m.code_type()));
                                self.call_lookup(t, false);
                                self.emit(W::Else);
                                self.count(Event::DirectCall, 1);
                                self.residue.calls += 1;
                                self.emit(W::LocalGet(0));
                                self.call(callee, false);
                                self.emit(W::End);
                            }
                            None => {
                                self.record_call(t, ret);
                                self.call_lookup(t, false);
                            }
                        }
                    }
                }
                // Continue inline only if the callee returned to us.
                let t = self.tmp_code();
                self.local_set(t);
                self.call_depth_leave();
                self.local_get(t);
                self.code_const(ret);
                self.emit(if self.code64() { W::I64Ne } else { W::I32Ne });
                self.if_unlikely();
                self.local_get(t);
                self.emit(W::Return);
                self.emit(W::End);
                if !f.protected {
                    self.smc_poll(ret);
                }
                let live = self.a.state_live_in(cont) & ALL_STATE & !opt::call_preserved(self.f);
                self.reload_expected(live, cont, true);
                self.do_branch(x, cont);
            }
            Term::Exit(addr) => {
                let addr = *addr;
                // Demand translation can split a loop across modules at a
                // known code entry. Its backward exit is still a back edge.
                // (In protected mode every function's entry checks, and a loop
                // that enters its function again has just checked.)
                let checked = f.protected
                    || self
                        .osr_reentry
                        .as_ref()
                        .is_some_and(|reentry| reentry.exits.contains(&x));
                if addr <= blk.addr && !checked {
                    self.preempt_at(addr, dirty);
                }
                self.write_back(x, dirty);
                match self.m.direct_target(addr) {
                    Some(callee) => {
                        self.count(Event::DirectExit, 1);
                        self.emit(W::LocalGet(0));
                        self.call(callee, true);
                    }
                    None if abi::addr::is_for_dispatcher(addr) => {
                        self.code_const(addr);
                        self.emit(W::Return);
                    }
                    // Returning the address would unwind the callers too, and
                    // each would have to go on in its middle.
                    None => {
                        self.count(Event::ExternalExit, 1);
                        self.code_const(addr);
                        let t = self.tmp_code();
                        self.local_set(t);
                        self.call_lookup(t, true);
                    }
                }
            }
            Term::Ret(v) => {
                self.count(Event::Return, 1);
                self.write_back(x, dirty);
                self.get_code(*v);
                self.emit(W::Return);
            }
            Term::JmpInd(v, _) => {
                self.write_back(x, dirty);
                self.get_code(*v);
                let t = self.tmp_code();
                self.local_set(t);
                self.call_lookup(t, true);
            }
            Term::Fault { code, eip } => {
                self.emit(W::I32Const(0));
                self.set_fault_info(Ty::I32);
                self.raise(dirty, *code, *eip);
            }
            Term::Native(n) => {
                self.write_back(x, dirty);
                self.emit(W::LocalGet(0));
                self.call_native(n, true);
            }
            Term::NativeTry {
                name,
                args,
                fallback,
            } => {
                // Leave with the next address, or continue in the translated
                // body when the native declined (0): it changed nothing, so
                // the state in locals is still current.
                self.sync(dirty);
                self.emit(W::LocalGet(0));
                for a in args {
                    self.emit(W::I32Const(*a as i32));
                }
                self.call_native(name, false);
                self.emit(W::LocalTee(self.tmp_i32));
                self.emit(W::If(BlockType::Empty));
                self.local_get(self.tmp_i32);
                self.emit(W::Return);
                self.emit(W::End);
                self.do_branch(x, *fallback);
            }
            Term::None => self.emit(W::Unreachable),
        }
    }

    /// Fallback for irreducible control flow: a loop around a `br_table` on
    /// a label variable.
    fn dispatch_loop(&mut self) {
        let order = &self.cfg.order;
        self.emit(W::I32Const(0));
        self.local_set(self.label_local);
        self.emit(W::Loop(BlockType::Empty));
        self.dispatch_label = self.open_labels;
        for _ in order {
            self.emit(W::Block(BlockType::Empty));
        }
        // label -> case: br_table indexes by block id, the cases are in
        // reverse postorder.
        let table: Vec<u32> = (0..self.f.blocks.len() as BlockId)
            .map(|b| match self.cfg.pos[b as usize] {
                UNREACHED => 0,
                case => case,
            })
            .collect();
        self.local_get(self.label_local);
        self.branch_table(&table, 0);
        for &b in order {
            self.emit(W::End);
            self.t.blocks[b as usize].emitted = true;
            self.block_body(b);
            self.terminator(b);
            self.emit_body();
        }
        self.emit(W::End);
    }

    // ---- Instructions ----------------------------------------------------------

    fn block_body(&mut self, b: BlockId) {
        let f = self.f;
        let blk = &f.blocks[b as usize];
        // Dirty state before the current instruction.
        let mut dirty = self.a.dirty_in(b);
        self.now += 1;
        self.block_start = self.now;
        self.cur_block = b;
        if self.smc_record {
            self.t.store_spans.read(blk, &self.t.regs.vregs, f.parallel);
        }
        let regions = if self.t.regs.occurs.rounds {
            self.pc_regions(blk)
        } else {
            vec![]
        };
        let mut next = regions.iter().peekable();
        let mut k = 0;
        while k < blk.insts.len() {
            if let Some(&(first, last, single)) = next.next_if(|r| r.0 == k) {
                dirty = self.pc_region(blk, dirty, first, last, single);
                k = last + 1;
            } else {
                dirty = self.block_inst(blk, k, dirty);
                k += 1;
            }
        }
    }

    /// Emits instruction `k` of `blk` or leaves it to its use. Returns the
    /// dirty state after it.
    fn block_inst(&mut self, blk: &Block, k: usize, dirty: StateMask) -> StateMask {
        let inst = &blk.insts[k];
        if self.smc_record {
            self.record_span = self.t.store_spans.of(k);
        }
        if self.t.regs.is_deferred(self.cur_block, k) {
            self.deferred_dirty = dirty;
        } else {
            self.inst_value(inst, dirty, false);
        }
        let Some(d) = inst.dst else { return dirty };
        // Facts and aliases about the old value of `d` are void. A temporary
        // of this block with one definition had none.
        if self.t.regs.vregs[d as usize].global || !self.has_one_def(d) {
            self.now += 1;
            self.t.regs.vregs[d as usize].since = self.now;
        }
        if let Op::Bin(BinOp::I32Add, x, y) = inst.op {
            let bound = |v: V| self.t.regs.vregs[v as usize].max;
            let (root, off, range) = match (self.const_of(y), self.const_of(x)) {
                (Some(c), _) => self.resolve(x, c),
                (None, Some(c)) => self.resolve(y, c),
                // A base plus a small index (an interpreter's
                // operand field, a byte table lookup).
                _ if bound(y) <= MAX_INDEX && bound(x) > MAX_INDEX => {
                    let (root, off, range) = self.resolve(x, 0);
                    (root, off, range.saturating_add(bound(y)))
                }
                _ if bound(x) <= MAX_INDEX && bound(y) > MAX_INDEX => {
                    let (root, off, range) = self.resolve(y, 0);
                    (root, off, range.saturating_add(bound(x)))
                }
                _ => (d, 0, 0),
            };
            if root != d && range <= MAX_INDEX {
                let always = self.structured && self.has_one_def(d) && self.has_one_def(root);
                let vreg = &mut self.t.regs.vregs[d as usize];
                self.t.alias.push(Alias {
                    v: d,
                    root,
                    off,
                    range,
                    at: if always { ALWAYS } else { self.now },
                    previous: vreg.alias,
                });
                vreg.alias = self.t.alias.len() as u32;
            }
        }
        dirty | opt::state_bit(d) & ALL_STATE
    }

    fn has_one_def(&self, v: V) -> bool {
        self.t.regs.vregs[v as usize].def_block != NO_BLOCK
    }

    fn const_of(&self, v: V) -> Option<u32> {
        self.t.regs.vregs[v as usize].value
    }

    /// Runs of x87 results in `blk` whose precision-control tests all read one
    /// control-word value, as (first `RoundPc`, last `RoundPc`, the first test).
    /// A run ends where that value is redefined; runs of one are left alone.
    fn pc_regions(&self, blk: &Block) -> Vec<(usize, usize, V)> {
        let def = |v: V, before: usize| blk.insts[..before].iter().rposition(|i| i.dst == Some(v));
        // The control word a test `(cw & 0x300) == 0` reads, and where it reads it.
        let source = |single: V, at: usize| -> Option<(V, usize)> {
            let e = def(single, at)?;
            let Op::Un(UnOp::I32Eqz, m) = blk.insts[e].op else {
                return None;
            };
            let a = def(m, e)?;
            let Op::Bin(BinOp::I32And, x, c) = blk.insts[a].op else {
                return None;
            };
            (self.const_of(c) == Some(0x300)).then_some((x, a))
        };
        let mut out = vec![];
        // (first, last, first test, control word, count)
        let mut run: Option<(usize, usize, V, V, u32)> = None;
        let mut close = |run: &mut Option<(usize, usize, V, V, u32)>| {
            if let Some((first, last, single, _, n)) = run.take() {
                if n > 1 {
                    out.push((first, last, single));
                }
            }
        };
        for (k, inst) in blk.insts.iter().enumerate() {
            if let Op::RoundPc { single, .. } = inst.op {
                // The test must read the value the control word has here.
                let cw = source(single, k)
                    .filter(|&(cw, a)| !blk.insts[a + 1..k].iter().any(|i| i.dst == Some(cw)))
                    .map(|(cw, _)| cw);
                match (&mut run, cw) {
                    (Some(r), Some(cw)) if r.3 == cw => {
                        r.1 = k;
                        r.4 += 1;
                    }
                    _ => {
                        close(&mut run);
                        run = cw.map(|cw| (k, k, single, cw, 1));
                    }
                }
            }
            if matches!((&run, inst.dst), (Some(r), Some(d)) if d == r.3) {
                close(&mut run);
            }
        }
        close(&mut run);
        out
    }

    /// Emits a run from `pc_regions` twice behind one test of the control word:
    /// one copy rounds every result to 24 bits, the other leaves them as binary64
    /// computed them. A test per result would split straight-line float code into
    /// one diamond per operation.
    fn pc_region(
        &mut self,
        blk: &Block,
        dirty: StateMask,
        first: usize,
        last: usize,
        single: V,
    ) -> StateMask {
        self.get(single);
        self.emit(W::If(BlockType::Empty));
        // The second copy starts from what was known before the first.
        let known = (self.t.facts.len(), self.t.alias.len());
        let run = first..=last;
        let defined = blk.insts[run.clone()].iter().filter_map(|i| i.dst);
        let since: Vec<(V, u32)> = defined
            .map(|d| (d, self.t.regs.vregs[d as usize].since))
            .collect();
        let residue = self.residue;
        self.pc_mode = Some(true);
        run.clone()
            .fold(dirty, |dirty, k| self.block_inst(blk, k, dirty));
        self.restore_scope(known.0, known.1);
        for (d, since) in since {
            self.t.regs.vregs[d as usize].since = since;
        }
        self.residue = residue;
        self.emit(W::Else);
        self.pc_mode = Some(false);
        let after = run.fold(dirty, |dirty, k| self.block_inst(blk, k, dirty));
        self.emit(W::End);
        self.pc_mode = None;
        after
    }

    /// `value` with its significand rounded to 24 bits, half to even, keeping its
    /// exponent. Through binary32 that takes two conversions, and is exact for
    /// results within its normal range. The others (zero too) are rounded on their
    /// bits, in place: around a call the engine would keep no value in a
    /// floating-point register. The bits of a result below 2^-1022 are an integer
    /// times 2^-1074, which binary32 rounds as an integer.
    fn round_significand24(&mut self, value: V) {
        const DROPPED: i64 = (1 << 29) - 1;
        let (single, bits) = self
            .rounding
            .unwrap_or_else(|| (self.new_local(ValType::F32), self.new_local(ValType::I64)));
        self.rounding = Some((single, bits));
        self.get(value);
        self.emit(W::F32DemoteF64);
        self.emit(W::LocalTee(single));
        self.emit(W::I32ReinterpretF32);
        self.emit(W::I32Const(1));
        self.emit(W::I32Shl);
        // 2^-126 itself may be what binary32 made of a smaller number.
        self.emit(W::I32Const((1 << 24) + 2));
        self.emit(W::I32Sub);
        self.emit(W::I32Const(0xfdff_fffe_u32 as i32));
        self.emit(W::I32GeU);
        self.emit(W::If(BlockType::Result(ValType::F64)));
        self.get(value);
        self.emit(W::I64ReinterpretF64);
        self.emit(W::LocalTee(bits));
        self.emit(W::I64Const(1));
        self.emit(W::I64Shl);
        self.emit(W::I64Clz);
        // 11 to 62 zeros without the sign: no exponent, and not zero.
        self.emit(W::I64Const(11));
        self.emit(W::I64Sub);
        self.emit(W::I64Const(52));
        self.emit(W::I64LtU);
        self.emit(W::If(BlockType::Result(ValType::F64)));
        self.local_get(bits);
        self.emit(W::I64Const(1));
        self.emit(W::I64Shl);
        self.emit(W::F32ConvertI64S);
        self.emit(W::I64TruncF32S);
        self.emit(W::I64Const(1));
        self.emit(W::I64ShrU);
        self.emit(W::F64ReinterpretI64);
        self.get(value);
        self.emit(W::F64Copysign);
        self.emit(W::Else);
        self.get(value);
        self.local_get(bits);
        self.local_get(bits);
        self.emit(W::I64Const(29));
        self.emit(W::I64ShrU);
        self.emit(W::I64Const(1));
        self.emit(W::I64And);
        self.emit(W::I64Const(DROPPED >> 1));
        self.emit(W::I64Add);
        self.emit(W::I64Add);
        self.emit(W::I64Const(!DROPPED));
        self.emit(W::I64And);
        self.emit(W::F64ReinterpretI64);
        // NaN passes through.
        self.get(value);
        self.get(value);
        self.emit(W::F64Ne);
        self.emit(W::Select);
        self.emit(W::End);
        self.emit(W::Else);
        self.local_get(single);
        self.emit(W::F64PromoteF32);
        self.emit(W::End);
    }

    /// Finds upper bounds of single-definition temporaries (`Vreg::max`), in
    /// one pass over the blocks in reverse postorder (definitions come
    /// before their uses).
    fn bound_values(&mut self) {
        let f = self.f;
        let vregs = &mut self.t.regs.vregs;
        for &b in &self.cfg.order {
            for inst in &f.blocks[b as usize].insts {
                let Some(d) = inst.dst else { continue };
                let m = |v: V| vregs[v as usize].max;
                let k = |v: V| vregs[v as usize].value;
                let max = match inst.op {
                    Op::Const(c) => c as u32,
                    Op::Copy(a) => m(a),
                    Op::Bin(BinOp::I32And, a, b) => m(a).min(m(b)),
                    Op::Bin(BinOp::I32ShrU, a, b) => match k(b) {
                        Some(s) => m(a) >> (s & 31),
                        None => u32::MAX,
                    },
                    Op::Bin(BinOp::I32Shl, a, b) => match k(b) {
                        Some(s) if m(a).leading_zeros() >= (s & 31) => m(a) << (s & 31),
                        _ => u32::MAX,
                    },
                    Op::Bin(BinOp::I32Mul, a, b) => m(a).saturating_mul(m(b)),
                    Op::Bin(BinOp::I32Add, a, b) => m(a).saturating_add(m(b)),
                    Op::Load { mem, .. } if !mem.signed && mem.size < 4 => {
                        (1u32 << (8 * mem.size as u32)) - 1
                    }
                    _ => continue,
                };
                if f.vtypes[d as usize] == Ty::I32 && vregs[d as usize].def_block != NO_BLOCK {
                    vregs[d as usize].max = max;
                }
            }
        }
    }

    // ---- Check elimination -----------------------------------------------------
    //
    // A passed guest-limit check puts `addr + off` in [NULL_LIMIT,
    // guest limit - 16]. A later load at `addr + off2`, with the same `addr`
    // value and |off2 - off| up to CHECK_WINDOW, then lies within 32 KB of
    // that range: in the guest's 64 KB null region or in the lookup's first
    // level (4 MB) just above the guest limit, so reading it cannot harm
    // the runtime. Such loads skip their check. Addresses are tracked as a
    // root plus a constant and, through aliases, a bounded index (an
    // interpreter's `base + (insn >> 3 & 0xff0)`), so a check of one such
    // address covers the others within the window. The cost is precision:
    // a load there reads memory instead of faulting, which only a pointer
    // within 32 KB of those boundaries can notice. Stores share checks the
    // same way: the 64 KB above the guest limit hold nothing
    // (`native_layout::GUARD`). While code may be written they go through
    // the store map regardless (it has to see every page they touch).

    /// Whether what was found about `v` at `at` is still true of it here.
    fn holds(&self, at: u32, v: V) -> bool {
        at >= self.block_start.max(self.t.regs.vregs[v as usize].since)
    }

    /// `v + off` as `root + off' + x` for some x in [0, r], following
    /// aliases.
    fn resolve(&self, v: V, off: u32) -> (V, u32, u32) {
        // If the last alias does not hold, those before it do not either.
        match self.t.regs.vregs[v as usize].alias {
            0 => (v, off, 0),
            last => {
                self.t.looks_at_entry();
                let a = &self.t.alias[last as usize - 1];
                if self.holds(a.at, v) && self.holds(a.at, a.root) {
                    (a.root, a.off.wrapping_add(off), a.range)
                } else {
                    (v, off, 0)
                }
            }
        }
    }

    /// Whether a passed check covers a load at `v + off`: every address the
    /// load may access is within CHECK_WINDOW of every address the check
    /// may have passed.
    fn check_covered(&self, v: V, off: u32) -> bool {
        let (root, lo, range) = self.resolve(v, off);
        let hi = lo.wrapping_add(range);
        let near = |a: u32, b: u32| (a.wrapping_sub(b) as i32).unsigned_abs() <= CHECK_WINDOW;
        let covers = |f: &Fact| near(hi, f.lo) && near(f.hi, lo);
        let mut last = self.t.regs.vregs[root as usize].fact;
        while last != 0 {
            self.t.looks_at_entry();
            let fact = &self.t.facts[last as usize - 1];
            // Those before it do not hold either.
            if !self.holds(fact.at, root) {
                return false;
            }
            if covers(fact) {
                return true;
            }
            last = fact.previous;
        }
        false
    }

    /// Records that the address `v + off` passed a check.
    fn checked(&mut self, v: V, off: u32) {
        let (root, lo, range) = self.resolve(v, off);
        let vreg = &mut self.t.regs.vregs[root as usize];
        let d = vreg.def_block;
        let always = self.structured && d != NO_BLOCK && self.cfg.dominates(d, self.cur_block);
        self.t.facts.push(Fact {
            root,
            lo,
            hi: lo.wrapping_add(range),
            at: if always { ALWAYS } else { self.now },
            previous: vreg.fact,
        });
        vreg.fact = self.t.facts.len() as u32;
    }

    fn null_limit(&self) -> u32 {
        abi::addr::null_limit(self.f.protected)
    }

    /// Pushes the largest valid `address - null limit` for an access of up
    /// to 16 bytes.
    fn guest_check_value(&mut self) {
        let below = self.null_limit() + 16;
        match self.m.cfg.guest_limit {
            Some(l) => self.emit(W::I32Const(l.wrapping_sub(below) as i32)),
            None => self.emit(W::GlobalGet(G_GUEST_CHECK)),
        }
    }

    fn mem64(&self) -> bool {
        self.m.cfg.mem64
    }

    /// Converts the value on the stack from `from` to the memory's address
    /// type.
    fn conv_ma(&mut self, from: Ty) {
        match (from, self.mem64()) {
            (Ty::I32, true) => self.emit(W::I64ExtendI32U),
            (Ty::I64, false) => self.emit(W::I32WrapI64),
            _ => {}
        }
    }

    /// Pushes vreg `v` as an address in the memory's address type.
    fn get_ma(&mut self, v: V) {
        self.get(v);
        let t = self.f.ty(v);
        self.conv_ma(t);
    }

    /// A local holding the address in vreg `v` in the memory's address type.
    fn addr_local(&mut self, v: V) -> u32 {
        let t = self.f.ty(v);
        let la = self.local_of(v);
        if (t == Ty::I64) == self.mem64() {
            return la;
        }
        self.local_get(la);
        self.conv_ma(t);
        self.local_set(self.tmp_ma);
        self.tmp_ma
    }

    /// Pushes the guest-check global as an i64.
    fn guest_check_i64(&mut self) {
        let below = self.null_limit() + 16;
        match self.m.cfg.guest_limit {
            Some(l) if !self.mem64() => self.emit(W::I64Const(l.wrapping_sub(below) as i64)),
            _ => {
                self.emit(W::GlobalGet(G_GUEST_CHECK));
                if !self.mem64() {
                    self.emit(W::I64ExtendI32U);
                }
            }
        }
    }

    /// Pushes `(addr + off) & (size - 1)` (non-zero when misaligned) for the
    /// memory-typed address in local `ma`.
    fn misaligned(&mut self, ma: u32, off: u32, size: u8) {
        self.local_get(ma);
        if self.mem64() {
            self.emit(W::I32WrapI64);
        }
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::I32Const(size as i32 - 1));
        self.emit(W::I32And);
    }

    fn fault_sync(&self) -> StateMask {
        opt::fault_sync(self.f)
    }

    /// The access violation code for a read or a write.
    fn av_code(write: bool) -> u32 {
        if write {
            fault::ACCESS_VIOLATION_WRITE
        } else {
            fault::ACCESS_VIOLATION
        }
    }

    /// Emits an address check for the access at vreg `v` + `off`.
    fn check_addr(&mut self, v: V, off: u32, write: bool, dirty: StateMask, eip: u64) {
        self.residue.checks += 1;
        let addr = self.local_of(v);
        if self.f.ty(v) == Ty::I64 || self.mem64() {
            self.local_get(addr);
            if self.f.ty(v) == Ty::I64 {
                if off != 0 {
                    self.emit(W::I64Const(off as i64));
                    self.emit(W::I64Add);
                }
            } else {
                if off != 0 {
                    self.emit(W::I32Const(off as i32));
                    self.emit(W::I32Add);
                }
                self.emit(W::I64ExtendI32U);
            }
            self.emit(W::LocalTee(self.tmp_i64b));
            self.emit(W::I64Const(NULL_LIMIT as i64));
            self.emit(W::I64Sub);
            self.guest_check_i64();
            self.emit(W::I64GtU);
            self.if_unlikely();
            self.local_get(self.tmp_i64b);
            self.emit(W::I32WrapI64);
            self.local_set(self.tmp_i32b);
            self.raise(dirty & self.fault_sync(), Self::av_code(write), eip);
            self.emit(W::End);
            return;
        }
        self.local_get(addr);
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::LocalTee(self.tmp_i32b));
        if self.null_limit() != 0 {
            self.emit(W::I32Const(self.null_limit() as i32));
            self.emit(W::I32Sub);
        }
        self.guest_check_value();
        self.emit(W::I32GtU);
        self.if_unlikely();
        self.raise(dirty & self.fault_sync(), Self::av_code(write), eip);
        self.emit(W::End);
    }

    /// Protected mode: checks the page tables for all bytes of `span`, unless
    /// the guest has none. With `mmio`, sets `mmio_access` and `mmio_address`:
    /// pages the host serves will do. Faults with `code` at the first byte
    /// that cannot be accessed.
    fn check_pages(&mut self, span: Span, code: u32, mmio: bool, dirty: StateMask, eip: u64) {
        if !self.m.walks_pages() {
            return;
        }
        let (first, last) = (self.tmp_i32b, self.tmp_i32);
        let write = code == fault::ACCESS_VIOLATION_WRITE;
        if mmio {
            self.emit(W::I32Const(0));
            self.local_set(self.mmio_access);
        }
        match span {
            Span::Code { .. } => self.emit(W::I32Const(eip as i32)),
            Span::Access { addr, offset, .. } => self.address(addr, offset),
            Span::Range { addr, .. } => self.get(addr),
        }
        if mmio {
            self.emit(W::LocalTee(self.mmio_address));
        }
        self.local_set(first);
        if let Span::Range { len, .. } = span {
            self.get(len);
            self.emit(W::If(BlockType::Empty));
        }
        self.local_get(first);
        match span {
            Span::Code { size: 1 } | Span::Access { size: 1, .. } => {}
            Span::Code { size } | Span::Access { size, .. } => {
                self.emit(W::I32Const(size as i32 - 1));
                self.emit(W::I32Add);
            }
            Span::Range { len, .. } => {
                self.get(len);
                self.emit(W::I32Const(1));
                self.emit(W::I32Sub);
                self.emit(W::I32Add);
            }
        }
        self.local_set(last);
        self.emit(W::Block(BlockType::Empty));
        if let Span::Code { size } | Span::Access { size, .. } = span {
            self.probe_page_tlb(first, last, size, write);
        }
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::PAGE_DIRECTORY, 2)));
        self.emit(W::If(BlockType::Empty));
        self.walk_pages(first, last, write, mmio, code, dirty, eip);
        self.emit(W::End);
        self.emit(W::End);
        if let Span::Range { .. } = span {
            self.emit(W::End);
        }
    }

    /// Leaves the block around it if the page cache has the page of the
    /// `size` bytes from `first` to `last`.
    fn probe_page_tlb(&mut self, first: u32, last: u32, size: u8, write: bool) {
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::PAGE_TLB, 2)));
        self.emit(W::LocalTee(self.page_tlb));
        self.emit(W::If(BlockType::Empty));
        self.local_get(self.page_tlb);
        self.local_get(first);
        self.emit(W::I32Const(12));
        self.emit(W::I32ShrU);
        self.emit(W::I32Add);
        self.emit(W::I32Load8U(memarg(0, 0)));
        self.emit(W::I32Const(if write {
            page_tlb::WRITE
        } else {
            page_tlb::READ
        }));
        self.emit(W::I32And);
        if size > 1 {
            // Bytes on two pages are left to the walk.
            if write {
                self.emit(W::I32Const(page_tlb::WRITE.trailing_zeros() as i32));
                self.emit(W::I32ShrU);
            }
            self.local_get(first);
            self.local_get(last);
            self.emit(W::I32Xor);
            self.emit(W::I32Const(0x1000));
            self.emit(W::I32LtU);
            self.emit(W::I32And);
        }
        self.emit(W::BrIf(1));
        self.emit(W::End);
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_pages(
        &mut self,
        first: u32,
        last: u32,
        write: bool,
        mmio: bool,
        code: u32,
        dirty: StateMask,
        eip: u64,
    ) {
        let route = self.tmp_map;
        let permissions = if write {
            page_walk::WRITE
        } else {
            page_walk::READ
        };
        let allowed = if mmio { page_walk::ALLOW_MMIO } else { 0 };
        self.emit(W::LocalGet(0));
        self.local_get(first);
        self.local_get(last);
        self.emit(W::I32Const(permissions | allowed));
        self.call(Callee::PageWalk, false);
        self.emit(W::LocalTee(route));
        self.emit(W::I32Const(0));
        self.emit(W::I32LtS);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::FAULT_ADDR, 2)));
        self.local_set(self.fault_info());
        self.raise(dirty & self.fault_sync(), code, eip);
        self.emit(W::End);
        if mmio {
            self.local_get(route);
            self.local_set(self.mmio_access);
        }
    }

    /// Pushes `addr + offset`, an i32 address.
    fn address(&mut self, addr: V, offset: u32) {
        self.get(addr);
        if offset != 0 {
            self.emit(W::I32Const(offset as i32));
            self.emit(W::I32Add);
        }
    }

    /// Whether the host may have to serve this access.
    fn may_be_mmio(&self, mem: &Mem) -> bool {
        self.m.has_mmio() && self.needs_check(mem) && !mem.atomic
    }

    /// Has the host load `cpu.MMIO_DATA` from the device register at
    /// `mmio_address` or store it there.
    fn mmio_transfer(&mut self, size: u8, write: bool, dirty: StateMask, eip: u64) {
        // The host's clock is the instruction counter.
        self.sync(dirty & opt::state_bit(RETIRED));
        self.emit(W::LocalGet(0));
        self.local_get(self.mmio_address);
        self.emit(W::I32Const(size as i32));
        self.emit(W::I32Const(i32::from(write)));
        self.emit(W::Call(F_FIRST_OPTIONAL));
        self.emit(W::LocalTee(self.tmp_i32b));
        self.emit(W::I32Const(-1));
        self.emit(W::I32Ne);
        self.emit(W::If(BlockType::Empty));
        self.raise(dirty & self.fault_sync(), Self::av_code(write), eip);
        self.emit(W::End);
    }

    /// Pushes the address of `cpu.MMIO_DATA`.
    fn mmio_data(&mut self) {
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(cpu::MMIO_DATA as i32));
        self.emit(W::I32Add);
    }

    /// A load the host may serve: it goes through `cpu.MMIO_DATA` then.
    fn mmio_load(&mut self, inst: &Inst, addr: V, mem: &Mem, dirty: StateMask) {
        self.local_get(self.mmio_access);
        self.emit(W::If(BlockType::Result(ValType::I32)));
        self.mmio_transfer(mem.size, false, dirty, inst.eip);
        self.mmio_data();
        self.emit(W::Else);
        if !self.check_covered(addr, mem.offset) {
            self.check_addr(addr, mem.offset, false, dirty, inst.eip);
            self.checked(addr, mem.offset);
        }
        self.address(addr, mem.offset);
        self.emit(W::End);
        let ty = self.f.ty(inst.dst.unwrap());
        self.emit(load_instr(ty, &Mem { offset: 0, ..*mem }, false));
    }

    fn mmio_store(&mut self, eip: u64, addr: V, val: V, mem: &Mem, dirty: StateMask) {
        self.local_get(self.mmio_access);
        self.emit(W::If(BlockType::Result(ValType::I32)));
        self.mmio_data();
        self.emit(W::Else);
        self.check_store(addr, mem.offset, mem.size, false, dirty, eip);
        self.checked(addr, mem.offset);
        self.address(addr, mem.offset);
        self.emit(W::End);
        self.get(val);
        let ty = self.f.ty(val);
        self.emit(store_instr(ty, &Mem { offset: 0, ..*mem }, false));
        self.local_get(self.mmio_access);
        self.emit(W::If(BlockType::Empty));
        self.mmio_transfer(mem.size, true, dirty, eip);
        self.emit(W::End);
    }

    /// Pushes the store-map byte for local `a` (an i32 address).
    fn store_map_byte(&mut self, a: u32) {
        self.local_get(a);
        self.emit(W::I32Const(12));
        self.emit(W::I32ShrU);
        let o = self.native_table(G_STORE_MAP);
        self.emit(W::I32Load8U(memarg(o, 0)));
    }

    /// Invalidates the translations of the page a store hits if it holds
    /// translated code: points the page's lookup entry at the empty second
    /// level and clears its CODE bit, so the next jump there misses and is
    /// translated again. Done inline rather than by calling the host, because
    /// a call on this path, even untaken, makes V8 spill around every store.
    /// `ma` is a local holding the address in the memory's address type;
    /// with 64-bit memory it must have passed the address check (the store
    /// map covers the guest region).
    /// Accumulate a pending code write without introducing a call at every store.
    fn smc_note_page(&mut self, page: u32) {
        self.emit(W::I32Const(1));
        self.local_set(self.smc_pending);
        let end = self.tmp_map;
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::SMC_END_PAGE, 2)));
        self.emit(W::LocalTee(end));
        self.emit(W::I32Eqz);
        self.local_get(page);
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::SMC_FIRST_PAGE, 2)));
        self.emit(W::I32LtU);
        self.emit(W::I32Or);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(0));
        self.local_get(page);
        self.emit(W::I32Store(memarg(cpu::SMC_FIRST_PAGE, 2)));
        self.emit(W::End);
        self.local_get(page);
        self.local_get(end);
        self.emit(W::I32GeU);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(0));
        self.local_get(page);
        self.emit(W::I32Const(1));
        self.emit(W::I32Add);
        self.emit(W::I32Store(memarg(cpu::SMC_END_PAGE, 2)));
        self.emit(W::End);
    }

    fn check_code_write(&mut self, ma: u32, off: u32) {
        if self.mem64() {
            // page = (ma + off) >> 12; L1 entries are 8 bytes. A page with
            // code is below the guest limit, so within the lookup (64-bit
            // code's included).
            let a = self.tmp_i64b;
            self.local_get(ma);
            if off != 0 {
                self.emit(W::I64Const(off as i64));
                self.emit(W::I64Add);
            }
            self.emit(W::I64Const(12));
            self.emit(W::I64ShrU);
            self.emit(W::LocalTee(a));
            self.emit(W::GlobalGet(G_STORE_MAP));
            self.emit(W::I64Add);
            self.emit(W::I32Load8U(memarg(0, 0)));
            self.emit(W::LocalTee(self.tmp_map));
            self.emit(W::I32Const(store_map::CODE as i32));
            self.emit(W::I32And);
            self.emit(W::If(BlockType::Empty));
            // l1[page] = zero_l2
            self.emit(W::GlobalGet(G_LOOKUP_L1));
            self.local_get(a);
            self.emit(W::I64Const(3));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::GlobalGet(G_ZERO_L2));
            self.emit(W::I64Store(memarg(0, 3)));
            // store_map[page] &= ~CODE
            self.emit(W::GlobalGet(G_STORE_MAP));
            self.local_get(a);
            self.emit(W::I64Add);
            self.local_get(self.tmp_map);
            self.emit(W::I32Const(!(store_map::CODE as i32)));
            self.emit(W::I32And);
            self.emit(W::I32Store8(memarg(0, 0)));
            self.emit(W::End);
            return;
        }
        let a = self.tmp_i32b;
        self.local_get(ma);
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::I32Const(12));
        self.emit(W::I32ShrU);
        self.emit(W::LocalTee(a));
        let o = self.native_table(G_STORE_MAP);
        self.emit(W::I32Load8U(memarg(o, 0)));
        self.emit(W::LocalTee(self.tmp_map));
        self.emit(W::I32Const(store_map::CODE as i32));
        self.emit(W::I32And);
        self.if_unlikely();
        if self.smc_pending != UNASSIGNED && !self.f.protected {
            self.smc_note_page(a);
            self.emit(W::End);
            return;
        }
        if self.smc_record {
            self.mark_written(a, self.tmp_map);
            self.emit(W::End);
            return;
        }
        // l1[page] = zero_l2
        self.local_get(a);
        self.emit(W::I32Const(2));
        self.emit(W::I32Shl);
        let o = self.native_table(G_LOOKUP_L1);
        match self.m.cfg.guest_limit {
            Some(l) => self.emit(W::I32Const((l + native_layout::ZERO_L2) as i32)),
            None => self.emit(W::GlobalGet(G_ZERO_L2)),
        }
        self.emit(W::I32Store(memarg(o, 2)));
        // store_map[page] &= ~CODE
        self.local_get(a);
        let o = self.native_table(G_STORE_MAP);
        if self.f.parallel {
            self.emit(W::I32Const(!(store_map::CODE as i32) & 0xff));
            self.emit(W::I32AtomicRmw8AndU(memarg(o, 0)));
            self.emit(W::Drop);
        } else {
            self.local_get(self.tmp_map);
            self.emit(W::I32Const(!(store_map::CODE as i32)));
            self.emit(W::I32And);
            self.emit(W::I32Store8(memarg(o, 0)));
        }
        if self.f.protected {
            self.smc_note_page(a);
        }
        self.emit(W::End);
    }

    /// The checks before a plain store: one store-map lookup on the fast
    /// path; pages that need more (code, the null region, the guest limit)
    /// get the precise address check and the code-write notification.
    /// The host hears about a code write before the store happens, which is
    /// equivalent: it only drops translations, which are redone on demand.
    ///
    /// The store map is consulted only while the runtime says code may be
    /// written (`cpu::CODE_WRITABLE`); otherwise a store needs just the
    /// guest-limit check, skipped when a nearby check `covered` it.
    /// 64-bit addresses (x86-64 code, or a 64-bit memory) have no fast
    /// path: the map covers only the guest region, so the address is
    /// checked first, then the map's CODE bit.
    fn check_store(&mut self, v: V, off: u32, size: u8, covered: bool, dirty: StateMask, eip: u64) {
        let mem = self.m.cfg.mem_checks;
        let smc = self.m.cfg.smc_checks && !self.smc_record;
        let plain = mem && !covered;
        if !smc {
            if plain {
                self.check_addr(v, off, true, dirty, eip);
            }
            return;
        }
        if self.f.ty(v) == Ty::I64 || self.mem64() {
            if mem || self.mem64() {
                self.check_addr(v, off, true, dirty, eip);
            }
            let la = self.addr_local(v);
            self.check_code_write(la, off);
            return;
        }
        if self.f.protected {
            // Any page may be written and run.
            self.check_store_map(v, off, size, dirty, eip);
            return;
        }
        self.code_writable();
        self.if_unlikely();
        self.check_store_map(v, off, size, dirty, eip);
        if plain {
            self.emit(W::Else);
            self.check_addr(v, off, true, dirty, eip);
        }
        self.emit(W::End);
    }

    /// Marks the page a store reaches, for code that only records its code
    /// writes. `addr` is a local holding the address without `off`. Called
    /// before the store and after it (`stored`), and does it at one of the
    /// two: with other processors after it, because one that took the mark
    /// before could still find the old code.
    fn record_code_write(&mut self, addr: u32, off: u32, stored: bool) {
        let Some((lo, hi)) = self.record_span.filter(|_| stored == self.f.parallel) else {
            return;
        };
        let (page, map) = (self.tmp_i32b, self.tmp_map);
        self.push_page(addr, off.wrapping_add(lo as u32));
        self.emit(W::LocalTee(page));
        let o = self.native_table(G_STORE_MAP);
        self.emit(W::I32Load8U(memarg(o, 0)));
        self.emit(W::LocalTee(map));
        self.emit(W::I32Const((store_map::CODE | store_map::CODE_NEXT) as i32));
        self.emit(W::I32And);
        self.if_unlikely();
        // The next page's code matters only to a store that crosses into it.
        self.local_get(map);
        self.emit(W::I32Const(store_map::CODE as i32));
        self.emit(W::I32And);
        self.local_get(page);
        self.push_page(addr, off.wrapping_add(hi as u32));
        self.emit(W::I32Xor);
        self.emit(W::I32Or);
        self.emit(W::If(BlockType::Empty));
        self.mark_written(page, map);
        self.emit(W::End);
        self.emit(W::End);
    }

    /// Marks page `page`, whose store-map byte is `map` (both locals).
    /// Inline, because a call here, even untaken, makes V8 spill around
    /// every store.
    fn mark_written(&mut self, page: u32, map: u32) {
        self.local_get(page);
        let o = self.native_table(G_STORE_MAP);
        if self.f.parallel {
            self.emit(W::I32Const(store_map::WRITTEN as i32));
            self.emit(W::I32AtomicRmw8OrU(memarg(o, 0)));
            self.emit(W::Drop);
            return;
        }
        self.local_get(map);
        self.emit(W::I32Const(store_map::WRITTEN as i32));
        self.emit(W::I32Or);
        self.emit(W::I32Store8(memarg(o, 0)));
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(1));
        self.emit(W::I32Store(memarg(cpu::SMC_WRITTEN, 2)));
    }

    /// Pushes the page number of `addr + off` (an i32 local).
    fn push_page(&mut self, addr: u32, off: u32) {
        self.local_get(addr);
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::I32Const(12));
        self.emit(W::I32ShrU);
    }

    /// In code the guest can write (`smc_deopt`): has the host look at the
    /// pages other code marked before this function goes on at `resume`.
    /// The x86 state must be in the CPU struct.
    fn smc_poll(&mut self, resume: u64) {
        if self.smc_pending == UNASSIGNED {
            return;
        }
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::SMC_WRITTEN, 2)));
        self.look_at_own_marks();
        self.if_unlikely();
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(abi::fault::SMC_RESUME as i32));
        self.resume_address(resume);
        self.emit(W::I32Const(0));
        self.emit(W::Call(F_FAULT));
        self.emit(W::LocalTee(self.tmp_i32));
        self.emit(W::If(BlockType::Empty));
        self.leave_reentry(resume);
        self.local_get(self.tmp_i32);
        self.emit(W::Return);
        self.emit(W::End);
        self.emit(W::End);
    }

    /// Adds to the condition on the stack whether a page of this function's
    /// code is marked.
    fn look_at_own_marks(&mut self) {
        for k in 0..self.own_marks.len() {
            let (first, marks) = self.own_marks[k];
            self.emit(W::I32Const(first as i32));
            let o = self.native_table(G_STORE_MAP);
            if marks >> 16 == 0 {
                self.emit(W::I32Load16U(memarg(o, 0)));
                self.emit(W::I32Const(marks as i32));
                self.emit(W::I32And);
            } else {
                self.emit(W::I64Load(memarg(o, 0)));
                self.emit(W::I64Const(marks as i64));
                self.emit(W::I64And);
                self.emit(W::I64Const(0));
                self.emit(W::I64Ne);
            }
            self.emit(W::I32Or);
        }
    }

    /// Pushes `cpu.CODE_WRITABLE`.
    fn code_writable(&mut self) {
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::CODE_WRITABLE, 2)));
    }

    /// The store-map path of a 32-bit store: one lookup; pages that need
    /// more get the precise address check and the code-write notification.
    fn check_store_map(&mut self, v: V, off: u32, size: u8, dirty: StateMask, eip: u64) {
        self.residue.store_maps += 1;
        let mem = self.m.cfg.mem_checks;
        let addr = self.local_of(v);
        let a = self.tmp_i32b;
        self.local_get(addr);
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.local_set(a);
        self.store_map_byte(a);
        self.if_unlikely();
        if mem {
            self.check_addr(v, off, true, dirty, eip);
            // It runs only on the slow path: not a check.
            self.residue.checks -= 1;
        }
        self.note_code_store(addr, off, size);
        self.emit(W::End);
    }

    fn note_code_store(&mut self, addr: u32, off: u32, size: u8) {
        self.check_code_write(addr, off);
        if self.smc_pending != UNASSIGNED && size > 1 {
            self.local_get(addr);
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
            self.emit(W::I32Const(0xfff));
            self.emit(W::I32And);
            self.emit(W::I32Const(0x1000 - size as i32));
            self.emit(W::I32GtU);
            self.emit(W::If(BlockType::Empty));
            self.check_code_write(addr, off + size as u32 - 1);
            self.emit(W::End);
        }
    }

    fn note_nonstandard_code_store(&mut self, addr: u32, off: u32, size: u8) {
        if self.smc_pending != UNASSIGNED && !self.f.protected {
            self.code_writable();
            self.if_unlikely();
            self.note_code_store(addr, off, size);
            self.emit(W::End);
        }
    }

    /// Whether a guest access goes without an explicit check, relying on
    /// the engine's bounds trap (`CodegenConfig::mem_traps`). The address
    /// it uses is `addr + off - NULL_LIMIT`, wrapping as x86's does, plus a
    /// memarg offset of `NULL_LIMIT`: a valid address lands on itself, and
    /// one in the null region wraps to 4 GB or more, beyond any 32-bit
    /// memory. So do addresses above the top of memory; those between the
    /// guest limit and the top (the native region) do not trap.
    fn trap_access(&self, v: V, mem: &Mem) -> bool {
        self.m.cfg.mem_traps
            && self.m.cfg.mem_checks
            && mem.space == Space::Guest
            && !mem.atomic
            && !self.mem64()
            && self.f.ty(v) == Ty::I32
    }

    /// Records the access emitted next, which a nearby trapping access
    /// covered, as a trap site too: its address is not rotated, so the
    /// engine traps only above the top of memory (or past 4 GB, where x86
    /// would wrap), which then still raises an access violation there.
    fn covered_trap_site(&mut self, v: V, mem: &Mem, eip: u64, write: bool) {
        if self.trap_access(v, mem) {
            self.trap_site(eip, write);
        }
    }

    /// Records that the access emitted next relies on the engine's trap.
    fn trap_site(&mut self, eip: u64, write: bool) {
        let at = self.t.out.len();
        self.t.trap_sites.push(TrapSite { at, eip, write });
    }

    /// Pushes the address of a trapping access (see `trap_access`): `v`, which
    /// is in local `la`.
    fn trap_addr(&mut self, v: V, la: u32, off: u32) {
        self.residue.traps += 1;
        if self.record_span.is_some() {
            self.local_get(la);
        } else {
            self.get_address(v, la);
        }
        self.emit(W::I32Const(off.wrapping_sub(NULL_LIMIT) as i32));
        self.emit(W::I32Add);
    }

    fn needs_check(&self, mem: &Mem) -> bool {
        mem.space == Space::Guest && self.m.cfg.mem_checks
    }

    /// Emits the load `inst`, with an explicit address check if it `checks`.
    fn load(&mut self, inst: &Inst, addr: V, mem: &Mem, checks: bool, dirty: StateMask) {
        if checks {
            self.check_addr(addr, mem.offset, false, dirty, inst.eip);
            self.checked(addr, mem.offset);
        }
        let la = self.addr_local(addr);
        let ty = self.f.ty(inst.dst.unwrap());
        if mem.atomic && mem.size > 1 {
            // Atomics trap when misaligned; fall back to a plain load.
            self.misaligned(la, mem.offset, mem.size);
            self.emit(W::If(BlockType::Result(val_type(ty))));
            self.local_get(la);
            self.emit(load_instr(ty, mem, false));
            self.emit(W::Else);
            self.local_get(la);
            self.emit(load_instr(ty, mem, true));
            self.emit(W::End);
        } else {
            self.get_address(addr, la);
            self.covered_trap_site(addr, mem, inst.eip, false);
            self.emit(load_instr(ty, mem, mem.atomic));
        }
    }

    /// Emits a store with explicit checks, unless one before it `covered` it.
    fn store(&mut self, eip: u64, addr: V, val: V, mem: &Mem, covered: bool, dirty: StateMask) {
        if mem.space == Space::Guest {
            self.check_store(addr, mem.offset, mem.size, covered, dirty, eip);
            if self.m.cfg.mem_checks {
                self.checked(addr, mem.offset);
            }
        }
        let la = self.addr_local(addr);
        self.record_code_write(la, mem.offset, false);
        if mem.space == Space::Trusted {
            if self.f.protected {
                self.check_store_map(addr, mem.offset, mem.size, dirty, eip);
            }
            self.note_nonstandard_code_store(la, mem.offset, mem.size);
        }
        let vty = self.f.ty(val);
        if mem.atomic && mem.size > 1 {
            self.misaligned(la, mem.offset, mem.size);
            self.emit(W::If(BlockType::Empty));
            self.local_get(la);
            self.get(val);
            self.emit(store_instr(vty, mem, false));
            self.emit(W::Else);
            self.local_get(la);
            self.get(val);
            self.emit(store_instr(vty, mem, true));
            self.emit(W::End);
        } else {
            if self.record_span.is_some() {
                self.local_get(la);
            } else {
                self.get_address(addr, la);
            }
            self.get(val);
            self.covered_trap_site(addr, mem, eip, true);
            self.emit(store_instr(vty, mem, mem.atomic));
        }
        self.record_code_write(la, mem.offset, true);
    }

    /// Emits `inst`; with `keep`, its value stays on the stack instead of
    /// going to its local (a stackified value, emitted at its use).
    fn inst_value(&mut self, inst: &Inst, dirty: StateMask, keep: bool) {
        let ty = inst.dst.map(|d| self.f.ty(d));
        if self.f.protected {
            self.check_inst_pages(inst, dirty);
        }
        match &inst.op {
            Op::Const(c) => {
                let c = *c;
                match ty.unwrap_or(Ty::I32) {
                    Ty::I32 => self.emit(W::I32Const(c as u32 as i32)),
                    Ty::I64 => self.emit(W::I64Const(c as i64)),
                    Ty::F32 => self.emit(W::F32Const(f32::from_bits(c as u32).into())),
                    Ty::F64 => self.emit(W::F64Const(f64::from_bits(c).into())),
                    Ty::V128 => self.emit(W::V128Const(c as i128)),
                }
            }
            Op::Copy(a) | Op::Un(_, a) => {
                self.get(*a);
                self.operation(&inst.op);
            }
            Op::Bin(_, a, b) => {
                self.get(*a);
                self.get(*b);
                self.operation(&inst.op);
            }
            Op::Select { cond, t, f } => {
                self.get(*t);
                self.get(*f);
                self.get(*cond);
                self.operation(&inst.op);
            }
            Op::Load { addr, mem } if self.may_be_mmio(mem) => {
                self.mmio_load(inst, *addr, mem, dirty);
            }
            Op::Load { addr, mem } => {
                let checks = self.needs_check(mem) && !self.check_covered(*addr, mem.offset);
                if checks && self.trap_access(*addr, mem) {
                    let la = self.addr_local(*addr);
                    self.trap_addr(*addr, la, mem.offset);
                    self.trap_site(inst.eip, false);
                    self.emit(load_instr(ty.unwrap(), &trap_mem(mem), false));
                    self.checked(*addr, mem.offset);
                } else {
                    self.load(inst, *addr, mem, checks, dirty);
                }
            }
            Op::Store { addr, val, mem } if self.may_be_mmio(mem) => {
                self.mmio_store(inst.eip, *addr, *val, mem, dirty);
            }
            Op::Store { addr, val, mem } => {
                let covered = mem.space == Space::Guest && self.check_covered(*addr, mem.offset);
                if !covered && self.trap_access(*addr, mem) {
                    self.check_store(*addr, mem.offset, mem.size, true, dirty, inst.eip);
                    let la = self.addr_local(*addr);
                    self.record_code_write(la, mem.offset, false);
                    self.trap_addr(*addr, la, mem.offset);
                    self.get(*val);
                    self.trap_site(inst.eip, true);
                    self.emit(store_instr(self.f.ty(*val), &trap_mem(mem), false));
                    self.record_code_write(la, mem.offset, true);
                    self.checked(*addr, mem.offset);
                } else {
                    self.store(inst.eip, *addr, *val, mem, covered, dirty);
                }
            }
            Op::AtomicRmw { op, addr, val, mem } => {
                self.check_atomic(*addr, mem, dirty, inst.eip);
                let mut la = self.addr_local(*addr);
                self.record_code_write(la, mem.offset, false);
                if mem.space != Space::Native {
                    self.note_nonstandard_code_store(la, mem.offset, mem.size);
                }
                // The result may take over the address's local (the address
                // dies here), but the code-write check below still needs the
                // address. Only code with 64-bit addresses has the spare local
                // (32-bit code would need a new one, changing its output).
                if mem.space == Space::Guest
                    && self.m.cfg.smc_checks
                    && self.tmp_ma != UNASSIGNED
                    && inst.dst.is_some_and(|d| self.local_of(d) == la)
                {
                    self.local_get(la);
                    self.local_set(self.tmp_ma);
                    la = self.tmp_ma;
                }
                let ty = ty.unwrap_or(Ty::I32);
                let wide = ty == Ty::I64;
                let tmp = if wide { self.tmp_i64 } else { self.tmp_i32 };
                let helper = self.f.parallel && !self.mem64();
                let instruction = self.f.parallel && *op != RmwOp::Neg;
                if instruction {
                    self.misaligned(la, mem.offset, mem.size);
                    self.emit(W::If(BlockType::Result(val_type(ty))));
                }
                if helper {
                    self.locked(la, mem, locked::number(*op), *val, None, wide);
                } else {
                    self.local_get(la);
                    self.emit(load_instr(ty, mem, false));
                    self.local_set(tmp);
                    self.local_get(la);
                    match op {
                        RmwOp::Xchg => self.get(*val),
                        RmwOp::Neg => {
                            self.emit(if wide { W::I64Const(0) } else { W::I32Const(0) });
                            self.local_get(tmp);
                            self.emit(if wide { W::I64Sub } else { W::I32Sub });
                        }
                        _ => {
                            self.local_get(tmp);
                            self.get(*val);
                            self.emit(match (op, wide) {
                                (RmwOp::Add, false) => W::I32Add,
                                (RmwOp::Sub, false) => W::I32Sub,
                                (RmwOp::And, false) => W::I32And,
                                (RmwOp::Or, false) => W::I32Or,
                                (_, false) => W::I32Xor,
                                (RmwOp::Add, true) => W::I64Add,
                                (RmwOp::Sub, true) => W::I64Sub,
                                (RmwOp::And, true) => W::I64And,
                                (RmwOp::Or, true) => W::I64Or,
                                (_, true) => W::I64Xor,
                            });
                        }
                    }
                    self.emit(store_instr(ty, mem, false));
                    self.local_get(tmp);
                }
                if instruction {
                    self.emit(W::Else);
                    self.local_get(la);
                    self.get(*val);
                    self.emit(rmw_instr(*op, mem, wide));
                    self.emit(W::End);
                }
                self.record_code_write(la, mem.offset, true);
                if mem.space == Space::Guest
                    && self.m.cfg.smc_checks
                    && self.smc_pending == UNASSIGNED
                    && !self.smc_record
                {
                    if let Some(d) = inst.dst {
                        self.set(d);
                    } else {
                        self.emit(W::Drop);
                    }
                    self.code_writable();
                    self.if_unlikely();
                    self.check_code_write(la, mem.offset);
                    self.emit(W::End);
                    return;
                }
            }
            Op::AtomicCmpxchg {
                addr,
                expected,
                new,
                mem,
            } => {
                self.check_atomic(*addr, mem, dirty, inst.eip);
                let la = self.addr_local(*addr);
                self.record_code_write(la, mem.offset, false);
                if mem.space != Space::Native {
                    self.note_nonstandard_code_store(la, mem.offset, mem.size);
                }
                let ty = ty.unwrap_or(Ty::I32);
                let (tmp, eq) = if ty == Ty::I64 {
                    (self.tmp_i64, W::I64Eq)
                } else {
                    (self.tmp_i32, W::I32Eq)
                };
                if self.f.parallel {
                    self.misaligned(la, mem.offset, mem.size);
                    self.emit(W::If(BlockType::Result(val_type(ty))));
                }
                if self.f.parallel && !self.mem64() {
                    let (operation, wide) = (locked::COMPARE_EXCHANGE, ty == Ty::I64);
                    self.locked(la, mem, operation, *new, Some(*expected), wide);
                } else {
                    // old = [a]; [a] = old == expected ? new : old
                    self.local_get(la);
                    self.emit(load_instr(ty, mem, false));
                    self.local_set(tmp);
                    self.local_get(la);
                    self.get(*new);
                    self.local_get(tmp);
                    self.local_get(tmp);
                    self.get(*expected);
                    self.emit(eq);
                    self.emit(W::Select);
                    self.emit(store_instr(ty, mem, false));
                    self.local_get(tmp);
                }
                if self.f.parallel {
                    self.emit(W::Else);
                    self.local_get(la);
                    self.get(*expected);
                    self.get(*new);
                    self.emit(cmpxchg_instr(ty, mem));
                    self.emit(W::End);
                }
                self.record_code_write(la, mem.offset, true);
            }
            Op::MemFillPattern {
                dst,
                val,
                len,
                size,
            } => self.fill_pattern(*dst, *val, *len, *size),
            Op::MemCopy { dst, src, len } => {
                // With 64-bit memory the code-write check needs the range
                // checked (the store map covers the guest region only).
                if self.m.cfg.mem_checks || self.mem64() && self.m.cfg.smc_checks {
                    // The source is read before the destination is written.
                    self.check_range(*src, *len, false, dirty, inst.eip);
                    self.check_range(*dst, *len, true, dirty, inst.eip);
                }
                self.get_ma(*dst);
                self.get_ma(*src);
                self.get_ma(*len);
                self.emit(W::MemoryCopy {
                    src_mem: 0,
                    dst_mem: 0,
                });
                if self.m.cfg.smc_checks {
                    self.check_code_write_range(*dst, *len);
                }
            }
            Op::MemFill { dst, val, len } => {
                if self.m.cfg.mem_checks || self.mem64() && self.m.cfg.smc_checks {
                    self.check_range(*dst, *len, true, dirty, inst.eip);
                }
                self.get_ma(*dst);
                self.get(*val);
                self.get_ma(*len);
                self.emit(W::MemoryFill(0));
                if self.m.cfg.smc_checks {
                    self.check_code_write_range(*dst, *len);
                }
            }
            // The PC test comes first, so at 53 or 64 bits the rounding is off the value's
            // dependency chain. Inside a `pc_region` the run was tested once.
            Op::RoundPc { single, value } => match self.pc_mode {
                Some(round) => {
                    if round {
                        self.round_significand24(*value);
                    } else {
                        self.get(*value);
                    }
                }
                None => {
                    self.get(*single);
                    self.emit(W::If(BlockType::Result(ValType::F64)));
                    self.round_significand24(*value);
                    self.emit(W::Else);
                    self.get(*value);
                    self.emit(W::End);
                }
            },
            Op::CallHelper(h, args) => {
                for &a in args {
                    self.get(a);
                }
                self.call_helper(*h);
            }
            Op::Math {
                op: MathOp::Sin, a, ..
            } => {
                self.get(*a);
                self.emit(W::Call(F_SIN));
            }
            Op::Math {
                op: MathOp::Cos, a, ..
            } => {
                self.get(*a);
                self.emit(W::Call(F_COS));
            }
            Op::Math { op, a, b } => {
                self.emit(W::I32Const(*op as i32));
                self.get(*a);
                self.get(*b);
                self.emit(W::Call(F_MATH));
            }
            Op::Vec(op, args) => {
                if matches!(op, VecOp::Zero) {
                    self.emit(W::V128Const(0));
                } else {
                    for &a in args {
                        self.get(a);
                    }
                    self.emit(vec_instr(op));
                }
            }
            Op::CheckFetch { .. } => {}
            Op::Fence if self.f.parallel => self.emit(W::AtomicFence),
            Op::Fence => {}
            Op::SmcBarrier(next) if self.f.protected => {
                self.local_get(self.smc_pending);
                self.emit(W::If(BlockType::Empty));
                self.sync(dirty);
                self.emit(W::LocalGet(0));
                self.emit(W::I32Const(abi::fault::SMC_RESUME as i32));
                self.get_code(*next);
                self.emit(W::I32Const(0));
                self.emit(W::Call(F_FAULT));
                self.emit(W::Return);
                self.emit(W::End);
            }
            Op::SmcBarrier(next) => {
                self.local_get(self.smc_pending);
                self.emit(W::If(BlockType::Empty));
                self.sync(dirty);
                self.emit(W::LocalGet(0));
                self.emit(W::I32Const(abi::fault::SMC_RESUME as i32));
                self.get_code(*next);
                self.emit(W::I32Const(0));
                self.emit(W::Call(F_FAULT));
                self.local_set(self.tmp_i32);
                self.emit(W::I32Const(0));
                self.local_set(self.smc_pending);
                self.local_get(self.tmp_i32);
                self.emit(W::If(BlockType::Empty));
                self.local_get(self.tmp_i32);
                self.emit(W::Return);
                self.emit(W::End);
                self.emit(W::End);
            }
            Op::StoreIf {
                cond,
                addr,
                val,
                mem,
            } => {
                let known = (self.t.facts.len(), self.t.alias.len());
                self.get(*cond);
                self.emit(W::If(BlockType::Empty));
                self.inst_value(
                    &Inst {
                        dst: None,
                        op: Op::Store {
                            addr: *addr,
                            val: *val,
                            mem: *mem,
                        },
                        eip: inst.eip,
                    },
                    dirty,
                    false,
                );
                self.emit(W::End);
                self.restore_scope(known.0, known.1);
            }
            Op::FaultIf { cond, code, info } => {
                self.get(*cond);
                self.emit(W::If(BlockType::Empty));
                self.get(*info);
                let t = self.f.ty(*info);
                self.set_fault_info(t);
                self.raise(dirty & self.fault_sync(), *code, inst.eip);
                self.emit(W::End);
            }
            Op::Cond(_) | Op::Eflags => panic!("flag reads must be lowered before codegen"),
        }
        match inst.dst {
            Some(_) if keep => {}
            Some(d) => self.set(d),
            None => {
                if matches!(inst.op, Op::AtomicRmw { .. } | Op::AtomicCmpxchg { .. }) {
                    self.emit(W::Drop);
                }
            }
        }
    }

    /// The page checks of an instruction, which come before all others.
    fn check_inst_pages(&mut self, inst: &Inst, dirty: StateMask) {
        let eip = inst.eip;
        match inst.op {
            Op::CheckFetch { size } => {
                let code = fault::ACCESS_VIOLATION_EXECUTE;
                self.check_pages(Span::Code { size }, code, false, dirty, eip);
            }
            Op::Load { addr, mem }
            | Op::Store { addr, mem, .. }
            | Op::AtomicRmw { addr, mem, .. }
            | Op::AtomicCmpxchg { addr, mem, .. }
                if self.needs_check(&mem) =>
            {
                let span = Span::Access {
                    addr,
                    offset: mem.offset,
                    size: mem.size,
                };
                let code = Self::av_code(!matches!(inst.op, Op::Load { .. }));
                let plain = matches!(inst.op, Op::Load { .. } | Op::Store { .. });
                let mmio = plain && self.may_be_mmio(&mem);
                self.check_pages(span, code, mmio, dirty, eip);
            }
            Op::MemCopy { dst, src, len } => {
                let (from, to) = (
                    Span::Range { addr: src, len },
                    Span::Range { addr: dst, len },
                );
                self.check_pages(from, Self::av_code(false), false, dirty, eip);
                self.check_pages(to, Self::av_code(true), false, dirty, eip);
            }
            Op::MemFill { dst, len, .. } => {
                let span = Span::Range { addr: dst, len };
                self.check_pages(span, Self::av_code(true), false, dirty, eip);
            }
            _ => {}
        }
    }

    /// Pushes the old value of the bytes at the address in local `la`, which
    /// `Helper::Locked` changes.
    fn locked(
        &mut self,
        la: u32,
        mem: &Mem,
        operation: u32,
        val: V,
        expected: Option<V>,
        wide: bool,
    ) {
        self.local_get(la);
        if mem.offset != 0 {
            self.emit(W::I32Const(mem.offset as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::I32Const((operation | (mem.size as u32) << 8) as i32));
        for v in [Some(val), expected] {
            match v {
                Some(v) => {
                    self.get(v);
                    if !wide {
                        self.emit(W::I64ExtendI32U);
                    }
                }
                None => self.emit(W::I64Const(0)),
            }
        }
        self.call_helper(Helper::Locked);
        if !wide {
            self.emit(W::I32WrapI64);
        }
    }

    /// The checks before an atomic access. In protected mode those for code
    /// come before the write, too.
    fn check_atomic(&mut self, addr: V, mem: &Mem, dirty: StateMask, eip: u64) {
        let checks = self.m.cfg.mem_checks;
        if checks && (mem.space == Space::Guest || self.f.protected && mem.space != Space::Native) {
            self.check_addr(addr, mem.offset, true, dirty, eip);
        }
        if self.f.protected && mem.space != Space::Native {
            self.check_store_map(addr, mem.offset, mem.size, dirty, eip);
        }
    }

    /// Checks that [addr, addr+len) lies in the guest region.
    fn check_range(&mut self, addr: V, len: V, write: bool, dirty: StateMask, eip: u64) {
        if self.f.ty(addr) == Ty::I64 || self.mem64() {
            // In i64: fault if addr < NULL_LIMIT || addr + len - NULL_LIMIT > check
            let wide = self.f.ty(addr) == Ty::I64;
            self.get(addr);
            if !wide {
                self.emit(W::I64ExtendI32U);
            }
            self.emit(W::LocalTee(self.tmp_i64b));
            self.emit(W::I32WrapI64);
            self.local_set(self.tmp_i32b);
            self.local_get(self.tmp_i64b);
            self.emit(W::I64Const(NULL_LIMIT as i64));
            self.emit(W::I64LtU);
            self.local_get(self.tmp_i64b);
            self.get(len);
            if !wide {
                self.emit(W::I64ExtendI32U);
            }
            self.emit(W::I64Add);
            self.emit(W::I64Const(NULL_LIMIT as i64));
            self.emit(W::I64Sub);
            self.guest_check_i64();
            self.emit(W::I64GtU);
            self.emit(W::I32Or);
            self.emit(W::If(BlockType::Empty));
            self.raise(dirty & self.fault_sync(), Self::av_code(write), eip);
            self.emit(W::End);
            return;
        }
        if self.f.protected {
            // The sum can pass 4 GB.
            self.get(addr);
            self.emit(W::LocalTee(self.tmp_i32b));
            self.emit(W::I64ExtendI32U);
            self.get(len);
            self.emit(W::I64ExtendI32U);
            self.emit(W::I64Add);
            self.guest_check_i64();
            self.emit(W::I64GtU);
            self.emit(W::If(BlockType::Empty));
            self.raise(dirty & self.fault_sync(), Self::av_code(write), eip);
            self.emit(W::End);
            return;
        }
        // fault if addr < NULL_LIMIT || addr + len > guest_limit || overflow
        self.get(addr);
        self.local_set(self.tmp_i32b);
        self.get(addr);
        self.emit(W::I32Const(NULL_LIMIT as i32));
        self.emit(W::I32LtU);
        self.get(addr);
        self.get(len);
        self.emit(W::I32Add);
        self.emit(W::I32Const(NULL_LIMIT as i32));
        self.emit(W::I32Sub);
        self.guest_check_value();
        self.emit(W::I32GtU);
        self.emit(W::I32Or);
        self.emit(W::If(BlockType::Empty));
        self.raise(dirty & self.fault_sync(), Self::av_code(write), eip);
        self.emit(W::End);
    }

    /// Notifies the host for each code page in [addr, addr+len).
    fn fill_pattern(&mut self, dst: V, val: V, len: V, size: u8) {
        let cursor = self.tmp_i32b;
        let vectors_end = self.tmp_i32;
        let end = self.tmp_map;
        let pattern = self.new_local(ValType::V128);
        self.get(dst);
        self.local_set(cursor);
        self.get(dst);
        self.get(len);
        self.emit(W::I32Add);
        self.local_set(end);
        self.get(dst);
        self.get(len);
        self.emit(W::I32Const(-16));
        self.emit(W::I32And);
        self.emit(W::I32Add);
        self.local_set(vectors_end);

        self.get(val);
        self.emit(if size == 2 {
            W::I16x8Splat
        } else {
            W::I32x4Splat
        });
        self.local_set(pattern);
        self.emit(W::Loop(BlockType::Empty));
        self.local_get(cursor);
        self.local_get(pattern);
        self.emit(W::V128Store(memarg(0, 0)));
        self.fill_next(cursor, vectors_end, 16);
        self.emit(W::End);

        self.local_get(cursor);
        self.local_get(end);
        self.emit(W::I32Ne);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::Loop(BlockType::Empty));
        self.local_get(cursor);
        self.get(val);
        self.emit(if size == 2 {
            W::I32Store16(memarg(0, 0))
        } else {
            W::I32Store(memarg(0, 0))
        });
        self.fill_next(cursor, end, size);
        self.emit(W::End);
        self.emit(W::End);
        if self.m.cfg.smc_checks {
            self.check_code_write_range(dst, len);
        }
    }

    fn fill_next(&mut self, cursor: u32, end: u32, step: u8) {
        self.local_get(cursor);
        self.emit(W::I32Const(i32::from(step)));
        self.emit(W::I32Add);
        self.emit(W::LocalTee(cursor));
        self.local_get(end);
        self.emit(W::I32Ne);
        self.emit(W::BrIf(0));
    }

    fn check_code_write_range(&mut self, addr: V, len: V) {
        // if (code_writable) for (p = addr & ~0xfff; p < addr + len; p += 0x1000) check(p)
        self.code_writable();
        self.emit(W::If(BlockType::Empty));
        let wide = self.mem64();
        let p = if wide { self.tmp_i64 } else { self.tmp_i32 };
        let (and, add, ge, k_mask, k_page) = if wide {
            (
                W::I64And,
                W::I64Add,
                W::I64GeU,
                W::I64Const(!0xfff),
                W::I64Const(0x1000),
            )
        } else {
            (
                W::I32And,
                W::I32Add,
                W::I32GeU,
                W::I32Const(!0xfff),
                W::I32Const(0x1000),
            )
        };
        self.get_ma(addr);
        self.emit(k_mask);
        self.emit(and.clone());
        self.local_set(p);
        self.emit(W::Block(BlockType::Empty));
        self.emit(W::Loop(BlockType::Empty));
        self.local_get(p);
        self.get_ma(addr);
        self.get_ma(len);
        self.emit(add.clone());
        self.emit(ge);
        self.emit(W::BrIf(1));
        self.check_code_write(p, 0);
        self.local_get(p);
        self.emit(k_page);
        self.emit(add);
        self.local_set(p);
        self.emit(W::Br(0));
        self.emit(W::End);
        self.emit(W::End);
        self.emit(W::End);
    }
}

/// `mem` as accessed by a trapping access (see `FnGen::trap_access`).
fn trap_mem(mem: &Mem) -> Mem {
    Mem {
        offset: NULL_LIMIT,
        ..*mem
    }
}

/// Where the store map says that the code of `f` was written: the first of up
/// to eight of its bytes, and their `WRITTEN` bits. A store that crosses into
/// a page marks the one before it.
fn written_marks(f: &Function) -> Vec<(u32, u64)> {
    let starts = f.blocks.iter().flat_map(|b| {
        let insts = b.insts.iter().map(|inst| inst.eip);
        std::iter::once(b.addr).chain(insts)
    });
    // An instruction has up to 15 bytes.
    let pages = starts.flat_map(|a| [a >> 12, (a + 14) >> 12]);
    let bytes: std::collections::BTreeSet<u32> = pages
        .flat_map(|page| [(page as u32).saturating_sub(1), page as u32])
        .collect();
    let mut marks: Vec<(u32, u64)> = vec![];
    for byte in bytes {
        let first = match marks.last() {
            Some(&(first, _)) if byte - first < 8 => first,
            _ => {
                marks.push((byte, 0));
                byte
            }
        };
        let last = marks.last_mut().expect("just added");
        last.1 |= (store_map::WRITTEN as u64) << (8 * (byte - first));
    }
    marks
}

fn load_instr(ty: Ty, mem: &Mem, atomic: bool) -> W<'static> {
    let size = mem.size as u32;
    let ma = memarg(mem.offset, if atomic { size.trailing_zeros() } else { 0 });
    match (ty, size, mem.signed, atomic) {
        (Ty::I32, 1, false, false) => W::I32Load8U(ma),
        (Ty::I32, 1, true, false) => W::I32Load8S(ma),
        (Ty::I32, 2, false, false) => W::I32Load16U(ma),
        (Ty::I32, 2, true, false) => W::I32Load16S(ma),
        (Ty::I32, 4, _, false) => W::I32Load(ma),
        (Ty::I32, 1, _, true) => W::I32AtomicLoad8U(ma),
        (Ty::I32, 2, _, true) => W::I32AtomicLoad16U(ma),
        (Ty::I32, 4, _, true) => W::I32AtomicLoad(ma),
        (Ty::I64, 8, _, false) => W::I64Load(ma),
        (Ty::I64, 8, _, true) => W::I64AtomicLoad(ma),
        (Ty::I64, 4, false, _) => W::I64Load32U(ma),
        (Ty::I64, 4, true, _) => W::I64Load32S(ma),
        (Ty::I64, 2, false, _) => W::I64Load16U(ma),
        (Ty::I64, 2, true, _) => W::I64Load16S(ma),
        (Ty::I64, 1, false, _) => W::I64Load8U(ma),
        (Ty::I64, 1, true, _) => W::I64Load8S(ma),
        (Ty::F64, 8, _, _) => W::F64Load(ma),
        (Ty::F32, 4, _, _) => W::F32Load(ma),
        (Ty::V128, 16, _, _) => W::V128Load(ma),
        (Ty::V128, 8, _, _) => W::V128Load64Zero(ma),
        (Ty::V128, 4, _, _) => W::V128Load32Zero(ma),
        other => panic!("unsupported load {other:?}"),
    }
}

fn store_instr(ty: Ty, mem: &Mem, atomic: bool) -> W<'static> {
    let size = mem.size as u32;
    let ma = memarg(mem.offset, if atomic { size.trailing_zeros() } else { 0 });
    match (ty, size, atomic) {
        (Ty::I32, 1, false) => W::I32Store8(ma),
        (Ty::I32, 2, false) => W::I32Store16(ma),
        (Ty::I32, 4, false) => W::I32Store(ma),
        (Ty::I32, 1, true) => W::I32AtomicStore8(ma),
        (Ty::I32, 2, true) => W::I32AtomicStore16(ma),
        (Ty::I32, 4, true) => W::I32AtomicStore(ma),
        (Ty::I64, 8, false) => W::I64Store(ma),
        (Ty::I64, 8, true) => W::I64AtomicStore(ma),
        (Ty::I64, 4, _) => W::I64Store32(ma),
        (Ty::I64, 2, _) => W::I64Store16(ma),
        (Ty::I64, 1, _) => W::I64Store8(ma),
        (Ty::F64, 8, _) => W::F64Store(ma),
        (Ty::F32, 4, _) => W::F32Store(ma),
        (Ty::V128, 16, _) => W::V128Store(ma),
        other => panic!("unsupported store {other:?}"),
    }
}

fn rmw_instr(op: RmwOp, mem: &Mem, wide: bool) -> W<'static> {
    let size = mem.size as u32;
    let ma = memarg(mem.offset, size.trailing_zeros());
    if wide {
        return match op {
            RmwOp::Add => W::I64AtomicRmwAdd(ma),
            RmwOp::Sub => W::I64AtomicRmwSub(ma),
            RmwOp::And => W::I64AtomicRmwAnd(ma),
            RmwOp::Or => W::I64AtomicRmwOr(ma),
            RmwOp::Xor => W::I64AtomicRmwXor(ma),
            RmwOp::Xchg => W::I64AtomicRmwXchg(ma),
            RmwOp::Neg => unreachable!("no instruction negates"),
        };
    }
    match (op, size) {
        (RmwOp::Add, 1) => W::I32AtomicRmw8AddU(ma),
        (RmwOp::Add, 2) => W::I32AtomicRmw16AddU(ma),
        (RmwOp::Add, _) => W::I32AtomicRmwAdd(ma),
        (RmwOp::Sub, 1) => W::I32AtomicRmw8SubU(ma),
        (RmwOp::Sub, 2) => W::I32AtomicRmw16SubU(ma),
        (RmwOp::Sub, _) => W::I32AtomicRmwSub(ma),
        (RmwOp::And, 1) => W::I32AtomicRmw8AndU(ma),
        (RmwOp::And, 2) => W::I32AtomicRmw16AndU(ma),
        (RmwOp::And, _) => W::I32AtomicRmwAnd(ma),
        (RmwOp::Or, 1) => W::I32AtomicRmw8OrU(ma),
        (RmwOp::Or, 2) => W::I32AtomicRmw16OrU(ma),
        (RmwOp::Or, _) => W::I32AtomicRmwOr(ma),
        (RmwOp::Xor, 1) => W::I32AtomicRmw8XorU(ma),
        (RmwOp::Xor, 2) => W::I32AtomicRmw16XorU(ma),
        (RmwOp::Xor, _) => W::I32AtomicRmwXor(ma),
        (RmwOp::Xchg, 1) => W::I32AtomicRmw8XchgU(ma),
        (RmwOp::Xchg, 2) => W::I32AtomicRmw16XchgU(ma),
        (RmwOp::Xchg, _) => W::I32AtomicRmwXchg(ma),
        (RmwOp::Neg, _) => unreachable!("no instruction negates"),
    }
}

fn cmpxchg_instr(ty: Ty, mem: &Mem) -> W<'static> {
    let size = mem.size as u32;
    let ma = memarg(mem.offset, size.trailing_zeros());
    match (ty, size) {
        (Ty::I64, _) => W::I64AtomicRmwCmpxchg(ma),
        (_, 1) => W::I32AtomicRmw8CmpxchgU(ma),
        (_, 2) => W::I32AtomicRmw16CmpxchgU(ma),
        _ => W::I32AtomicRmwCmpxchg(ma),
    }
}

fn vec_instr(op: &VecOp) -> W<'static> {
    use Lane as L;
    match op {
        VecOp::Bin(b) => vbin_instr(*b),
        VecOp::Un(u) => vun_instr(*u),
        VecOp::Shl(l) => match l {
            L::I8 => W::I8x16Shl,
            L::I16 => W::I16x8Shl,
            L::I32 => W::I32x4Shl,
            _ => W::I64x2Shl,
        },
        VecOp::ShrS(l) => match l {
            L::I8 => W::I8x16ShrS,
            L::I16 => W::I16x8ShrS,
            L::I32 => W::I32x4ShrS,
            _ => W::I64x2ShrS,
        },
        VecOp::ShrU(l) => match l {
            L::I8 => W::I8x16ShrU,
            L::I16 => W::I16x8ShrU,
            L::I32 => W::I32x4ShrU,
            _ => W::I64x2ShrU,
        },
        VecOp::Shuffle(lanes) => W::I8x16Shuffle(*lanes),
        VecOp::Splat(l) => match l {
            L::I8 => W::I8x16Splat,
            L::I16 => W::I16x8Splat,
            L::I32 => W::I32x4Splat,
            L::I64 => W::I64x2Splat,
            L::F32 => W::F32x4Splat,
            L::F64 => W::F64x2Splat,
        },
        VecOp::Extract(l, i) => match l {
            L::I8 => W::I8x16ExtractLaneU(*i),
            L::I16 => W::I16x8ExtractLaneU(*i),
            L::I32 => W::I32x4ExtractLane(*i),
            L::I64 => W::I64x2ExtractLane(*i),
            L::F32 => W::F32x4ExtractLane(*i),
            L::F64 => W::F64x2ExtractLane(*i),
        },
        VecOp::Replace(l, i) => match l {
            L::I8 => W::I8x16ReplaceLane(*i),
            L::I16 => W::I16x8ReplaceLane(*i),
            L::I32 => W::I32x4ReplaceLane(*i),
            L::I64 => W::I64x2ReplaceLane(*i),
            L::F32 => W::F32x4ReplaceLane(*i),
            L::F64 => W::F64x2ReplaceLane(*i),
        },
        VecOp::Bitmask(l) => match l {
            L::I8 => W::I8x16Bitmask,
            L::I16 => W::I16x8Bitmask,
            L::I32 | L::F32 => W::I32x4Bitmask,
            _ => W::I64x2Bitmask,
        },
        VecOp::Zero => W::V128Const(0),
    }
}

fn vbin_instr(op: VBin) -> W<'static> {
    use VBin::*;
    match op {
        I8x16Add => W::I8x16Add,
        I8x16Sub => W::I8x16Sub,
        I8x16AddSatS => W::I8x16AddSatS,
        I8x16AddSatU => W::I8x16AddSatU,
        I8x16SubSatS => W::I8x16SubSatS,
        I8x16SubSatU => W::I8x16SubSatU,
        I8x16Eq => W::I8x16Eq,
        I8x16GtS => W::I8x16GtS,
        I8x16MinU => W::I8x16MinU,
        I8x16MaxU => W::I8x16MaxU,
        I8x16AvgrU => W::I8x16AvgrU,
        I8x16NarrowI16x8S => W::I8x16NarrowI16x8S,
        I8x16NarrowI16x8U => W::I8x16NarrowI16x8U,
        I16x8Add => W::I16x8Add,
        I16x8Sub => W::I16x8Sub,
        I16x8AddSatS => W::I16x8AddSatS,
        I16x8AddSatU => W::I16x8AddSatU,
        I16x8SubSatS => W::I16x8SubSatS,
        I16x8SubSatU => W::I16x8SubSatU,
        I16x8Mul => W::I16x8Mul,
        I16x8Eq => W::I16x8Eq,
        I16x8GtS => W::I16x8GtS,
        I16x8MinS => W::I16x8MinS,
        I16x8MaxS => W::I16x8MaxS,
        I16x8AvgrU => W::I16x8AvgrU,
        I16x8NarrowI32x4S => W::I16x8NarrowI32x4S,
        I16x8NarrowI32x4U => W::I16x8NarrowI32x4U,
        I32x4Add => W::I32x4Add,
        I32x4Sub => W::I32x4Sub,
        I32x4Mul => W::I32x4Mul,
        I32x4Eq => W::I32x4Eq,
        I32x4GtS => W::I32x4GtS,
        I32x4DotI16x8S => W::I32x4DotI16x8S,
        I32x4ExtMulLowI16x8S => W::I32x4ExtMulLowI16x8S,
        I32x4ExtMulHighI16x8S => W::I32x4ExtMulHighI16x8S,
        I32x4ExtMulLowI16x8U => W::I32x4ExtMulLowI16x8U,
        I32x4ExtMulHighI16x8U => W::I32x4ExtMulHighI16x8U,
        I64x2Add => W::I64x2Add,
        I64x2Sub => W::I64x2Sub,
        I64x2Eq => W::I64x2Eq,
        I64x2ExtMulLowI32x4U => W::I64x2ExtMulLowI32x4U,
        F32x4Add => W::F32x4Add,
        F32x4Sub => W::F32x4Sub,
        F32x4Mul => W::F32x4Mul,
        F32x4Div => W::F32x4Div,
        F32x4Eq => W::F32x4Eq,
        F32x4Ne => W::F32x4Ne,
        F32x4Lt => W::F32x4Lt,
        F32x4Le => W::F32x4Le,
        F32x4Pmin => W::F32x4PMin,
        F32x4Pmax => W::F32x4PMax,
        F64x2Add => W::F64x2Add,
        F64x2Sub => W::F64x2Sub,
        F64x2Mul => W::F64x2Mul,
        F64x2Div => W::F64x2Div,
        F64x2Eq => W::F64x2Eq,
        F64x2Ne => W::F64x2Ne,
        F64x2Lt => W::F64x2Lt,
        F64x2Le => W::F64x2Le,
        F64x2Pmin => W::F64x2PMin,
        F64x2Pmax => W::F64x2PMax,
        V128And => W::V128And,
        V128Or => W::V128Or,
        V128Xor => W::V128Xor,
        V128AndNot => W::V128AndNot,
    }
}

fn vun_instr(op: VUn) -> W<'static> {
    use VUn::*;
    match op {
        V128Not => W::V128Not,
        F32x4Sqrt => W::F32x4Sqrt,
        F64x2Sqrt => W::F64x2Sqrt,
        F32x4Nearest => W::F32x4Nearest,
        F32x4Floor => W::F32x4Floor,
        F32x4Ceil => W::F32x4Ceil,
        F32x4Trunc => W::F32x4Trunc,
        F64x2Nearest => W::F64x2Nearest,
        F64x2Floor => W::F64x2Floor,
        F64x2Ceil => W::F64x2Ceil,
        F64x2Trunc => W::F64x2Trunc,
        F32x4ConvertI32x4S => W::F32x4ConvertI32x4S,
        I32x4TruncSatF32x4S => W::I32x4TruncSatF32x4S,
        F64x2ConvertLowI32x4S => W::F64x2ConvertLowI32x4S,
        I32x4TruncSatF64x2SZero => W::I32x4TruncSatF64x2SZero,
        F32x4DemoteF64x2Zero => W::F32x4DemoteF64x2Zero,
        F64x2PromoteLowF32x4 => W::F64x2PromoteLowF32x4,
        I16x8ExtAddPairwiseI8x16U => W::I16x8ExtAddPairwiseI8x16U,
        I32x4ExtAddPairwiseI16x8U => W::I32x4ExtAddPairwiseI16x8U,
    }
}

#[inline(always)]
fn bin_instr(op: BinOp) -> W<'static> {
    use BinOp::*;
    match op {
        I32Add => W::I32Add,
        I32Sub => W::I32Sub,
        I32Mul => W::I32Mul,
        I32DivS => W::I32DivS,
        I32DivU => W::I32DivU,
        I32RemS => W::I32RemS,
        I32RemU => W::I32RemU,
        I32And => W::I32And,
        I32Or => W::I32Or,
        I32Xor => W::I32Xor,
        I32Shl => W::I32Shl,
        I32ShrS => W::I32ShrS,
        I32ShrU => W::I32ShrU,
        I32Rotl => W::I32Rotl,
        I32Rotr => W::I32Rotr,
        I32Eq => W::I32Eq,
        I32Ne => W::I32Ne,
        I32LtS => W::I32LtS,
        I32LtU => W::I32LtU,
        I32GtS => W::I32GtS,
        I32GtU => W::I32GtU,
        I32LeS => W::I32LeS,
        I32LeU => W::I32LeU,
        I32GeS => W::I32GeS,
        I32GeU => W::I32GeU,
        I64Add => W::I64Add,
        I64Sub => W::I64Sub,
        I64Mul => W::I64Mul,
        I64DivS => W::I64DivS,
        I64DivU => W::I64DivU,
        I64RemS => W::I64RemS,
        I64RemU => W::I64RemU,
        I64And => W::I64And,
        I64Or => W::I64Or,
        I64Xor => W::I64Xor,
        I64Shl => W::I64Shl,
        I64ShrS => W::I64ShrS,
        I64ShrU => W::I64ShrU,
        I64Eq => W::I64Eq,
        I64Ne => W::I64Ne,
        I64LtS => W::I64LtS,
        I64LtU => W::I64LtU,
        I64GtS => W::I64GtS,
        I64GtU => W::I64GtU,
        I64LeS => W::I64LeS,
        I64LeU => W::I64LeU,
        I64GeS => W::I64GeS,
        I64GeU => W::I64GeU,
        I64Rotl => W::I64Rotl,
        I64Rotr => W::I64Rotr,
        F64Add => W::F64Add,
        F64Sub => W::F64Sub,
        F64Mul => W::F64Mul,
        F64Div => W::F64Div,
        F64Min => W::F64Min,
        F64Max => W::F64Max,
        F64Copysign => W::F64Copysign,
        F64Eq => W::F64Eq,
        F64Ne => W::F64Ne,
        F64Lt => W::F64Lt,
        F64Gt => W::F64Gt,
        F64Le => W::F64Le,
        F64Ge => W::F64Ge,
        F32Add => W::F32Add,
        F32Sub => W::F32Sub,
        F32Mul => W::F32Mul,
        F32Div => W::F32Div,
        F32Min => W::F32Min,
        F32Max => W::F32Max,
        F32Eq => W::F32Eq,
        F32Lt => W::F32Lt,
        F32Le => W::F32Le,
    }
}

#[inline(always)]
fn un_instr(op: UnOp) -> W<'static> {
    use UnOp::*;
    match op {
        I32Eqz => W::I32Eqz,
        I32Clz => W::I32Clz,
        I32Ctz => W::I32Ctz,
        I32Popcnt => W::I32Popcnt,
        I32Extend8S => W::I32Extend8S,
        I32Extend16S => W::I32Extend16S,
        I64Eqz => W::I64Eqz,
        I64ExtendI32S => W::I64ExtendI32S,
        I64ExtendI32U => W::I64ExtendI32U,
        I32WrapI64 => W::I32WrapI64,
        I64Clz => W::I64Clz,
        I64Ctz => W::I64Ctz,
        I64Popcnt => W::I64Popcnt,
        I64Extend8S => W::I64Extend8S,
        I64Extend16S => W::I64Extend16S,
        I64Extend32S => W::I64Extend32S,
        F64ConvertI64U => W::F64ConvertI64U,
        F32ConvertI64S => W::F32ConvertI64S,
        I64TruncSatF32S => W::I64TruncSatF32S,
        F64Neg => W::F64Neg,
        F64Abs => W::F64Abs,
        F64Sqrt => W::F64Sqrt,
        F64Ceil => W::F64Ceil,
        F64Floor => W::F64Floor,
        F64Trunc => W::F64Trunc,
        F64Nearest => W::F64Nearest,
        F64ConvertI32S => W::F64ConvertI32S,
        F64ConvertI64S => W::F64ConvertI64S,
        F64PromoteF32 => W::F64PromoteF32,
        F32DemoteF64 => W::F32DemoteF64,
        F32ConvertI32S => W::F32ConvertI32S,
        I32TruncSatF64S => W::I32TruncSatF64S,
        I64TruncSatF64S => W::I64TruncSatF64S,
        I32TruncSatF32S => W::I32TruncSatF32S,
        F64ReinterpretI64 => W::F64ReinterpretI64,
        I64ReinterpretF64 => W::I64ReinterpretF64,
        F32ReinterpretI32 => W::F32ReinterpretI32,
        I32ReinterpretF32 => W::I32ReinterpretF32,
    }
}

// ---- Helpers --------------------------------------------------------------------

/// Emits an expression tree; `map` gives the locals for FR, FA, FB, FC.
fn emit_e(out: &mut Vec<W<'static>>, e: &E, map: [u32; 4]) {
    match e {
        E::Fr => out.push(W::LocalGet(map[0])),
        E::Fa => out.push(W::LocalGet(map[1])),
        E::Fb => out.push(W::LocalGet(map[2])),
        E::Fc => out.push(W::LocalGet(map[3])),
        E::K(c) => out.push(W::I32Const(*c as i32)),
        E::K64(c) => out.push(W::I64Const(*c as i64)),
        E::Bin(op, a, b) => {
            emit_e(out, a, map);
            emit_e(out, b, map);
            out.push(bin_instr(*op));
        }
        E::Un(op, a) => {
            emit_e(out, a, map);
            out.push(un_instr(*op));
        }
    }
}

/// Evaluate only the flags read by the condition. Equal expressions use
/// the same branch target and each pair of conditions shares one formula.
fn gen_lazy_condition(out: &mut Vec<W<'static>>, mask: u8, eflags: u32) {
    let groups: Vec<u8> = (0..8).filter(|cc| mask & (1 << cc) != 0).collect();
    let fallback = groups.len() as u32;
    out.push(W::Block(BlockType::Empty));
    for _ in &groups {
        out.push(W::Block(BlockType::Empty));
    }
    out.push(W::LocalGet(0));
    out.push(W::I32Const(1));
    out.push(W::I32ShrU);
    out.push(W::I32Const(7));
    out.push(W::I32And);
    let branches = (0..8)
        .map(|cc| {
            groups
                .iter()
                .position(|g| *g == cc)
                .map_or(fallback, |i| i as u32)
        })
        .collect::<Vec<_>>();
    out.push(W::BrTable(Cow::Owned(branches), fallback));

    let kinds: Vec<_> = flags::all_kinds().collect();
    for cc in groups {
        out.push(W::End);
        let cc = Cc::from_u8(cc * 2);
        let mut formulas = Vec::new();
        let indices: Vec<_> = kinds
            .iter()
            .map(|&kind| {
                let formula = flags::cond(cc, kind);
                formulas
                    .iter()
                    .position(|e| *e == formula)
                    .unwrap_or_else(|| {
                        formulas.push(formula);
                        formulas.len() - 1
                    }) as u32
            })
            .collect();

        out.push(W::Block(BlockType::Empty));
        for _ in &formulas {
            out.push(W::Block(BlockType::Empty));
        }
        // Match the kind indexing of the i386 EFLAGS helper.
        out.push(W::LocalGet(1));
        out.push(W::I32Const(0xff));
        out.push(W::I32And);
        out.push(W::I32Const(3));
        out.push(W::I32Mul);
        out.push(W::LocalGet(1));
        out.push(W::I32Const(8));
        out.push(W::I32ShrU);
        out.push(W::I32Const(3));
        out.push(W::I32And);
        out.push(W::I32Add);
        out.push(W::BrTable(Cow::Owned(indices), formulas.len() as u32));
        let result = |out: &mut Vec<W<'static>>| {
            out.push(W::LocalGet(0));
            out.push(W::I32Const(1));
            out.push(W::I32And);
            out.push(W::I32Xor);
            out.push(W::Return);
        };
        for formula in &formulas {
            out.push(W::End);
            emit_e(out, formula, [2, 3, 4, 5]);
            result(out);
        }
        out.push(W::End);
        emit_e(out, &flags::cond_from_eflags(cc, E::Fr), [2; 4]);
        result(out);
    }
    out.push(W::End);
    gen_eager_condition(out, eflags);
}

fn gen_eager_condition(out: &mut Vec<W<'static>>, eflags: u32) {
    for p in 1..=5 {
        out.push(W::LocalGet(p));
    }
    out.push(W::Call(eflags));
    out.push(W::LocalSet(6));
    out.push(W::Block(BlockType::Empty));
    for _ in 0..16 {
        out.push(W::Block(BlockType::Empty));
    }
    out.push(W::LocalGet(0));
    out.push(W::I32Const(15));
    out.push(W::I32And);
    out.push(W::BrTable(Cow::Owned((0..16).collect()), 16));
    for cc in 0..16u8 {
        out.push(W::End);
        let e = flags::cond_from_eflags(Cc::from_u8(cc), E::Fr);
        emit_e(out, &e, [6, 6, 6, 6]);
        out.push(W::Return);
    }
    out.push(W::End);
    out.push(W::I32Const(0));
}

/// The memory that a helper works on.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HelperMemory {
    /// Its addresses have 64 bits.
    wide: bool,
    /// Other processors change it at the same time.
    parallel: bool,
}

// Helper bodies depend only on the helper, the Eflags index, the condition
// set and the memory, and most modules carry the same few: encode each once
// per thread.
type HelperKey = (Helper, u32, u8, HelperMemory);
thread_local! {
    static HELPER_BODIES: std::cell::RefCell<HashMap<HelperKey, Vec<u8>>> = std::cell::RefCell::new(HashMap::new());
}

/// `eflags`: the function index of the Eflags helper.
fn gen_helper(
    h: Helper,
    eflags: u32,
    lazy_conditions: u8,
    memory: HelperMemory,
) -> wasm_encoder::Function {
    let mut out: Vec<W<'static>> = vec![];
    let mut locals: Vec<ValType> = vec![];
    match h {
        Helper::Eflags => {
            // params: fk fr fa fb fc
            let kinds: Vec<u32> = flags::all_kinds().collect();
            let n = kinds.len() as u32;
            out.push(W::Block(BlockType::Empty)); // default
            for _ in 0..n {
                out.push(W::Block(BlockType::Empty));
            }
            // idx = op * 3 + width_code, or n when op is out of range.
            out.push(W::LocalGet(0));
            out.push(W::I32Const(0xff));
            out.push(W::I32And);
            out.push(W::I32Const(3));
            out.push(W::I32Mul);
            out.push(W::LocalGet(0));
            out.push(W::I32Const(8));
            out.push(W::I32ShrU);
            out.push(W::I32Const(3));
            out.push(W::I32And);
            out.push(W::I32Add);
            out.push(W::BrTable(Cow::Owned((0..n).collect()), n));
            for &k in &kinds {
                out.push(W::End);
                emit_e(&mut out, &flags::eflags(k), [1, 2, 3, 4]);
                out.push(W::Return);
            }
            out.push(W::End);
            out.push(W::LocalGet(1));
            out.push(W::I32Const(crate::abi::flags::ARITH as i32));
            out.push(W::I32And);
        }
        Helper::EvalCond => {
            // params: cc fk fr fa fb fc; local 6 holds EFLAGS on the fallback path.
            locals.push(ValType::I32);
            if lazy_conditions != 0 {
                gen_lazy_condition(&mut out, lazy_conditions, eflags);
            } else {
                gen_eager_condition(&mut out, eflags);
            }
        }
        Helper::Eflags64 => {
            // params: fk (i32), fr fa fb fc (i64)
            let kinds: Vec<u32> = flags::all_kinds64().collect();
            let n = kinds.len() as u32;
            out.push(W::Block(BlockType::Empty)); // default
            for _ in 0..n {
                out.push(W::Block(BlockType::Empty));
            }
            // idx = op * 4 + width_code, or n when op is out of range.
            out.push(W::LocalGet(0));
            out.push(W::I32Const(0xff));
            out.push(W::I32And);
            out.push(W::I32Const(2));
            out.push(W::I32Shl);
            out.push(W::LocalGet(0));
            out.push(W::I32Const(8));
            out.push(W::I32ShrU);
            out.push(W::I32Const(3));
            out.push(W::I32And);
            out.push(W::I32Add);
            out.push(W::BrTable(Cow::Owned((0..n).collect()), n));
            for &k in &kinds {
                out.push(W::End);
                emit_e(&mut out, &flags::for_x64(flags::eflags(k), k), [1, 2, 3, 4]);
                out.push(W::Return);
            }
            out.push(W::End);
            out.push(W::LocalGet(1));
            out.push(W::I32WrapI64);
            out.push(W::I32Const(crate::abi::flags::ARITH as i32));
            out.push(W::I32And);
        }
        Helper::EvalCond64 => {
            // params: cc fk (i32) fr fa fb fc (i64); local 6 = eflags
            locals.push(ValType::I32);
            for p in 1..=5 {
                out.push(W::LocalGet(p));
            }
            out.push(W::Call(eflags));
            out.push(W::LocalSet(6));
            out.push(W::Block(BlockType::Empty));
            for _ in 0..16 {
                out.push(W::Block(BlockType::Empty));
            }
            out.push(W::LocalGet(0));
            out.push(W::I32Const(15));
            out.push(W::I32And);
            out.push(W::BrTable(Cow::Owned((0..16).collect()), 16));
            for cc in 0..16u8 {
                out.push(W::End);
                let e = flags::cond_from_eflags(Cc::from_u8(cc), E::Fr);
                emit_e(&mut out, &e, [6, 6, 6, 6]);
                out.push(W::Return);
            }
            out.push(W::End);
            out.push(W::I32Const(0));
        }
        Helper::Tsc => tsc::generate(&mut out, &mut locals, memory),
        Helper::DivU128 => {
            // params: hi lo d (i64); locals: 3 = i (i32), 4 = top bit (i64).
            // Restoring division, one quotient bit per round; hi < d keeps
            // the remainder in 64 bits (with the bit shifted out in local 4).
            locals.push(ValType::I32);
            locals.push(ValType::I64);
            out.push(W::I32Const(64));
            out.push(W::LocalSet(3));
            out.push(W::Loop(BlockType::Empty));
            // top = hi >> 63; hi = hi << 1 | lo >> 63; lo <<= 1
            out.push(W::LocalGet(0));
            out.push(W::I64Const(63));
            out.push(W::I64ShrU);
            out.push(W::LocalSet(4));
            out.push(W::LocalGet(0));
            out.push(W::I64Const(1));
            out.push(W::I64Shl);
            out.push(W::LocalGet(1));
            out.push(W::I64Const(63));
            out.push(W::I64ShrU);
            out.push(W::I64Or);
            out.push(W::LocalSet(0));
            out.push(W::LocalGet(1));
            out.push(W::I64Const(1));
            out.push(W::I64Shl);
            out.push(W::LocalSet(1));
            // if (top || hi >= d) { hi -= d; lo |= 1 }
            out.push(W::LocalGet(4));
            out.push(W::I32WrapI64);
            out.push(W::LocalGet(0));
            out.push(W::LocalGet(2));
            out.push(W::I64GeU);
            out.push(W::I32Or);
            out.push(W::If(BlockType::Empty));
            out.push(W::LocalGet(0));
            out.push(W::LocalGet(2));
            out.push(W::I64Sub);
            out.push(W::LocalSet(0));
            out.push(W::LocalGet(1));
            out.push(W::I64Const(1));
            out.push(W::I64Or);
            out.push(W::LocalSet(1));
            out.push(W::End);
            out.push(W::LocalGet(3));
            out.push(W::I32Const(1));
            out.push(W::I32Sub);
            out.push(W::LocalTee(3));
            out.push(W::BrIf(0));
            out.push(W::End);
            out.push(W::LocalGet(1));
        }
        Helper::Locked => locked::generate(&mut out, &mut locals),
        _ => crate::fpu_helpers::gen(h, &mut out, &mut locals),
    }
    out.push(W::End);
    let mut f = wasm_encoder::Function::new_with_locals_types(locals);
    for i in &out {
        f.instruction(i);
    }
    f
}

#[cfg(test)]
mod tests {
    #[test]
    fn eflags_helper_first() {
        let needs = super::Needs::of_module(std::iter::empty());
        assert_eq!(
            needs.helper_index(crate::ir::Helper::Eflags),
            super::F_FIRST_OPTIONAL
        );
    }

    /// Sums that nest on the left and on the right, deeper than the stack is.
    #[test]
    fn an_expression_can_be_as_long_as_its_block() {
        use crate::ir::*;
        const SUMS: usize = 100_000;
        let code = |left: bool| {
            let mut f = Function::new(0x1000);
            f.new_block(0x1000);
            let mut sum = f.new_vreg(Ty::I32);
            let mut ops = vec![(sum, Op::Copy(EBX))];
            for _ in 0..SUMS {
                let last = std::mem::replace(&mut sum, f.new_vreg(Ty::I32));
                let (a, b) = if left {
                    let three = f.new_vreg(Ty::I32);
                    ops.push((three, Op::Const(3)));
                    (last, three)
                } else {
                    (ECX, last)
                };
                ops.push((sum, Op::Bin(BinOp::I32Add, a, b)));
            }
            let eip = f.entry;
            let insts = ops.into_iter().map(|(dst, op)| Inst {
                dst: Some(dst),
                op,
                eip,
            });
            f.blocks[0].insts.extend(insts);
            let state = Inst {
                dst: Some(EAX),
                op: Op::Copy(sum),
                eip,
            };
            f.blocks[0].insts.push(state);
            f.blocks[0].term = Term::Ret(EAX);
            let cfg = super::CodegenConfig::default();
            let gen = super::ModuleGen::new(&cfg, std::slice::from_ref(&f));
            let f = std::borrow::Cow::Owned(f);
            let code = gen.function_code(f, &mut super::Scratch::default());
            code.code().to_vec()
        };
        let both = move || [code(true), code(false)];
        let small = std::thread::Builder::new().stack_size(256 << 10);
        let both = small.spawn(both).unwrap().join().unwrap();
        const GET: u8 = 0x20;
        const ADD: u8 = 0x6a;
        let mut windows = both[1].windows(5);
        let innermost = windows.find(|w| [w[0], w[2], w[4]] == [GET, GET, ADD]);
        let (ecx, ebx) = innermost.map(|w| (w[1], w[3])).unwrap();
        let left = [0x41, 3, ADD].repeat(SUMS);
        let right = [[GET, ecx].repeat(SUMS), vec![GET, ebx], vec![ADD; SUMS]].concat();
        let find = |code: &[u8], part: &[u8]| code.windows(part.len()).any(|w| w == part);
        assert!(find(&both[0], &left));
        assert!(find(&both[1], &right));
    }

    /// `add [eax], al` over and over, which zeros in a code section decode to.
    #[test]
    fn looking_up_checks_and_sums_grows_with_the_block() {
        use crate::ir::*;
        let looked_at = |adds: usize| {
            let mut f = Function::new(0x1000);
            f.new_block(0x1000);
            for _ in 0..adds {
                let [byte, sum, mask, low] = [(); 4].map(|_| f.new_vreg(Ty::I32));
                let (addr, mem) = (EAX, Mem::guest(1));
                let ops = [
                    (Some(byte), Op::Load { addr, mem }),
                    (Some(sum), Op::Bin(BinOp::I32Add, byte, EAX)),
                    (Some(mask), Op::Const(0xff)),
                    (Some(low), Op::Bin(BinOp::I32And, sum, mask)),
                    (
                        None,
                        Op::Store {
                            addr,
                            val: low,
                            mem,
                        },
                    ),
                ];
                let eip = f.entry;
                let insts = ops.into_iter().map(|(dst, op)| Inst { dst, op, eip });
                f.blocks[0].insts.extend(insts);
            }
            f.blocks[0].term = Term::Ret(EAX);
            let cfg = super::CodegenConfig::default();
            let gen = super::ModuleGen::new(&cfg, std::slice::from_ref(&f));
            let mut scratch = super::Scratch::default();
            gen.function_code(std::borrow::Cow::Borrowed(&f), &mut scratch);
            scratch.tables.looked_at.get()
        };
        let (once, twice) = (looked_at(20_000), looked_at(40_000));
        assert!((20_000..=100_000).contains(&once), "{once}");
        assert!(twice <= 2 * once + 10, "{once}, then {twice}");
    }
}
