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

use crate::abi::{self, addr::NULL_LIMIT, cpu, cpu64, fault, imports, native_layout, store_map};
use crate::discover::CodeSource;
use crate::flags::{self, E};
use crate::ir::*;
use crate::opt::{self, Analysis, StateMask, ALL_STATE, FAULT_SYNC};
use crate::osr;
use crate::reducible::{self, Cfg};

mod encode;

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

#[derive(Debug, Clone)]
pub struct CodegenConfig {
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
    /// Lower `lock`-prefixed read-modify-writes and `cmpxchg` to WebAssembly
    /// atomics. Without, they are a plain load and store: equivalent while
    /// guest threads never run in parallel (the runtimes run one at a time,
    /// and never in the middle of an instruction), and far cheaper than
    /// sequentially consistent atomics on shared memory.
    pub atomics: bool,
}

impl Default for CodegenConfig {
    fn default() -> Self {
        CodegenConfig {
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

// Imported function indices. Native implementations (`Term::Native`,
// `Term::NativeTry`) follow, one import each, in the order of
// `ModuleGen::natives`.
const F_FAULT: u32 = 0;
const F_MATH: u32 = 1;
/// Math.sin and Math.cos themselves, which engines call without going
/// through JavaScript (the other operations go through `math`).
const F_SIN: u32 = 2;
const F_COS: u32 = 3;
const F_PREEMPT: u32 = 4;
const F_FIRST_NATIVE: u32 = 5;

// Imported global indices.
const G_TABLE_BASE: u32 = 0;
const G_LOOKUP_L1: u32 = 1;
const G_GUEST_CHECK: u32 = 2;
const G_STORE_MAP: u32 = 3;
const G_ZERO_L2: u32 = 4;
const G_TICK: u32 = 5;
/// 64-bit code only.
const G_CODE_PAGES: u32 = 6;

/// Translated calls nested in WebAssembly calls before one returns to the
/// dispatch loop instead (`call_depth_enter`). Browsers give a worker
/// about 1 MB of stack; translated frames take up to a few hundred bytes.
const MAX_CALL_DEPTH: u32 = 1000;

/// How far (bytes) a load may be from an address that passed a check and
/// still skip its own (see `check_covered`).
const CHECK_WINDOW: u32 = 0x8000 - 16;
/// How many bytes one store-map lookup covers (see `record_spans`): no more
/// than a page, so that they touch at most the next one.
const RECORD_SPAN: i32 = 0x1000;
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
    helpers: Vec<Helper>,
    lazy_conditions: u8,
    /// Names of the native implementations the functions leave through or
    /// try, with the number of constant arguments they take after the CPU
    /// state.
    natives: Vec<(&'static str, usize)>,
    /// Symbol names by x86 address, for the name section.
    names: Option<&'a HashMap<u64, String>>,
    /// The x86 code, to describe trapping accesses' memory operands in
    /// `wwt.traps`.
    code: Option<&'a dyn CodeSource>,
    smc_ranges: Vec<(u32, u32)>,
}

impl<'a> ModuleGen<'a> {
    pub fn new(cfg: &'a CodegenConfig, funcs: &[Function]) -> ModuleGen<'a> {
        let mut func_index =
            HashMap::with_capacity_and_hasher(funcs.len(), BuildHasherDefault::default());
        for (i, f) in funcs.iter().enumerate() {
            func_index.insert(f.entry, i as u32);
        }
        // The flag helpers come first, in every module.
        let mut helpers = vec![Helper::Eflags, Helper::EvalCond];
        let mut natives = vec![];
        let mut lazy_conditions = 0;
        for f in funcs {
            for b in &f.blocks {
                let native = match &b.term {
                    Term::Native(n) => Some((*n, 0)),
                    Term::NativeTry { name, args, .. } => Some((*name, args.len())),
                    _ => None,
                };
                if let Some(n) = native {
                    if !natives.contains(&n) {
                        natives.push(n);
                    }
                }
                for (i, inst) in b.insts.iter().enumerate() {
                    if matches!(inst.op, Op::RoundPc { .. })
                        && !helpers.contains(&Helper::RoundSignificand24)
                    {
                        helpers.push(Helper::RoundSignificand24);
                    }
                    if let Op::CallHelper(h, args) = &inst.op {
                        if *h == Helper::EvalCond {
                            let cc = b.insts[..i].iter().rfind(|inst| inst.dst == Some(args[0]));
                            lazy_conditions |= match cc.map(|inst| &inst.op) {
                                Some(Op::Const(c)) => 1 << ((c & 15) >> 1),
                                _ => u8::MAX,
                            };
                        }
                        if *h == Helper::EvalCond64 && !helpers.contains(&Helper::Eflags64) {
                            helpers.push(Helper::Eflags64);
                        }
                        if !helpers.contains(h) {
                            helpers.push(*h);
                        }
                    }
                }
            }
        }
        let code64 = cfg.mem64 && funcs.first().is_some_and(|f| f.mode == Mode::X64);
        ModuleGen {
            cfg,
            func_index,
            code64,
            helpers,
            lazy_conditions,
            natives,
            names: None,
            code: None,
            smc_ranges: Vec::new(),
        }
    }

    /// The x86 code the functions come from (see `ModuleGen::code`).
    pub fn with_code(mut self, code: &'a dyn CodeSource) -> Self {
        self.code = Some(code);
        self
    }

    /// Sets whether code addresses are 64-bit (by default, whether the
    /// first function is x86-64 code on a 64-bit memory).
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

    fn num_func_imports(&self) -> u32 {
        F_FIRST_NATIVE + self.natives.len() as u32
    }

    fn native_func_index(&self, name: &str) -> u32 {
        F_FIRST_NATIVE + self.natives.iter().position(|n| n.0 == name).unwrap() as u32
    }

    fn helper_func_index(&self, h: Helper) -> u32 {
        self.num_func_imports() + self.helpers.iter().position(|x| *x == h).unwrap() as u32
    }

    fn translated_func_index(&self, i: u32) -> u32 {
        self.num_func_imports() + self.helpers.len() as u32 + i
    }

    pub fn direct_target(&self, addr: u64) -> Option<u32> {
        self.func_index
            .get(&addr)
            .map(|&i| self.translated_func_index(i))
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

    pub fn with_smc_ranges(mut self, ranges: Vec<(u32, u32)>) -> Self {
        self.smc_ranges = ranges;
        self
    }

    /// Generates the module bytes.
    pub fn build(self, funcs: &[Function], meta_json: &str) -> Vec<u8> {
        self.build_reporting(funcs, meta_json, None)
    }

    pub(crate) fn build_reporting(
        self,
        funcs: &[Function],
        meta_json: &str,
        mut progress: Option<&mut dyn FnMut(usize)>,
    ) -> Vec<u8> {
        let mut part = self.begin(funcs);
        let mut scratch = Scratch::default();
        let total: usize = funcs.iter().map(size).sum();
        let mut done = 0;
        for (index, f) in funcs.iter().enumerate() {
            let size = size(f);
            part.make_room(done, size, total - done);
            self.generate(f, &mut scratch, &mut part);
            done += size;
            if (index + 1) % 64 == 0 || index + 1 == funcs.len() {
                if let Some(progress) = &mut progress {
                    progress(index + 1);
                }
            }
        }
        self.finish(funcs, meta_json, part, vec![])
    }

    /// The start of the module: everything before the first function's code.
    /// The part it returns is the first of the module's code.
    pub fn begin(&self, funcs: &[Function]) -> Part {
        let mut module = Module::new();
        let at = self.addr_type();
        let ct = self.code_type();
        for f in funcs {
            assert_eq!(
                f.mem64, self.cfg.mem64,
                "function and module memory width differ"
            );
            assert_eq!(
                f.mode == Mode::X64 && f.mem64,
                self.code64,
                "function and module code width differ"
            );
        }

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
        for h in &self.helpers {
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
        for &(_, nargs) in &self.natives {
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
        // Native implementations follow (F_FIRST_NATIVE on).
        for (&(n, _), &t) in self.natives.iter().zip(&native_type_idx) {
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
        for _ in funcs {
            fsec.function(T_FN);
        }
        module.section(&fsec);

        // Element segment placing translated functions at table_base.
        let mut elems = ElementSection::new();
        let idxs: Vec<u32> = (0..funcs.len() as u32)
            .map(|i| self.translated_func_index(i))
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
            self.helper_func_index(Helper::Eflags),
        );
        module.section(&exports);

        module.section(&elems);

        // Code: room for the section's header, which `finish` writes when it
        // knows the size, and the helpers.
        let mut bytes = module.finish();
        bytes.resize(bytes.len() + self.code_header_len(funcs), 0);
        let mut part = Part {
            start: bytes.len(),
            bytes,
            ..Part::default()
        };
        let eflags = self.helper_func_index(Helper::Eflags);
        for h in self.helpers.clone() {
            let eflags = match h {
                Helper::EvalCond64 => self.helper_func_index(Helper::Eflags64),
                _ => eflags,
            };
            HELPER_BODIES.with(|cache| {
                let mut cache = cache.borrow_mut();
                let body = cache
                    .entry((h, eflags, self.lazy_conditions))
                    .or_insert_with(|| gen_helper(h, eflags, self.lazy_conditions).into_raw_body());
                encode::index(&mut part.bytes, body.len() as u32);
                part.bytes.extend_from_slice(body);
            });
        }
        part
    }

    /// The length `begin` assumes for the code section's header: its id, a
    /// four-byte size (from 2 to 256 MB) and the number of functions.
    fn code_header_len(&self, funcs: &[Function]) -> usize {
        1 + 4 + leb_len(self.helpers.len() + funcs.len())
    }

    /// Completes the module, whose code is that of `first`, from `begin`,
    /// followed by `rest`: together all of `funcs`, in order.
    pub fn finish(
        &self,
        funcs: &[Function],
        meta_json: &str,
        first: Part,
        rest: Vec<Part>,
    ) -> Vec<u8> {
        let Part {
            mut bytes,
            start,
            mut residue,
            mut traps,
        } = first;
        let more = |len: fn(&Part) -> usize| rest.iter().map(len).sum::<usize>();
        bytes.reserve_exact(more(|p| p.bytes.len()));
        traps.reserve_exact(more(|p| p.traps.len()));
        for part in rest {
            shift_traps(&mut traps, part.traps, bytes.len() - start);
            bytes.extend_from_slice(&part.bytes[part.start..]);
            residue.extend(part.residue);
        }
        assert_eq!(residue.len(), funcs.len(), "every function has its code");

        // The code section's header, right before the code: another length
        // than expected moves the code.
        let count = self.helpers.len() + funcs.len();
        let size = leb_len(count) + bytes.len() - start;
        let prefix = start - self.code_header_len(funcs);
        let mut header = vec![SectionId::Code as u8];
        size.encode(&mut header);
        count.encode(&mut header);
        let entries = prefix + header.len();
        let end = bytes.len();
        if entries > start {
            bytes.resize(end + entries - start, 0);
        }
        bytes.copy_within(start..end, entries);
        bytes.truncate(end - start + entries);
        bytes[prefix..entries].copy_from_slice(&header);

        // Names, for profilers and debuggers: `symbol@address` or
        // `x86_address`.
        let mut fnames = NameMap::new();
        for (i, h) in self.helpers.iter().enumerate() {
            fnames.append(self.num_func_imports() + i as u32, &format!("helper_{h:?}"));
        }
        for (i, f) in funcs.iter().enumerate() {
            let name = match self.names.and_then(|names| names.get(&f.entry)) {
                Some(n) => format!("{n}@{:x}", f.entry),
                None => format!("x86_{:x}", f.entry),
            };
            fnames.append(self.translated_func_index(i as u32), &name);
        }
        let mut names = NameSection::new();
        names.functions(&fnames);
        names.append_to(&mut bytes);

        // Function address map and metadata.
        let mut map = Vec::with_capacity(4 + funcs.len() * 8);
        map.extend_from_slice(&(funcs.len() as u32).to_le_bytes());
        for f in funcs {
            if self.code64 {
                map.extend_from_slice(&f.entry.to_le_bytes());
            } else {
                map.extend_from_slice(&(f.entry as u32).to_le_bytes());
            }
        }
        let name = if self.code64 {
            abi::FUNCS64_SECTION
        } else {
            abi::FUNCS_SECTION
        };
        custom_section(&mut bytes, name, &map);
        custom_section(&mut bytes, abi::META_SECTION, meta_json.as_bytes());
        if !self.smc_ranges.is_empty() {
            let mut data = Vec::with_capacity(self.smc_ranges.len() * 8);
            for (start, end) in &self.smc_ranges {
                data.extend_from_slice(&start.to_le_bytes());
                data.extend_from_slice(&end.to_le_bytes());
            }
            custom_section(&mut bytes, "wwt.smc_ranges", &data);
        }
        // Per function, in table order (see `Residue`).
        let residue = serde_json::to_vec(&residue).unwrap();
        custom_section(&mut bytes, abi::RESIDUE_SECTION, &residue);
        if !traps.is_empty() {
            custom_section_header(&mut bytes, abi::TRAPS_SECTION, 4 + traps.len());
            bytes.extend_from_slice(&((traps.len() / TRAP_ROW) as u32).to_le_bytes());
            shift_traps(&mut bytes, traps, entries);
        }
        bytes
    }

    /// Generates the code of `f`, the function after those already in
    /// `part`. Threads can share `self`, each with a `scratch` and a `part`
    /// of its own: the parts, joined in order, are the module's code.
    pub fn generate(&self, f: &Function, scratch: &mut Scratch, part: &mut Part) {
        let Scratch {
            cfg,
            next_cfg,
            copy,
            tables,
        } = scratch;
        cfg.compute(f);
        // Where the optimizer kept the state a preemption check writes back.
        let lifted = Lifted {
            blocks: f.blocks.len(),
            preempt: cfg.preempt_points(),
            irreducible: !cfg.reducible,
        };
        let mut copied = false;
        if lifted.irreducible {
            let c = copy.fill(f);
            reducible::merge_switches(c);
            reducible::make_reducible(c);
            cfg.compute(c);
            copied = true;
        }
        let mut analysis = None;
        let mut reentry = None;
        // Never trade structured code for re-entry.
        if self.cfg.osr && cfg.reducible {
            let (headers, a) = osr::headers(if copied { &copy.func } else { f }, cfg);
            if headers.is_empty() {
                analysis = a;
            } else {
                if !copied {
                    copy.fill(f);
                    copied = true;
                }
                reentry = Some(osr::add_reentry(&mut copy.func, cfg, &headers));
                next_cfg.compute(&copy.func);
                std::mem::swap(cfg, next_cfg);
                debug_assert!(cfg.reducible);
            }
        }
        let f = if copied { &copy.func } else { f };
        let a = analysis.unwrap_or_else(|| opt::analyze(f));
        let mut g = FnGen::new(self, f, &a, cfg, tables, lifted, reentry);
        g.run();
        g.finish(part);
    }
}

fn custom_section(out: &mut Vec<u8>, name: &str, data: &[u8]) {
    custom_section_header(out, name, data.len());
    out.extend_from_slice(data);
}

/// Everything before the data of a custom section, with room for `len`
/// bytes of that.
fn custom_section_header(out: &mut Vec<u8>, name: &str, len: usize) {
    let size = leb_len(name.len()) + name.len() + len;
    out.reserve_exact(1 + leb_len(size) + size);
    out.push(SectionId::Custom as u8);
    size.encode(out);
    name.encode(out);
}

/// A function's size in IR instructions and terminators.
fn size(f: &Function) -> usize {
    f.blocks.iter().map(|b| b.insts.len() + 1).sum()
}

/// Code of consecutive functions, with what the module says about it.
#[derive(Default)]
pub struct Part {
    /// The functions' entries in the code section, from `start` on.
    bytes: Vec<u8>,
    start: usize,
    residue: Vec<Residue>,
    /// Rows of `wwt.traps`, their code offsets counted from `start`.
    traps: Vec<u8>,
}

/// Length of a row in `wwt.traps`.
const TRAP_ROW: usize = 16;

/// Appends trap rows for code that starts `by` bytes further on.
fn shift_traps(out: &mut Vec<u8>, rows: Vec<u8>, by: usize) {
    for row in rows.as_chunks::<TRAP_ROW>().0 {
        let at = u32::from_le_bytes([row[0], row[1], row[2], row[3]]);
        out.extend_from_slice(&(at + by as u32).to_le_bytes());
        out.extend_from_slice(&row[4..]);
    }
}

impl Part {
    /// Makes room for the next function when it may be missing. `done`,
    /// `next` and `left` are sizes in IR instructions: of the functions
    /// generated, of the next one, and of all to come. The room is for all
    /// of those, at the rate so far: growing by doubling would copy a large
    /// module several times and leave up to half of its memory unused.
    fn make_room(&mut self, done: usize, next: usize, left: usize) {
        const TYPICAL: u64 = 12;
        let used = (self.bytes.len() - self.start + self.traps.len()) as u64;
        let room = |insts: usize| {
            let insts = insts as u64;
            (used * insts)
                .checked_div(done as u64)
                .unwrap_or(TYPICAL * insts) as usize
        };
        if self.bytes.capacity() - self.bytes.len() < 2 * room(next) {
            // The first functions tell the rate for the others.
            let ahead = room(left.min(next + 16 * done.max(1 << 16)));
            self.bytes.reserve_exact(ahead + ahead / 16 + room(next));
        }
    }
}

/// Working memory of [`ModuleGen::generate`], reused from one function to
/// the next.
#[derive(Default)]
pub struct Scratch {
    cfg: Cfg,
    next_cfg: Cfg,
    copy: FunctionCopy,
    tables: Tables,
}

/// A copy of a function, for the passes that rewrite its control flow.
struct FunctionCopy {
    func: Function,
    /// Buffers for further blocks.
    spare: Vec<Vec<Inst>>,
}

impl Default for FunctionCopy {
    fn default() -> Self {
        FunctionCopy {
            func: Function::new(0),
            spare: vec![],
        }
    }
}

impl FunctionCopy {
    fn fill(&mut self, from: &Function) -> &mut Function {
        let Function {
            entry,
            mode,
            mem64,
            blocks,
            vtypes,
            abi,
            trapping_mem,
        } = from;
        let to = &mut self.func;
        to.entry = *entry;
        to.mode = *mode;
        to.mem64 = *mem64;
        to.vtypes.clone_from(vtypes);
        to.abi.clone_from(abi);
        to.trapping_mem = *trapping_mem;
        while to.blocks.len() > blocks.len() {
            self.spare.extend(to.blocks.pop().map(|b| b.insts));
        }
        for (i, b) in blocks.iter().enumerate() {
            if i == to.blocks.len() {
                to.blocks.push(Block {
                    addr: 0,
                    insts: self.spare.pop().unwrap_or_default(),
                    term: Term::None,
                });
            }
            let block = &mut to.blocks[i];
            block.addr = b.addr;
            block.insts.clone_from(&b.insts);
            block.term.clone_from(&b.term);
        }
        to
    }
}

/// What code generation needs to know of the function as it was before its
/// own passes (`reducible`, `osr`).
struct Lifted {
    /// The number of blocks: those numbered from here on were added.
    blocks: usize,
    /// `opt::preempt_points`, and whether it was irreducible: where its back
    /// edges' state survived the optimizer.
    preempt: Vec<bool>,
    irreducible: bool,
}

/// A guest access that relies on the engine's bounds trap (fast mode).
struct TrapSite {
    /// Where its load or store instruction starts in the function's body.
    at: usize,
    /// The x86 instruction it belongs to.
    eip: u64,
    write: bool,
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

/// Kinds of instructions in a function.
#[derive(Default)]
struct Occurs {
    calls: bool,
    /// Stores of one value, and of a range.
    stores: bool,
    range_stores: bool,
    /// `Op::RoundPc`.
    rounds: bool,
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

const UNASSIGNED: u32 = u32::MAX;
const NO_BLOCK: BlockId = BlockId::MAX;
/// In `Span::block` and, while counting, `Vreg::def_block`.
const SEVERAL: BlockId = BlockId::MAX - 1;

/// What code generation knows about a vreg.
#[derive(Clone, Copy)]
struct Vreg {
    local: u32,
    /// The block of a temporary with one definition, which dominates its
    /// uses; `NO_BLOCK` for the other vregs.
    def_block: BlockId,
    /// The value, for those defined by an i32 constant.
    value: Option<u32>,
    /// Upper bound of those values that have one (masks, shifts,
    /// zero-extending loads), else u32::MAX.
    max: u32,
    /// Its entry in `Tables::alias_tree` and the last of its facts in
    /// `Tables::facts_tree`, as index + 1.
    alias: u32,
    fact: u32,
    /// Uses in the function: one, or more (for stackifying).
    uses: u8,
    /// Live across a block boundary.
    global: bool,
}

const UNSEEN: Vreg = Vreg {
    local: UNASSIGNED,
    def_block: NO_BLOCK,
    value: None,
    max: u32::MAX,
    alias: 0,
    fact: 0,
    uses: 0,
    global: false,
};

impl Vreg {
    fn used(&mut self) {
        self.uses = self.uses.saturating_add(1);
    }
}

/// Where a vreg occurs, for sharing locals. Places number the function's
/// instructions and terminators from 1.
#[derive(Clone, Copy)]
struct Span {
    /// The only block it occurs in, or `SEVERAL`.
    block: BlockId,
    last_use: u32,
    /// Where a temporary gets a shared local, until that is released.
    first_def: u32,
}

impl Span {
    fn occurs_in(&mut self, b: BlockId) {
        if self.block == NO_BLOCK {
            self.block = b;
        } else if self.block != b {
            self.block = SEVERAL;
        }
    }

    fn used(&mut self, b: BlockId, place: u32) {
        self.occurs_in(b);
        self.last_use = place;
    }
}

#[derive(Clone, Copy)]
struct BlockState {
    loop_header: bool,
    /// Reached by several forward edges or from a jump table: gets a label
    /// around the code before it.
    merge: bool,
    emitted: bool,
    /// The number of open labels right inside the block's loop and inside
    /// the label that ends where it starts.
    loop_label: u32,
    merge_label: u32,
    /// The last of the merge blocks it dominates immediately, in reverse
    /// postorder, and the one before this block in such a list.
    last_merge: BlockId,
    previous_merge: BlockId,
}

/// A guest-limit check that passed: some address in `root + [lo, hi]`
/// (lo = hi: that one).
#[derive(Clone, Copy)]
struct Fact {
    root: V,
    lo: u32,
    hi: u32,
    /// The root's fact before this one in `facts_tree`, as index + 1.
    previous: u32,
}

/// A temporary that equals `root + off + x` for some x in [0, range]
/// (range = 0: exactly `root + off`).
#[derive(Clone, Copy)]
struct Alias {
    v: V,
    root: V,
    off: u32,
    range: u32,
}

/// [`FnGen`]'s tables.
#[derive(Default)]
struct Tables {
    /// The function's body so far.
    out: Vec<u8>,
    vregs: Vec<Vreg>,
    spans: Vec<Span>,
    blocks: Vec<BlockState>,
    /// The function's locals, as runs of one type.
    locals: Vec<(u32, ValType)>,
    /// Free locals of each `Ty`.
    pools: [Vec<u32>; 5],
    steps: Vec<BodyStep>,
    trap_sites: Vec<TrapSite>,
    /// Shared fault blocks: (state mask, fault code), in creation order.
    fault_blocks: Vec<(StateMask, u32)>,
    /// The current block's instructions that are emitted at their use, and
    /// those not emitted yet: (vreg, instruction, dirty mask).
    deferred: Vec<bool>,
    pending: Vec<(V, u32, StateMask)>,
    /// Addresses that passed a check. Loads near them skip theirs (see
    /// `check_covered`). `facts_local` holds any vreg and lasts until the
    /// end of the block or the vreg's next definition; `facts_tree` holds
    /// single-definition temporaries and is scoped to the dominator subtree
    /// being emitted.
    facts_local: Vec<Fact>,
    facts_tree: Vec<Fact>,
    /// Known sums, in the same two scopes: within the current block, and
    /// between single-definition temporaries.
    alias: Vec<Alias>,
    alias_tree: Vec<Alias>,
}

/// Up to three vregs, and how many.
type Operands = ([V; 3], usize);

struct FnGen<'g, 'a> {
    m: &'g ModuleGen<'a>,
    f: &'g Function,
    a: &'g Analysis,
    cfg: &'g Cfg,
    t: &'g mut Tables,
    residue: Residue,
    /// Emitting a fault block: not counted in `residue`.
    in_fault: bool,
    /// Number of locals, without the parameter.
    num_locals: u32,
    /// Scratch locals.
    tmp_i32: u32,
    /// The thread's call depth before a call (see `call_depth_enter`).
    depth_local: u32,
    /// Labels open at the current point of the body (blocks, loops, ifs).
    open_labels: u32,
    /// The faulting instruction's address, for the shared fault blocks.
    fault_eip: u32,
    /// Scratch for the store-map byte in code-write checks.
    tmp_map: u32,
    smc_pending: u32,
    /// `CodegenConfig::smc_record`, in a function it applies to.
    smc_record: bool,
    /// The current block's `record_spans`, and that of the current store.
    record_spans: Vec<Option<(i32, i32)>>,
    record_span: Option<(i32, i32)>,
    /// `cpu.CODE_WRITABLE` as of the last time host code may have run, for
    /// functions with guest stores (see `refresh_code_writable`).
    code_writable_local: u32,
    tmp_i32b: u32,
    tmp_i64: u32,
    tmp_i64b: u32,
    /// Scratch address in the memory's address type.
    tmp_ma: u32,
    label_local: u32,
    lifted: Lifted,
    osr_reentry: Option<osr::Reentry>,
    /// Whether blocks nest as in the dominator tree, instead of inside the
    /// dispatch loop of the irreducible fallback, whose label this is.
    structured: bool,
    dispatch_label: u32,
    cur_block: BlockId,
    /// Inside a run emitted by `pc_region`: whether this copy rounds x87 results
    /// to 24 bits.
    pc_mode: Option<bool>,
    /// The function has x87 results to round, so may have such runs.
    rounds: bool,
}

impl<'g, 'a> FnGen<'g, 'a> {
    fn new(
        m: &'g ModuleGen<'a>,
        f: &'g Function,
        a: &'g Analysis,
        cfg: &'g Cfg,
        t: &'g mut Tables,
        lifted: Lifted,
        osr_reentry: Option<osr::Reentry>,
    ) -> Self {
        t.out.clear();
        t.locals.clear();
        t.pools.iter_mut().for_each(Vec::clear);
        t.trap_sites.clear();
        t.fault_blocks.clear();
        t.facts_tree.clear();
        t.alias_tree.clear();
        debug_assert!(t.pending.is_empty() && t.steps.is_empty());
        let mut g = FnGen {
            m,
            f,
            a,
            cfg,
            t,
            residue: Residue::default(),
            in_fault: false,
            num_locals: 0,
            tmp_i32: 0,
            depth_local: 0,
            open_labels: 0,
            fault_eip: 0,
            tmp_map: 0,
            smc_pending: UNASSIGNED,
            smc_record: m.cfg.smc_checks && m.cfg.smc_record && f.mode == Mode::X86 && !m.cfg.mem64,
            record_spans: vec![],
            record_span: None,
            code_writable_local: UNASSIGNED,
            tmp_i32b: 0,
            tmp_i64: 0,
            tmp_i64b: UNASSIGNED,
            tmp_ma: UNASSIGNED,
            label_local: 0,
            lifted,
            osr_reentry,
            structured: true,
            dispatch_label: 0,
            cur_block: 0,
            pc_mode: None,
            rounds: false,
        };
        let occurs = g.survey();
        g.rounds = occurs.rounds;
        g.assign_locals();
        g.bound_values();
        g.tmp_i32 = g.new_local(ValType::I32);
        if occurs.calls {
            g.depth_local = g.new_local(ValType::I32);
        }
        g.fault_eip = g.new_local(m.code_type());
        g.tmp_map = g.new_local(ValType::I32);
        if m.cfg.smc_deopt && f.mode == Mode::X86 && !m.cfg.mem64 {
            g.smc_pending = g.new_local(ValType::I32);
        }
        if m.cfg.smc_checks && (occurs.range_stores || occurs.stores && !g.smc_record) {
            g.code_writable_local = g.new_local(ValType::I32);
        }
        g.tmp_i32b = g.new_local(ValType::I32);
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
        match self.t.locals.last_mut() {
            Some((n, last)) if *last == t => *n += 1,
            _ => self.t.locals.push((1, t)),
        }
        self.num_locals += 1;
        self.num_locals // param 0 is cpu
    }

    /// Fills `vregs` and `spans` from the code, but for the locals and the
    /// bounds, and says what kinds of instructions occur.
    fn survey(&mut self) -> Occurs {
        let f = self.f;
        let Tables { vregs, spans, .. } = &mut *self.t;
        vregs.clear();
        vregs.resize(f.vtypes.len(), UNSEEN);
        spans.clear();
        spans.resize(
            f.vtypes.len(),
            Span {
                block: NO_BLOCK,
                last_use: 0,
                first_def: 0,
            },
        );
        let mut occurs = Occurs::default();
        let mut place = 0;
        for (b, block) in f.blocks.iter().enumerate() {
            let b = b as BlockId;
            for inst in &block.insts {
                place += 1;
                for v in inst.op.uses() {
                    spans[v as usize].used(b, place);
                    vregs[v as usize].used();
                }
                match inst.op {
                    Op::MemCopy { .. } | Op::MemFill { .. } => occurs.range_stores = true,
                    Op::Store { .. }
                    | Op::StoreIf { .. }
                    | Op::AtomicRmw { .. }
                    | Op::AtomicCmpxchg { .. } => occurs.stores = true,
                    Op::RoundPc { .. } => occurs.rounds = true,
                    _ => {}
                }
                let Some(d) = inst.dst else { continue };
                spans[d as usize].occurs_in(b);
                let vreg = &mut vregs[d as usize];
                vreg.def_block = if vreg.def_block == NO_BLOCK {
                    b
                } else {
                    SEVERAL
                };
                if let Op::Const(c) = inst.op {
                    vreg.value = Some(c as u32);
                }
            }
            place += 1;
            for v in block.term.uses() {
                spans[v as usize].used(b, place);
                vregs[v as usize].used();
            }
            occurs.calls |= block.term.clobbers_state();
        }
        for (v, vreg) in vregs.iter_mut().enumerate() {
            vreg.global = self.a.dense[v] != u32::MAX;
            if v < NUM_STATE as usize || vreg.def_block == SEVERAL {
                vreg.def_block = NO_BLOCK;
            }
            if vreg.def_block == NO_BLOCK || f.vtypes[v] != Ty::I32 {
                vreg.value = None;
            }
        }
        occurs
    }

    /// Gives every vreg a local. Temporaries that live within one block share
    /// locals (per type) once their last use has passed.
    fn assign_locals(&mut self) {
        let f = self.f;
        self.t.vregs[CPU as usize].local = 0;
        // State and temporaries of several blocks get dedicated locals.
        for v in 0..f.vtypes.len() {
            let block = self.t.spans[v].block;
            if v as V == CPU || block == NO_BLOCK {
                continue;
            }
            if (v as V) < NUM_STATE || block == SEVERAL || self.t.vregs[v].global {
                self.t.vregs[v].local = self.new_local(val_type(f.vtypes[v]));
            }
        }
        // The other temporaries.
        let mut place = 0;
        for block in &f.blocks {
            for inst in &block.insts {
                place += 1;
                // Release locals whose last use was this instruction before
                // assigning its destination (operands are read first).
                self.release_locals(inst.op.uses(), place);
                let Some(d) = inst.dst else { continue };
                if self.t.vregs[d as usize].local != UNASSIGNED {
                    continue;
                }
                let ty = f.vtypes[d as usize];
                let local = match self.t.pools[ty as usize].pop() {
                    Some(l) => l,
                    None => self.new_local(val_type(ty)),
                };
                self.t.vregs[d as usize].local = local;
                let span = &mut self.t.spans[d as usize];
                if span.last_use > place {
                    span.first_def = place;
                } else {
                    self.t.pools[ty as usize].push(local);
                }
            }
            place += 1;
            self.release_locals(block.term.uses(), place);
        }
    }

    /// Makes the locals of temporaries last used at `place` free again, in
    /// the order the temporaries were defined.
    fn release_locals(&mut self, uses: Uses, place: u32) {
        let mut done: [(u32, V); 4] = [(0, 0); 4];
        let mut n = 0;
        let mut more = vec![];
        for v in uses {
            let span = &mut self.t.spans[v as usize];
            if span.last_use == place && span.first_def != 0 {
                let entry = (std::mem::take(&mut span.first_def), v);
                if n < done.len() {
                    done[n] = entry;
                    n += 1;
                } else {
                    more.push(entry);
                }
            }
        }
        let mut free = |list: &mut [(u32, V)]| {
            list.sort_unstable();
            for &(_, v) in list.iter() {
                let local = self.t.vregs[v as usize].local;
                self.t.pools[self.f.vtypes[v as usize] as usize].push(local);
            }
        };
        if more.is_empty() {
            if n > 0 {
                free(&mut done[..n]);
            }
        } else {
            more.extend_from_slice(&done);
            free(&mut more);
        }
    }

    /// Appends the function to `part`: its body wrapped in one block per
    /// fault block, innermost first, with each fault block's code after its
    /// block's end.
    fn finish(mut self, part: &mut Part) {
        let len = self.t.out.len();
        for k in 0..self.t.fault_blocks.len() {
            let (mask, code) = self.t.fault_blocks[k];
            encode::put(&mut self.t.out, &W::End);
            self.fault_block(mask, code);
        }
        encode::put(&mut self.t.out, &W::End);
        let Tables {
            out,
            locals,
            fault_blocks,
            trap_sites,
            ..
        } = self.t;
        debug_assert!(trap_sites.last().is_none_or(|s| s.at < len));
        let mut head = Vec::with_capacity(8 + 6 * locals.len() + 2 * fault_blocks.len());
        locals.len().encode(&mut head);
        for (n, ty) in locals {
            n.encode(&mut head);
            ty.encode(&mut head);
        }
        for _ in &*fault_blocks {
            encode::put(&mut head, &W::Block(BlockType::Empty));
        }
        encode::index(&mut part.bytes, (head.len() + out.len()) as u32);
        part.bytes.extend_from_slice(&head);
        let body = part.bytes.len() - part.start;
        part.bytes.extend_from_slice(out);
        part.residue.push(self.residue);
        for s in &*trap_sites {
            let (operand, disp) = match self.m.code.and_then(|c| mem_operand(c, s.eip)) {
                Some((o, d)) => (abi::trap::OPERAND | o, d),
                None => (0, 0),
            };
            let flags = operand | if s.write { abi::trap::WRITE } else { 0 };
            for field in [(body + s.at) as u32, s.eip as u32, flags, disp] {
                part.traps.extend_from_slice(&field.to_le_bytes());
            }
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
        self.emit(W::LocalGet(scratch));
        self.emit(W::I32Const(period.trailing_zeros() as i32 - 4));
        self.emit(W::I32ShrU);
        self.emit(W::I32Const(((cpu::CALL_SAMPLE_CAPACITY - 1) * 16) as i32));
        self.emit(W::I32And);
        self.emit(W::I32Add);
        self.emit(W::LocalSet(scratch));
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
            self.emit(W::LocalGet(scratch));
            self.emit(value);
            self.emit(W::I32Store(memarg(cpu::CALL_SAMPLES + i as u32 * 4, 2)));
        }
        self.emit(W::End);
    }

    #[inline(always)]
    fn emit(&mut self, i: W<'static>) {
        match i {
            W::Block(_) | W::Loop(_) | W::If(_) => self.open_labels += 1,
            W::End => self.open_labels -= 1,
            _ => {}
        }
        encode::put(&mut self.t.out, &i);
    }

    fn local_of(&self, v: V) -> u32 {
        self.t.vregs[v as usize].local
    }

    fn get(&mut self, v: V) {
        if !self.t.pending.is_empty() {
            if let Some((k, dirty)) = self.take_pending(v) {
                let block = &self.f.blocks[self.cur_block as usize];
                self.inst_value(&block.insts[k], dirty, true);
                return;
            }
        }
        let l = self.local_of(v);
        debug_assert!(l != UNASSIGNED, "vreg {v} has no local");
        self.emit(W::LocalGet(l));
    }

    /// Removes a stackified value: its instruction and dirty mask.
    fn take_pending(&mut self, v: V) -> Option<(usize, StateMask)> {
        let i = self.t.pending.iter().position(|p| p.0 == v)?;
        let (_, k, dirty) = self.t.pending.remove(i);
        Some((k as usize, dirty))
    }

    fn set(&mut self, v: V) {
        let l = self.local_of(v);
        self.emit(W::LocalSet(l));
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
                self.emit(W::LocalGet(self.tmp_i64));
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
        self.emit(W::LocalSet(self.fault_info()));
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
        self.emit(W::LocalSet(self.fault_eip));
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
        self.emit(W::LocalGet(self.fault_eip));
        self.store_eip();
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(code as i32));
        self.emit(W::LocalGet(self.fault_eip));
        self.emit(W::LocalGet(self.fault_info()));
        self.emit(W::Call(F_FAULT));
        self.emit(W::Return);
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
            self.emit(W::LocalGet(t));
            self.emit(W::I64Const(12));
            self.emit(W::I64ShrU);
            self.emit(W::LocalTee(self.tmp_i64b));
            self.emit(W::GlobalGet(G_CODE_PAGES));
            self.emit(W::LocalGet(self.tmp_i64b));
            self.emit(W::GlobalGet(G_CODE_PAGES));
            self.emit(W::I64LtU);
            self.emit(W::Select);
            self.emit(W::I64Const(3));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::I64Load(memarg(0, 3)));
            self.emit(W::LocalGet(t));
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
            self.emit(W::LocalGet(t));
            self.emit(W::I32Const(12));
            self.emit(W::I32ShrU);
            self.emit(W::I64ExtendI32U);
            self.emit(W::I64Const(3));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::I64Load(memarg(0, 3)));
            self.emit(W::LocalGet(t));
            self.emit(W::I32Const(0xfff));
            self.emit(W::I32And);
            self.emit(W::I32Const(2));
            self.emit(W::I32Shl);
            self.emit(W::I64ExtendI32U);
            self.emit(W::I64Add);
            self.emit(W::I32Load(memarg(0, 2)));
            return;
        }
        self.emit(W::LocalGet(t));
        self.emit(W::I32Const(12));
        self.emit(W::I32ShrU);
        self.emit(W::I32Const(2));
        self.emit(W::I32Shl);
        let o = self.native_table(G_LOOKUP_L1);
        self.emit(W::I32Load(memarg(o, 2)));
        self.emit(W::LocalGet(t));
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
        self.emit(W::If(BlockType::Empty));
        match target {
            CallTarget::Direct(addr) => self.code_const(*addr),
            CallTarget::Indirect(v) => self.get_code(*v),
        }
        self.emit(W::Return);
        self.emit(W::End);
        self.emit(W::LocalGet(0));
        self.emit(W::LocalGet(d));
        self.emit(W::I32Const(1));
        self.emit(W::I32Add);
        self.emit(W::I32Store(memarg(cpu::CALL_DEPTH, 2)));
    }

    /// After the call: the depth from before it (also right when frames
    /// below unwound without restoring theirs).
    fn call_depth_leave(&mut self) {
        self.emit(W::LocalGet(0));
        self.emit(W::LocalGet(self.depth_local));
        self.emit(W::I32Store(memarg(cpu::CALL_DEPTH, 2)));
    }

    fn call_lookup(&mut self, t: u32, tail: bool) {
        if tail {
            self.count(Event::TailLookup, 1);
        }
        self.residue.lookups += 1;
        self.emit(W::LocalGet(0));
        self.emit(W::LocalGet(t));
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
        self.smc_poll(f.entry);
        // Entry: load live state.
        let live = self.a.state_live_in(0) & ALL_STATE;
        self.reload(live);
        self.refresh_code_writable();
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
                merge: false,
                emitted: false,
                loop_label: 0,
                merge_label: 0,
                last_merge: NO_BLOCK,
                previous_merge: NO_BLOCK,
            },
        );
        for (i, &b) in cfg.order.iter().enumerate() {
            let mut forward = 0;
            for &p in cfg.predecessors(b) {
                match cfg.number(p) {
                    n if (n as usize) < i => forward += 1,
                    _ => blocks[b as usize].loop_header |= cfg.is_reachable(p),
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

    /// Forgets the facts and aliases of the tree scope after the first
    /// `facts` and `aliases`.
    fn restore_scope(&mut self, facts: usize, aliases: usize) {
        for fact in self.t.facts_tree.drain(facts..).rev() {
            self.t.vregs[fact.root as usize].fact = fact.previous;
        }
        for alias in self.t.alias_tree.drain(aliases..) {
            self.t.vregs[alias.v as usize].alias = 0;
        }
    }

    fn enter_block(&mut self, x: BlockId) {
        let state = &mut self.t.blocks[x as usize];
        assert!(!state.emitted, "block emitted twice");
        state.emitted = true;
        let (loop_header, mut merge) = (state.loop_header, state.last_merge);
        // Facts established in x hold through its dominated descendants.
        self.t.steps.push(BodyStep::RestoreScope {
            facts: self.t.facts_tree.len(),
            aliases: self.t.alias_tree.len(),
        });
        if loop_header {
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
        self.cfg.number(tgt) <= self.cfg.number(src)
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
        let Some(resume) = self.resume_addr(src, tgt) else {
            return;
        };
        self.preempt_at(resume, self.a.dirty_end[src as usize]);
    }

    fn preempt_at(&mut self, resume: u64, dirty: StateMask) {
        self.count(Event::PreemptPoll, 1);
        self.emit(W::GlobalGet(G_TICK));
        self.emit(W::I32Load(memarg(0, 2)));
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::PREEMPT_AT, 2)));
        self.emit(W::I32GeU);
        self.emit(W::If(BlockType::Empty));
        self.sync(dirty);
        self.emit(W::LocalGet(0));
        self.code_const(resume);
        self.emit(W::Call(F_PREEMPT));
        self.emit(W::If(BlockType::Empty));
        self.code_const(if self.code64() {
            abi::addr::YIELD64
        } else {
            abi::addr::YIELD as u64
        });
        self.emit(W::Return);
        self.emit(W::End);
        self.refresh_code_writable();
        self.emit(W::End);
    }

    /// The x86 address a back edge continues at, where a preempted thread
    /// resumes. A block made by restructuring has none of its own: a
    /// multi-entry loop's dispatch header carries its first entry's address
    /// whichever entry the label selects, and a merged jump table's block
    /// that of one of the table jumps. An edge into one resumes at the entry
    /// it was meant for when that is known (the label setter in front of a
    /// dispatch header carries its entry's address); otherwise it gets no
    /// check.
    ///
    /// The edge must also leave a block whose dirty state the optimizer kept
    /// for it (`opt::preempt_points`): a lifted block it marked, or a label
    /// setter, whose predecessors' edges into the loop entry it marked.
    fn resume_addr(&self, src: BlockId, tgt: BlockId) -> Option<u64> {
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
            if !self.lifted.preempt[lifted_src]
                || (tgt as usize >= self.lifted.blocks && Some(tgt) != moved_entry)
            {
                return None;
            }
            return Some(self.f.blocks[tgt as usize].addr);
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
        setter.then_some(s.addr)
    }

    fn dispatch_branch(&mut self, src: BlockId, tgt: BlockId) {
        if self.retreats(src, tgt) {
            self.preempt_check(src, tgt);
        }
        self.emit(W::I32Const(tgt as i32));
        self.emit(W::LocalSet(self.label_local));
        self.emit(W::Br(self.open_labels - self.dispatch_label));
    }

    fn do_branch(&mut self, src: BlockId, tgt: BlockId) {
        if !self.structured {
            self.dispatch_branch(src, tgt);
        } else if self.retreats(src, tgt) {
            self.preempt_check(src, tgt);
            self.emit(W::Br(self.label(src, tgt)));
        } else if self.t.blocks[tgt as usize].merge {
            self.emit(W::Br(self.label(src, tgt)));
        } else {
            self.t.steps.push(BodyStep::Block(tgt));
        }
    }

    /// A non-merge successor whose code always leaves the function.
    fn is_dead_end(&self, src: BlockId, b: BlockId) -> bool {
        let state = &self.t.blocks[b as usize];
        self.structured
            && !state.merge
            && !state.loop_header
            && !self.retreats(src, b)
            && self.cfg.successors(b).is_empty()
    }

    fn terminator(&mut self, x: BlockId) {
        let f = self.f;
        let blk = &f.blocks[x as usize];
        let dirty = self.a.dirty_end[x as usize] & opt::term_sync(self.f, x);
        if self
            .osr_reentry
            .as_ref()
            .is_some_and(|reentry| reentry.latches.contains(&x))
        {
            // The synthetic latch replaced a checked x86 back edge. At this
            // point RESUME is still clear and blk.addr is the x86 loop header.
            self.preempt_at(blk.addr, self.a.dirty_end[x as usize]);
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
                    self.emit(W::BrTable(Cow::Owned(labels), default));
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
                self.emit(W::LocalSet(t));
                self.call_lookup(t, true);
            }
            Term::Call { target, ret, cont } => {
                let (ret, cont) = (*ret, *cont);
                self.sync(dirty);
                self.call_depth_enter(target);
                match target {
                    CallTarget::Direct(addr) => match self.m.direct_target(*addr) {
                        Some(fi) => {
                            self.count(Event::DirectCall, 1);
                            self.residue.calls += 1;
                            self.emit(W::LocalGet(0));
                            self.emit(W::Call(fi));
                        }
                        None => {
                            self.code_const(*addr);
                            let t = self.tmp_code();
                            self.emit(W::LocalSet(t));
                            self.count(Event::ExternalCall, 1);
                            self.call_lookup(t, false);
                        }
                    },
                    CallTarget::Indirect(v) => {
                        self.get_code(*v);
                        let t = self.tmp_code();
                        self.emit(W::LocalSet(t));
                        self.count(Event::IndirectCall, 1);
                        #[cfg(feature = "call-samples")]
                        self.sample_call(t, ret, dirty, cont);
                        self.call_lookup(t, false);
                    }
                }
                // Continue inline only if the callee returned to us.
                let t = self.tmp_code();
                self.emit(W::LocalSet(t));
                self.call_depth_leave();
                self.emit(W::LocalGet(t));
                self.code_const(ret);
                self.emit(if self.code64() { W::I64Ne } else { W::I32Ne });
                self.emit(W::If(BlockType::Empty));
                self.emit(W::LocalGet(t));
                self.emit(W::Return);
                self.emit(W::End);
                self.smc_poll(ret);
                let live = self.a.state_live_in(cont) & ALL_STATE & !opt::call_preserved(self.f);
                self.reload(live);
                self.refresh_code_writable();
                self.do_branch(x, cont);
            }
            Term::Exit(addr) => {
                let addr = *addr;
                // Demand translation can split a loop across modules at a
                // known code entry. Its backward exit is still a back edge.
                if addr <= blk.addr {
                    self.preempt_at(addr, dirty);
                }
                self.sync(dirty);
                match self.m.direct_target(addr) {
                    Some(fi) => {
                        self.count(Event::DirectExit, 1);
                        self.emit(W::LocalGet(0));
                        self.emit(W::ReturnCall(fi));
                    }
                    None => {
                        self.count(Event::ExternalExit, 1);
                        self.code_const(addr);
                        self.emit(W::Return);
                    }
                }
            }
            Term::Ret(v) => {
                self.count(Event::Return, 1);
                self.sync(dirty);
                self.get_code(*v);
                self.emit(W::Return);
            }
            Term::JmpInd(v) => {
                self.sync(dirty);
                self.get_code(*v);
                let t = self.tmp_code();
                self.emit(W::LocalSet(t));
                self.call_lookup(t, true);
            }
            Term::Fault { code, eip } => {
                self.emit(W::I32Const(0));
                self.set_fault_info(Ty::I32);
                self.raise(dirty, *code, *eip);
            }
            Term::Native(n) => {
                self.sync(dirty);
                self.emit(W::LocalGet(0));
                self.emit(W::ReturnCall(self.m.native_func_index(n)));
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
                self.emit(W::Call(self.m.native_func_index(name)));
                self.emit(W::LocalTee(self.tmp_i32));
                self.emit(W::If(BlockType::Empty));
                self.emit(W::LocalGet(self.tmp_i32));
                self.emit(W::Return);
                self.emit(W::End);
                self.refresh_code_writable();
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
        self.emit(W::LocalSet(self.label_local));
        self.emit(W::Loop(BlockType::Empty));
        self.dispatch_label = self.open_labels;
        for _ in order {
            self.emit(W::Block(BlockType::Empty));
        }
        // label -> case: br_table indexes by block id, the cases are in
        // reverse postorder.
        let table: Vec<u32> = (0..self.f.blocks.len() as BlockId)
            .map(|b| match self.cfg.number(b) {
                u32::MAX => 0,
                case => case,
            })
            .collect();
        self.emit(W::LocalGet(self.label_local));
        self.emit(W::BrTable(Cow::Owned(table), 0));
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
        // Dirty state before the current instruction, as in
        // `opt::dirty_trace`.
        let mut dirty = self.a.dirty_in[b as usize];
        self.t.facts_local.clear();
        self.t.alias.clear();
        self.cur_block = b;
        self.stackify(blk);
        if self.smc_record {
            self.record_spans = self.record_spans(blk);
        }
        let regions = if self.rounds {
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

    /// For a block that records its code writes: which bytes each store
    /// looks up in the store map, relative to its own address, if any. The
    /// first of the stores at constant distances from each other (a call's
    /// arguments, a structure's fields, a matrix) does it for all of them.
    /// The host, which takes the marks back when it looks at the pages, runs
    /// within a block only for a fault, and the block then does not go on.
    fn record_spans(&self, blk: &Block) -> Vec<Option<(i32, i32)>> {
        struct Group {
            root: V,
            first: usize,
            at: u32,
            lo: i32,
            hi: i32,
        }
        let mut spans = vec![None; blk.insts.len()];
        let mut groups: Vec<Group> = vec![];
        // Values known to be a root plus a constant.
        let mut alias: Vec<(V, V, u32)> = vec![];
        let resolve = |alias: &[(V, V, u32)], v: V| {
            let known = alias.iter().find(|&&(t, _, _)| t == v);
            known.map_or((v, 0), |&(_, root, off)| (root, off))
        };
        for (k, inst) in blk.insts.iter().enumerate() {
            match &inst.op {
                Op::Store { addr, mem, .. }
                | Op::AtomicRmw { addr, mem, .. }
                | Op::AtomicCmpxchg { addr, mem, .. }
                    if mem.space != Space::Native =>
                {
                    let (root, off) = resolve(&alias, *addr);
                    let at = off.wrapping_add(mem.offset);
                    let last = mem.size as i32 - 1;
                    let joined = groups.iter_mut().filter(|g| g.root == root).any(|g| {
                        let from = at.wrapping_sub(g.at) as i32;
                        if from.unsigned_abs() >= RECORD_SPAN as u32 {
                            return false;
                        }
                        let (lo, hi) = (g.lo.min(from), g.hi.max(from + last));
                        if hi - lo >= RECORD_SPAN {
                            return false;
                        }
                        (g.lo, g.hi) = (lo, hi);
                        spans[g.first] = Some((lo, hi));
                        true
                    });
                    if !joined {
                        spans[k] = Some((0, last));
                        groups.push(Group {
                            root,
                            first: k,
                            at,
                            lo: 0,
                            hi: last,
                        });
                    }
                }
                // It may not happen, so no other store can rely on it.
                Op::StoreIf { mem, .. } => spans[k] = Some((0, mem.size as i32 - 1)),
                _ => {}
            }
            let Some(d) = inst.dst else { continue };
            let sum = match inst.op {
                Op::Copy(x) => Some((x, 0)),
                Op::Bin(BinOp::I32Add, x, y) => match (self.const_of(x), self.const_of(y)) {
                    (_, Some(c)) => Some((x, c)),
                    (Some(c), _) => Some((y, c)),
                    _ => None,
                },
                Op::Bin(BinOp::I32Sub, x, y) => self.const_of(y).map(|c| (x, c.wrapping_neg())),
                _ => None,
            };
            let sum = sum.map(|(v, c)| {
                let (root, off) = resolve(&alias, v);
                (root, off.wrapping_add(c))
            });
            alias.retain(|&(t, _, _)| t != d);
            match sum {
                // The root moved (a push): so did all distances from it.
                Some((root, by)) if root == d => {
                    for a in alias.iter_mut().filter(|a| a.1 == d) {
                        a.2 = a.2.wrapping_sub(by);
                    }
                    for g in groups.iter_mut().filter(|g| g.root == d) {
                        g.at = g.at.wrapping_sub(by);
                    }
                }
                _ => {
                    alias.retain(|&(_, root, _)| root != d);
                    groups.retain(|g| g.root != d);
                    if let Some((root, off)) = sum {
                        alias.push((d, root, off));
                    }
                }
            }
        }
        spans
    }

    /// Emits instruction `k` of `blk` or leaves it to its use. Returns the
    /// dirty state after it.
    fn block_inst(&mut self, blk: &Block, k: usize, dirty: StateMask) -> StateMask {
        let inst = &blk.insts[k];
        self.record_span = self.record_spans.get(k).copied().flatten();
        if self.t.deferred[k] {
            self.t.pending.push((inst.dst.unwrap(), k as u32, dirty));
        } else {
            self.inst_value(inst, dirty, false);
        }
        let Some(d) = inst.dst else { return dirty };
        // Facts and aliases about the old value of `d` are void. A temporary
        // of this block with one definition had none.
        if self.t.vregs[d as usize].global || !self.has_one_def(d) {
            self.t.facts_local.retain(|f| f.root != d);
            self.t.alias.retain(|a| a.v != d && a.root != d);
        }
        if let Op::Bin(BinOp::I32Add, x, y) = inst.op {
            let bound = |v: V| self.t.vregs[v as usize].max;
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
                let alias = Alias {
                    v: d,
                    root,
                    off,
                    range,
                };
                if self.structured && self.has_one_def(d) && self.has_one_def(root) {
                    self.t.alias_tree.push(alias);
                    self.t.vregs[d as usize].alias = self.t.alias_tree.len() as u32;
                } else {
                    self.t.alias.push(alias);
                }
            }
        }
        dirty | opt::state_bit(d) & ALL_STATE
    }

    fn has_one_def(&self, v: V) -> bool {
        self.t.vregs[v as usize].def_block != NO_BLOCK
    }

    fn const_of(&self, v: V) -> Option<u32> {
        self.t.vregs[v as usize].value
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
        let (facts, aliases) = (self.t.facts_local.clone(), self.t.alias.clone());
        let tree = (self.t.facts_tree.len(), self.t.alias_tree.len());
        let pending = self.t.pending.clone();
        let residue = self.residue;
        self.pc_mode = Some(true);
        let run = first..=last;
        run.clone()
            .fold(dirty, |dirty, k| self.block_inst(blk, k, dirty));
        self.t.facts_local = facts;
        self.t.alias = aliases;
        self.restore_scope(tree.0, tree.1);
        self.t.pending = pending;
        self.residue = residue;
        self.emit(W::Else);
        self.pc_mode = Some(false);
        let after = run.fold(dirty, |dirty, k| self.block_inst(blk, k, dirty));
        self.emit(W::End);
        self.pc_mode = None;
        after
    }

    /// `value` with its significand rounded to 24 bits. Rounding through binary32 is
    /// exact when that result is a normal binary32 value or a signed zero; any other
    /// result takes the helper.
    fn round_significand24(&mut self, value: V) {
        self.get(value);
        self.emit(W::F32DemoteF64);
        self.emit(W::F64PromoteF32);
        self.emit(W::I64ReinterpretF64);
        self.emit(W::I64Const(32));
        self.emit(W::I64ShrU);
        self.emit(W::I32WrapI64);
        self.emit(W::I32Const(0x7fff_ffff));
        self.emit(W::I32And);
        self.emit(W::I32Const(0x3810_0000));
        self.emit(W::I32Sub);
        self.emit(W::I32Const(0x0fe0_0000));
        self.emit(W::I32GeU);
        self.get(value);
        self.emit(W::I64ReinterpretF64);
        self.emit(W::I64Const(1));
        self.emit(W::I64Shl);
        self.emit(W::I64Const(0));
        self.emit(W::I64Ne);
        self.emit(W::I32And);
        self.emit(W::If(BlockType::Result(ValType::F64)));
        self.get(value);
        let fi = self.m.helper_func_index(Helper::RoundSignificand24);
        self.emit(W::Call(fi));
        self.emit(W::Else);
        self.get(value);
        self.emit(W::F32DemoteF64);
        self.emit(W::F64PromoteF32);
        self.emit(W::End);
    }

    /// Drops a stackified value nothing will read, with the operands it claimed.
    fn discard_pending(&mut self, v: V) {
        if let Some((k, _)) = self.take_pending(v) {
            let block = &self.f.blocks[self.cur_block as usize];
            for u in block.insts[k].op.uses() {
                self.discard_pending(u);
            }
        }
    }

    /// Finds upper bounds of single-definition temporaries (`Vreg::max`), in
    /// one pass over the blocks in reverse postorder (definitions come
    /// before their uses).
    fn bound_values(&mut self) {
        let f = self.f;
        let vregs = &mut self.t.vregs;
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

    /// `v + off` as `root + off' + x` for some x in [0, r], following this
    /// block's aliases.
    fn resolve(&self, v: V, off: u32) -> (V, u32, u32) {
        let known = match self.t.alias.iter().find(|a| a.v == v) {
            None => match self.t.vregs[v as usize].alias {
                0 => None,
                at => Some(&self.t.alias_tree[at as usize - 1]),
            },
            local => local,
        };
        match known {
            Some(a) => (a.root, a.off.wrapping_add(off), a.range),
            None => (v, off, 0),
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
        let mut at = self.t.vregs[root as usize].fact;
        while at != 0 {
            let fact = &self.t.facts_tree[at as usize - 1];
            if covers(fact) {
                return true;
            }
            at = fact.previous;
        }
        let mut local = self.t.facts_local.iter();
        local.any(|f| f.root == root && covers(f))
    }

    /// Records that the address `v + off` passed a check.
    fn checked(&mut self, v: V, off: u32) {
        let (root, lo, range) = self.resolve(v, off);
        let vreg = &mut self.t.vregs[root as usize];
        let mut fact = Fact {
            root,
            lo,
            hi: lo.wrapping_add(range),
            previous: 0,
        };
        let d = vreg.def_block;
        if self.structured && d != NO_BLOCK && self.cfg.dominates(d, self.cur_block) {
            fact.previous = vreg.fact;
            self.t.facts_tree.push(fact);
            vreg.fact = self.t.facts_tree.len() as u32;
        } else {
            self.t.facts_local.push(fact);
        }
    }

    /// Pushes the largest valid `address - NULL_LIMIT` for an access of up
    /// to 16 bytes.
    fn guest_check_value(&mut self) {
        match self.m.cfg.guest_limit {
            Some(l) => self.emit(W::I32Const(l.wrapping_sub(NULL_LIMIT + 16) as i32)),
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
        self.emit(W::LocalGet(la));
        self.conv_ma(t);
        self.emit(W::LocalSet(self.tmp_ma));
        self.tmp_ma
    }

    /// Pushes the guest-check global as an i64.
    fn guest_check_i64(&mut self) {
        match self.m.cfg.guest_limit {
            Some(l) if !self.mem64() => {
                self.emit(W::I64Const(l.wrapping_sub(NULL_LIMIT + 16) as i64))
            }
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
        self.emit(W::LocalGet(ma));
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
            self.emit(W::LocalGet(addr));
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
            self.emit(W::If(BlockType::Empty));
            self.emit(W::LocalGet(self.tmp_i64b));
            self.emit(W::I32WrapI64);
            self.emit(W::LocalSet(self.tmp_i32b));
            self.raise(dirty & FAULT_SYNC, Self::av_code(write), eip);
            self.emit(W::End);
            return;
        }
        self.emit(W::LocalGet(addr));
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::LocalTee(self.tmp_i32b));
        self.emit(W::I32Const(NULL_LIMIT as i32));
        self.emit(W::I32Sub);
        self.guest_check_value();
        self.emit(W::I32GtU);
        self.emit(W::If(BlockType::Empty));
        self.raise(dirty & FAULT_SYNC, Self::av_code(write), eip);
        self.emit(W::End);
    }

    /// Pushes the store-map byte for local `a` (an i32 address).
    fn store_map_byte(&mut self, a: u32) {
        self.emit(W::LocalGet(a));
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
        self.emit(W::LocalSet(self.smc_pending));
        let end = self.tmp_map;
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::SMC_END_PAGE, 2)));
        self.emit(W::LocalTee(end));
        self.emit(W::I32Eqz);
        self.emit(W::LocalGet(page));
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::SMC_FIRST_PAGE, 2)));
        self.emit(W::I32LtU);
        self.emit(W::I32Or);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(0));
        self.emit(W::LocalGet(page));
        self.emit(W::I32Store(memarg(cpu::SMC_FIRST_PAGE, 2)));
        self.emit(W::End);
        self.emit(W::LocalGet(page));
        self.emit(W::LocalGet(end));
        self.emit(W::I32GeU);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(0));
        self.emit(W::LocalGet(page));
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
            self.emit(W::LocalGet(ma));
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
            self.emit(W::LocalGet(a));
            self.emit(W::I64Const(3));
            self.emit(W::I64Shl);
            self.emit(W::I64Add);
            self.emit(W::GlobalGet(G_ZERO_L2));
            self.emit(W::I64Store(memarg(0, 3)));
            // store_map[page] &= ~CODE
            self.emit(W::GlobalGet(G_STORE_MAP));
            self.emit(W::LocalGet(a));
            self.emit(W::I64Add);
            self.emit(W::LocalGet(self.tmp_map));
            self.emit(W::I32Const(!(store_map::CODE as i32)));
            self.emit(W::I32And);
            self.emit(W::I32Store8(memarg(0, 0)));
            self.emit(W::End);
            return;
        }
        let a = self.tmp_i32b;
        self.emit(W::LocalGet(ma));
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
        self.emit(W::If(BlockType::Empty));
        if self.smc_pending != UNASSIGNED {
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
        self.emit(W::LocalGet(a));
        self.emit(W::I32Const(2));
        self.emit(W::I32Shl);
        let o = self.native_table(G_LOOKUP_L1);
        match self.m.cfg.guest_limit {
            Some(l) => self.emit(W::I32Const((l + native_layout::ZERO_L2) as i32)),
            None => self.emit(W::GlobalGet(G_ZERO_L2)),
        }
        self.emit(W::I32Store(memarg(o, 2)));
        // store_map[page] &= ~CODE
        self.emit(W::LocalGet(a));
        let o = self.native_table(G_STORE_MAP);
        self.emit(W::LocalGet(self.tmp_map));
        self.emit(W::I32Const(!(store_map::CODE as i32)));
        self.emit(W::I32And);
        self.emit(W::I32Store8(memarg(o, 0)));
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
        self.code_writable();
        self.emit(W::If(BlockType::Empty));
        self.check_store_map(v, off, size, dirty, eip);
        if plain {
            self.emit(W::Else);
            self.check_addr(v, off, true, dirty, eip);
        }
        self.emit(W::End);
    }

    /// Marks the page a store reaches, for code that only records its code
    /// writes. `addr` is a local holding the address without `off`.
    fn record_code_write(&mut self, addr: u32, off: u32) {
        let Some((lo, hi)) = self.record_span else {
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
        self.emit(W::If(BlockType::Empty));
        // The next page's code matters only to a store that crosses into it.
        self.emit(W::LocalGet(map));
        self.emit(W::I32Const(store_map::CODE as i32));
        self.emit(W::I32And);
        self.emit(W::LocalGet(page));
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
        self.emit(W::LocalGet(page));
        let o = self.native_table(G_STORE_MAP);
        self.emit(W::LocalGet(map));
        self.emit(W::I32Const(store_map::WRITTEN as i32));
        self.emit(W::I32Or);
        self.emit(W::I32Store8(memarg(o, 0)));
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(1));
        self.emit(W::I32Store(memarg(cpu::SMC_WRITTEN, 2)));
    }

    /// Pushes the page number of `addr + off` (an i32 local).
    fn push_page(&mut self, addr: u32, off: u32) {
        self.emit(W::LocalGet(addr));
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
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(0));
        self.emit(W::I32Const(abi::fault::SMC_RESUME as i32));
        self.code_const(resume);
        self.emit(W::I32Const(0));
        self.emit(W::Call(F_FAULT));
        self.emit(W::LocalTee(self.tmp_i32));
        self.emit(W::If(BlockType::Empty));
        self.emit(W::LocalGet(self.tmp_i32));
        self.emit(W::Return);
        self.emit(W::End);
        self.emit(W::End);
    }

    /// Pushes `cpu.CODE_WRITABLE`.
    fn code_writable(&mut self) {
        if self.code_writable_local != UNASSIGNED {
            self.emit(W::LocalGet(self.code_writable_local));
            return;
        }
        self.emit(W::LocalGet(0));
        self.emit(W::I32Load(memarg(cpu::CODE_WRITABLE, 2)));
    }

    /// Re-reads `cpu.CODE_WRITABLE` into its local. Only the host changes
    /// it, and host code runs within a function only where the function
    /// waits for it (calls, preemption checks, natives, code-write
    /// barriers); everywhere else the guest's stores test the local,
    /// which the engine keeps in a register instead of reloading it around
    /// every store that might alias the CPU struct.
    fn refresh_code_writable(&mut self) {
        if self.code_writable_local != UNASSIGNED {
            self.emit(W::LocalGet(0));
            self.emit(W::I32Load(memarg(cpu::CODE_WRITABLE, 2)));
            self.emit(W::LocalSet(self.code_writable_local));
        }
    }

    /// The store-map path of a 32-bit store: one lookup; pages that need
    /// more get the precise address check and the code-write notification.
    fn check_store_map(&mut self, v: V, off: u32, size: u8, dirty: StateMask, eip: u64) {
        self.residue.store_maps += 1;
        let mem = self.m.cfg.mem_checks;
        let addr = self.local_of(v);
        let a = self.tmp_i32b;
        self.emit(W::LocalGet(addr));
        if off != 0 {
            self.emit(W::I32Const(off as i32));
            self.emit(W::I32Add);
        }
        self.emit(W::LocalSet(a));
        self.store_map_byte(a);
        self.emit(W::If(BlockType::Empty));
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
            self.emit(W::LocalGet(addr));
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
        if self.smc_pending != UNASSIGNED {
            self.code_writable();
            self.emit(W::If(BlockType::Empty));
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

    /// Pushes the address of a trapping access (see `trap_access`).
    fn trap_addr(&mut self, la: u32, off: u32) {
        self.residue.traps += 1;
        self.emit(W::LocalGet(la));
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
            self.emit(W::LocalGet(la));
            self.emit(load_instr(ty, mem, false));
            self.emit(W::Else);
            self.emit(W::LocalGet(la));
            self.emit(load_instr(ty, mem, true));
            self.emit(W::End);
        } else {
            self.emit(W::LocalGet(la));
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
        self.record_code_write(la, mem.offset);
        if mem.space == Space::Trusted {
            self.note_nonstandard_code_store(la, mem.offset, mem.size);
        }
        let vty = self.f.ty(val);
        if mem.atomic && mem.size > 1 {
            self.misaligned(la, mem.offset, mem.size);
            self.emit(W::If(BlockType::Empty));
            self.emit(W::LocalGet(la));
            self.get(val);
            self.emit(store_instr(vty, mem, false));
            self.emit(W::Else);
            self.emit(W::LocalGet(la));
            self.get(val);
            self.emit(store_instr(vty, mem, true));
            self.emit(W::End);
        } else {
            self.emit(W::LocalGet(la));
            self.get(val);
            self.covered_trap_site(addr, mem, eip, true);
            self.emit(store_instr(vty, mem, mem.atomic));
        }
    }

    /// Emits `inst`; with `keep`, its value stays on the stack instead of
    /// going to its local (a stackified value, emitted at its use).
    fn inst_value(&mut self, inst: &Inst, dirty: StateMask, keep: bool) {
        let ty = inst.dst.map(|d| self.f.ty(d));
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
            Op::Copy(a) => self.get(*a),
            Op::Bin(op, a, b) => {
                self.get(*a);
                self.get(*b);
                self.emit(bin_instr(*op));
            }
            Op::Un(op, a) => {
                self.get(*a);
                self.emit(un_instr(*op));
            }
            Op::Select { cond, t, f } => {
                self.get(*t);
                self.get(*f);
                self.get(*cond);
                self.emit(W::Select);
            }
            Op::Load { addr, mem } => {
                let checks = self.needs_check(mem) && !self.check_covered(*addr, mem.offset);
                if checks && self.trap_access(*addr, mem) {
                    let la = self.addr_local(*addr);
                    self.trap_addr(la, mem.offset);
                    self.trap_site(inst.eip, false);
                    self.emit(load_instr(ty.unwrap(), &trap_mem(mem), false));
                    self.checked(*addr, mem.offset);
                } else {
                    self.load(inst, *addr, mem, checks, dirty);
                }
            }
            Op::Store { addr, val, mem } => {
                let covered = mem.space == Space::Guest && self.check_covered(*addr, mem.offset);
                if !covered && self.trap_access(*addr, mem) {
                    self.check_store(*addr, mem.offset, mem.size, true, dirty, inst.eip);
                    let la = self.addr_local(*addr);
                    self.record_code_write(la, mem.offset);
                    self.trap_addr(la, mem.offset);
                    self.get(*val);
                    self.trap_site(inst.eip, true);
                    self.emit(store_instr(self.f.ty(*val), &trap_mem(mem), false));
                    self.checked(*addr, mem.offset);
                } else {
                    self.store(inst.eip, *addr, *val, mem, covered, dirty);
                }
            }
            Op::AtomicRmw { op, addr, val, mem } => {
                if mem.space == Space::Guest && self.m.cfg.mem_checks {
                    self.check_addr(*addr, mem.offset, true, dirty, inst.eip);
                }
                let mut la = self.addr_local(*addr);
                self.record_code_write(la, mem.offset);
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
                    self.emit(W::LocalGet(la));
                    self.emit(W::LocalSet(self.tmp_ma));
                    la = self.tmp_ma;
                }
                let ty = ty.unwrap_or(Ty::I32);
                let wide = ty == Ty::I64;
                let tmp = if wide { self.tmp_i64 } else { self.tmp_i32 };
                // Misaligned, or no atomics wanted: plain load + op + store.
                let atomics = self.m.cfg.atomics;
                if atomics {
                    self.misaligned(la, mem.offset, mem.size);
                    self.emit(W::If(BlockType::Result(val_type(ty))));
                }
                {
                    self.emit(W::LocalGet(la));
                    self.emit(load_instr(ty, mem, false));
                    self.emit(W::LocalSet(tmp));
                    self.emit(W::LocalGet(la));
                    match op {
                        RmwOp::Xchg => self.get(*val),
                        _ => {
                            self.emit(W::LocalGet(tmp));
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
                    self.emit(W::LocalGet(tmp));
                }
                if atomics {
                    self.emit(W::Else);
                    self.emit(W::LocalGet(la));
                    self.get(*val);
                    self.emit(rmw_instr(*op, mem, wide));
                    self.emit(W::End);
                }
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
                    self.emit(W::If(BlockType::Empty));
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
                if mem.space == Space::Guest && self.m.cfg.mem_checks {
                    self.check_addr(*addr, mem.offset, true, dirty, inst.eip);
                }
                let la = self.addr_local(*addr);
                self.record_code_write(la, mem.offset);
                if mem.space != Space::Native {
                    self.note_nonstandard_code_store(la, mem.offset, mem.size);
                }
                let ty = ty.unwrap_or(Ty::I32);
                let (tmp, eq) = if ty == Ty::I64 {
                    (self.tmp_i64, W::I64Eq)
                } else {
                    (self.tmp_i32, W::I32Eq)
                };
                let atomics = self.m.cfg.atomics;
                if atomics {
                    self.misaligned(la, mem.offset, mem.size);
                    self.emit(W::If(BlockType::Result(val_type(ty))));
                }
                {
                    // old = [a]; [a] = old == expected ? new : old
                    self.emit(W::LocalGet(la));
                    self.emit(load_instr(ty, mem, false));
                    self.emit(W::LocalSet(tmp));
                    self.emit(W::LocalGet(la));
                    self.get(*new);
                    self.emit(W::LocalGet(tmp));
                    self.emit(W::LocalGet(tmp));
                    self.get(*expected);
                    self.emit(eq);
                    self.emit(W::Select);
                    self.emit(store_instr(ty, mem, false));
                    self.emit(W::LocalGet(tmp));
                }
                if atomics {
                    self.emit(W::Else);
                    self.emit(W::LocalGet(la));
                    self.get(*expected);
                    self.get(*new);
                    self.emit(cmpxchg_instr(ty, mem));
                    self.emit(W::End);
                }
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
                    self.discard_pending(*single);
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
                let fi = self.m.helper_func_index(*h);
                self.emit(W::Call(fi));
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
            Op::SmcBarrier(next) => {
                self.emit(W::LocalGet(self.smc_pending));
                self.emit(W::If(BlockType::Empty));
                self.sync(dirty);
                self.emit(W::LocalGet(0));
                self.emit(W::I32Const(abi::fault::SMC_RESUME as i32));
                self.get_code(*next);
                self.emit(W::I32Const(0));
                self.emit(W::Call(F_FAULT));
                self.emit(W::LocalSet(self.tmp_i32));
                self.emit(W::I32Const(0));
                self.emit(W::LocalSet(self.smc_pending));
                self.emit(W::LocalGet(self.tmp_i32));
                self.emit(W::If(BlockType::Empty));
                self.emit(W::LocalGet(self.tmp_i32));
                self.emit(W::Return);
                self.emit(W::End);
                self.refresh_code_writable();
                self.emit(W::End);
            }
            Op::StoreIf {
                cond,
                addr,
                val,
                mem,
            } => {
                let facts = self.t.facts_local.len();
                let tree = (self.t.facts_tree.len(), self.t.alias_tree.len());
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
                self.t.facts_local.truncate(facts);
                self.restore_scope(tree.0, tree.1);
            }
            Op::FaultIf { cond, code, info } => {
                self.get(*cond);
                self.emit(W::If(BlockType::Empty));
                self.get(*info);
                let t = self.f.ty(*info);
                self.set_fault_info(t);
                self.raise(dirty & FAULT_SYNC, *code, inst.eip);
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

    // ---- Stackifying -----------------------------------------------------------
    //
    // A temporary used once, in the same block, by an instruction that reads
    // its operands straight from locals in order, can stay on the
    // WebAssembly stack: its instruction is emitted where the use reads it
    // instead of before, saving a local.set/local.get pair. Over half of a
    // module's instructions were local.get/set; fewer instructions compile
    // faster and run faster before the engine optimizes them. The producers
    // of a use's operands must be the instructions right before it, in
    // operand order (so nothing is reordered), and a producer with effects
    // (a load, which may fault) only when the use emits nothing before
    // reading it.

    /// Operands of `op` that its emission reads once each, in order, with
    /// nothing emitted before them; and whether producers with effects may
    /// supply them.
    fn stack_operands(op: &Op) -> (Operands, bool) {
        let list = |ops: &[V]| {
            let mut vregs = [0; 3];
            vregs[..ops.len()].copy_from_slice(ops);
            (vregs, ops.len())
        };
        match op {
            Op::Copy(a) | Op::Un(_, a) => (list(&[*a]), true),
            Op::Bin(_, a, b) => (list(&[*a, *b]), true),
            Op::Select { cond, t, f } => (list(&[*t, *f, *cond]), true),
            // The value is read after the address checks.
            Op::Store { val, mem, .. } if !mem.atomic || mem.size == 1 => (list(&[*val]), false),
            _ => (list(&[]), false),
        }
    }

    /// Whether `inst` can be emitted at its use: pure, or (with `effects`) a
    /// plain load.
    fn stackable(inst: &Inst, effects: bool) -> bool {
        match &inst.op {
            Op::Const(_) | Op::Copy(_) | Op::Un(..) | Op::Select { .. } => true,
            Op::Bin(op, ..) => effects || !op.can_trap(),
            Op::Load { mem, .. } => effects && !mem.atomic,
            _ => false,
        }
    }

    /// Marks the instructions of a block that are emitted at their use, in
    /// `Tables::deferred`.
    fn stackify(&mut self, blk: &Block) {
        let n = blk.insts.len();
        self.t.deferred.clear();
        self.t.deferred.resize(n, false);
        if let Term::Branch { cond, .. } = blk.term {
            self.claim(blk, &[cond], true, n);
        }
        for c in (0..n).rev() {
            if !self.t.deferred[c] {
                let ((operands, len), effects) = Self::stack_operands(&blk.insts[c].op);
                self.claim(blk, &operands[..len], effects, c);
            }
        }
    }

    /// Claims producers for `operands`, last operand first, from the
    /// instructions just before `cursor`; returns where they start.
    fn claim(&mut self, blk: &Block, operands: &[V], effects: bool, mut cursor: usize) -> usize {
        for &o in operands.iter().rev() {
            if cursor == 0 {
                break;
            }
            let j = cursor - 1;
            let p = &blk.insts[j];
            let vreg = &self.t.vregs[o as usize];
            let one_use = o >= NUM_STATE && vreg.uses == 1 && !vreg.global;
            if p.dst != Some(o) || !one_use || self.t.deferred[j] || !Self::stackable(p, effects) {
                break;
            }
            self.t.deferred[j] = true;
            let ((operands, len), effects) = Self::stack_operands(&p.op);
            cursor = self.claim(blk, &operands[..len], effects, j);
        }
        cursor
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
            self.emit(W::LocalSet(self.tmp_i32b));
            self.emit(W::LocalGet(self.tmp_i64b));
            self.emit(W::I64Const(NULL_LIMIT as i64));
            self.emit(W::I64LtU);
            self.emit(W::LocalGet(self.tmp_i64b));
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
            self.raise(dirty & FAULT_SYNC, Self::av_code(write), eip);
            self.emit(W::End);
            return;
        }
        // fault if addr < NULL_LIMIT || addr + len > guest_limit || overflow
        self.get(addr);
        self.emit(W::LocalSet(self.tmp_i32b));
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
        self.raise(dirty & FAULT_SYNC, Self::av_code(write), eip);
        self.emit(W::End);
    }

    /// Notifies the host for each code page in [addr, addr+len).
    fn fill_pattern(&mut self, dst: V, val: V, len: V, size: u8) {
        let cursor = self.tmp_i32b;
        let vectors_end = self.tmp_i32;
        let end = self.tmp_map;
        let pattern = self.new_local(ValType::V128);
        self.get(dst);
        self.emit(W::LocalSet(cursor));
        self.get(dst);
        self.get(len);
        self.emit(W::I32Add);
        self.emit(W::LocalSet(end));
        self.get(dst);
        self.get(len);
        self.emit(W::I32Const(-16));
        self.emit(W::I32And);
        self.emit(W::I32Add);
        self.emit(W::LocalSet(vectors_end));

        self.get(val);
        self.emit(if size == 2 {
            W::I16x8Splat
        } else {
            W::I32x4Splat
        });
        self.emit(W::LocalSet(pattern));
        self.emit(W::Loop(BlockType::Empty));
        self.emit(W::LocalGet(cursor));
        self.emit(W::LocalGet(pattern));
        self.emit(W::V128Store(memarg(0, 0)));
        self.fill_next(cursor, vectors_end, 16);
        self.emit(W::End);

        self.emit(W::LocalGet(cursor));
        self.emit(W::LocalGet(end));
        self.emit(W::I32Ne);
        self.emit(W::If(BlockType::Empty));
        self.emit(W::Loop(BlockType::Empty));
        self.emit(W::LocalGet(cursor));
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
        self.emit(W::LocalGet(cursor));
        self.emit(W::I32Const(i32::from(step)));
        self.emit(W::I32Add);
        self.emit(W::LocalTee(cursor));
        self.emit(W::LocalGet(end));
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
        self.emit(W::LocalSet(p));
        self.emit(W::Block(BlockType::Empty));
        self.emit(W::Loop(BlockType::Empty));
        self.emit(W::LocalGet(p));
        self.get_ma(addr);
        self.get_ma(len);
        self.emit(add.clone());
        self.emit(ge);
        self.emit(W::BrIf(1));
        self.check_code_write(p, 0);
        self.emit(W::LocalGet(p));
        self.emit(k_page);
        self.emit(add);
        self.emit(W::LocalSet(p));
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

// Helper bodies depend only on the helper, the Eflags index and the
// condition set, and most modules carry the same few: encode each once per
// thread.
thread_local! {
    static HELPER_BODIES: std::cell::RefCell<HashMap<(Helper, u32, u8), Vec<u8>>> = std::cell::RefCell::new(HashMap::new());
}

/// `eflags`: the function index of the Eflags helper.
fn gen_helper(h: Helper, eflags: u32, lazy_conditions: u8) -> wasm_encoder::Function {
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
        Helper::Tsc => {
            // param: previous (i64); local 1: the clock's value.
            locals.push(ValType::I64);
            out.push(W::GlobalGet(G_TICK));
            out.push(W::I32Load(MemArg {
                offset: 0,
                align: 2,
                memory_index: 0,
            }));
            out.push(W::I64ExtendI32U);
            out.push(W::I64Const(3_000_000));
            out.push(W::I64Mul);
            out.push(W::LocalSet(1));
            out.push(W::LocalGet(0));
            out.push(W::I64Const(64));
            out.push(W::I64Add);
            out.push(W::LocalTee(0));
            out.push(W::LocalGet(1));
            out.push(W::LocalGet(0));
            out.push(W::LocalGet(1));
            out.push(W::I64GtU);
            out.push(W::Select);
        }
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
        let cfg = super::CodegenConfig::default();
        let g = super::ModuleGen::new(&cfg, &[]);
        assert_eq!(
            g.helper_func_index(crate::ir::Helper::Eflags),
            super::F_FIRST_NATIVE
        );
    }
}
