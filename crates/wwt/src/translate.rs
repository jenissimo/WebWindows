//! Layer 7 — Orchestration, metadata and caching.
//!
//! [`translate_pe`] runs the whole pipeline over a PE file ahead of time;
//! [`translate_region`] is the fast mode used for code discovered while the
//! program runs. Both produce one WebAssembly module whose functions are
//! registered under their x86 addresses at load time.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{ensure, Result};
use serde::Serialize;

use crate::abi;
use crate::codegen::{CodegenConfig, FunctionCode, ModuleGen, Protected, Scratch};
use crate::discover::{scan_data_for_code_pointers_in, CodeSource, Discovery, SeedKind};
use crate::inline::{Caller, Plan};
use crate::ir::{
    BlockId, CallAbi, CallTarget, FlagFree, FlagFreeCallees, Function, Inst, Mem, Mode, Op, Space,
    Term, Ty,
};
use crate::lift::{lift_function, lift_planned, plan_region, LiftConfig};
use crate::opt;
use crate::parallel::{self, OneThread, Threads};
use crate::pe::{ExportTarget, PeFile};

#[derive(Debug, Clone)]
pub struct Config {
    pub lift: LiftConfig,
    pub codegen: CodegenConfig,
    /// 0: only the passes required for correctness; 1: full optimization.
    pub opt_level: u32,
    /// Scan data sections for code pointers when the file has no relocations.
    pub scan_data: bool,
    /// Inline small leaf functions into their callers (opt level 1).
    pub inline: bool,
    /// Direct (caller, callee) addresses in descending profile priority.
    pub inline_profile: Vec<(u64, u64)>,
    /// Give exported memory functions (`memmove`, `memset`, ...) built-in
    /// bodies using WebAssembly's bulk memory operations.
    pub builtins: bool,
    /// Whether the image is compiled C, which follows the C calling
    /// convention (`CallAbi::c`). `None`: decide from the image: Wine's own
    /// modules are; for a program, what its own code shows (see
    /// `prove_flags_abi`).
    pub c_abi: Option<bool>,
    /// Look for evidence that the module's code never reads the flags
    /// across calls and returns, and assume so where it holds (see
    /// `prove_flags_abi`). Set for images other than Wine's own.
    pub prove_flags_abi: bool,
    /// Replace ntdll's heap functions with the host's native heap
    /// (`builtin::NATIVE_HEAP`); applies to ntdll.dll only.
    pub native_heap: bool,
    /// Try the host's native string and locale functions before the
    /// translated ones (`builtin::NATIVE_TRY`); applies to Wine's own DLLs.
    pub native_strings: bool,
    /// Return the optimized IR (`Translation::ir`). Without it, decoded code
    /// and IR are freed as soon as the next step has what it needs of them.
    pub keep_ir: bool,
    /// Translate function by function (see `pipeline`).
    pub by_function: bool,
    /// In protected mode, for a PE whose pages the guest may replace one at a
    /// time: only functions within one page, which reach others through the
    /// lookup. Otherwise the module lists the pages it was made from
    /// (`abi::SMC_PAGES_SECTION`), and the host drops all of it when one of
    /// them changes.
    pub page_local: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            lift: LiftConfig::default(),
            codegen: CodegenConfig::default(),
            opt_level: 1,
            scan_data: true,
            inline: true,
            inline_profile: Vec::new(),
            builtins: true,
            c_abi: None,
            prove_flags_abi: false,
            native_heap: false,
            native_strings: false,
            keep_ir: false,
            by_function: true,
            page_local: false,
        }
    }
}

impl Config {
    /// Settings for code discovered while running: quick to produce.
    pub fn fast() -> Config {
        Config {
            opt_level: 0,
            ..Config::default()
        }
    }

    /// The same settings for code of `mode` (32-bit or 64-bit x86).
    pub fn with_mode(mut self, mode: Mode) -> Config {
        self.lift.mode = mode;
        self
    }

    /// Targets a 64-bit (memory64) WebAssembly memory.
    pub fn with_mem64(mut self, mem64: bool) -> Config {
        self.lift.mem64 = mem64;
        self.codegen.mem64 = mem64;
        self
    }

    /// Translates for protected mode (see `CodegenConfig::protected`), with
    /// what it needs of the other settings.
    pub fn with_protected(mut self, protected: Protected) -> Config {
        self.lift.protected = Some(protected);
        self.codegen.protected = Some(protected);
        self.lift.mem_checks = true;
        self.codegen.mem_checks = true;
        self.codegen.mem_traps = false;
        self.lift.smc_checks = true;
        self.codegen.smc_checks = true;
        self.lift.smc_deopt = true;
        self.codegen.smc_deopt = true;
        self.lift.smc_record = false;
        self.codegen.smc_record = false;
        self.codegen.report_source_ranges = false;
        self.lift.rep_fill_limit = None;
        self
    }

    pub fn protected(&self) -> bool {
        self.codegen.protected.is_some()
    }

    /// Whether calls of import stubs go through those, as the host's checks
    /// and counts do for a protected image.
    pub(crate) fn keeps_import_stubs(&self, image: bool) -> bool {
        self.protected() && image
    }

    /// Refuses settings the translator has no code for.
    fn check(&self) -> Result<()> {
        ensure!(
            self.lift.protected == self.codegen.protected,
            "lifting and code generation differ in the mode"
        );
        ensure!(
            !self.protected() || self.mode() == Mode::X86 && !self.codegen.mem64,
            "protected mode is for 32-bit x86 on a 32-bit memory"
        );
        Ok(())
    }

    pub fn mode(&self) -> Mode {
        self.lift.mode
    }

    /// Plain guest accesses rely on the engine's bounds trap (code
    /// generation's `trap_access`).
    pub fn trapping_mem(&self) -> bool {
        self.codegen.mem_traps && self.codegen.mem_checks && !self.codegen.mem64
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub functions: usize,
    pub blocks: usize,
    pub x86_instructions: usize,
    pub wasm_bytes: usize,
    /// The bytes of the longest function. Known too late for the module's
    /// own copy of the report.
    #[serde(skip)]
    pub longest_function: usize,
    pub seeds: std::collections::BTreeMap<String, usize>,
    /// Instructions the lifter could not translate: (address, text).
    pub unsupported: Vec<(u64, String)>,
    /// Indirect jumps recognized as jump tables.
    pub jump_tables: usize,
    /// Functions shown to return without their callers reading the flags
    /// (`prove_flags_abi`).
    pub flag_free_returns: usize,
}

pub struct Translation {
    pub wasm: Vec<u8>,
    /// Translated function entry points, in table order.
    pub entries: Vec<u64>,
    pub report: Report,
    /// The IR of each function after optimization (for inspection), with
    /// `Config::keep_ir`.
    pub ir: Vec<Function>,
}

/// Image description stored in the module so the runtime can load the PE
/// without parsing it again.
#[derive(Serialize)]
pub struct ImageMeta {
    /// x86 or x86-64; the runtime picks the CPU layout from it.
    pub mode: Mode,
    pub machine: u16,
    /// The base the translation was made for (where the image must load).
    pub image_base: u64,
    /// The base in the file (differs for 64-bit images moved below 4 GB).
    pub preferred_base: u64,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub entry: Option<u64>,
    pub is_dll: bool,
    pub subsystem: u16,
    pub stack_reserve: u32,
    pub stack_commit: u32,
    pub heap_reserve: u32,
    pub sections: Vec<crate::pe::Section>,
    pub imports: Vec<crate::pe::Import>,
    pub exports: Vec<crate::pe::Export>,
    pub tls: Option<crate::pe::TlsInfo>,
    pub has_relocations: bool,
}

#[derive(Serialize)]
pub(crate) struct Meta<'a> {
    pub abi_version: u32,
    /// Set when checks were compiled against this guest limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guest_limit: Option<u32>,
    pub image: Option<&'a ImageMeta>,
    pub report: &'a Report,
}

pub fn image_meta(pe: &PeFile) -> ImageMeta {
    ImageMeta {
        mode: pe.mode,
        machine: pe.machine,
        image_base: pe.image_base,
        preferred_base: pe.preferred_base,
        size_of_image: pe.size_of_image,
        size_of_headers: pe.size_of_headers,
        entry: pe.entry_point(),
        is_dll: pe.is_dll(),
        subsystem: pe.subsystem,
        stack_reserve: pe.stack_reserve,
        stack_commit: pe.stack_commit,
        heap_reserve: pe.heap_reserve,
        sections: pe.sections.clone(),
        imports: pe.imports.clone(),
        exports: pe.exports.clone(),
        tls: pe.tls.clone(),
        has_relocations: pe.relocations.is_some(),
    }
}

/// Sections the loader may drop after loading (debug information, relocations).
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;

/// Discovers code in a PE image from all static seeds plus `profile` (code
/// found at run time on earlier launches).
pub fn discover_pe(pe: &PeFile, img: &dyn CodeSource, profile: &[u64], cfg: &Config) -> Discovery {
    discover_pe_reporting(pe, img, profile, cfg, None)
}

fn discover_pe_reporting(
    pe: &PeFile,
    img: &dyn CodeSource,
    profile: &[u64],
    cfg: &Config,
    mut decoded: Option<&mut dyn FnMut(usize)>,
) -> Discovery {
    let mut d = Discovery::new_in(pe.mode);
    d.max_insts = cfg.lift.max_insts;
    if let Some(e) = pe.entry_point() {
        d.add_function_seed(e, SeedKind::Entry);
    }
    // x86-64: every function that calls or allocates stack has a `.pdata`
    // entry.
    for &rva in &pe.pdata {
        let va = pe.image_base + rva as u64;
        if img.is_code(va) {
            d.add_function_seed(va, SeedKind::Pdata);
        }
    }
    for ex in &pe.exports {
        if let ExportTarget::Rva(rva) = ex.target {
            let va = pe.image_base + rva as u64;
            if img.is_code(va) {
                d.add_function_seed(va, SeedKind::Export);
            }
        }
    }
    if let Some(tls) = &pe.tls {
        for &cb in &tls.callbacks {
            if img.is_code(cb) {
                d.add_function_seed(cb, SeedKind::TlsCallback);
            }
        }
    }
    for &p in profile {
        if img.is_code(p) {
            d.add_function_seed(p, SeedKind::Profile);
        }
    }
    // Native functions must be functions of their own, also where ntdll
    // only tail-jumps to them (`_heap_thread_detach`).
    if cfg.native_heap {
        for (va, name) in pe.code_names() {
            if crate::builtin::native_heap(&name).is_some() && img.is_code(va) {
                d.add_function_seed(va, SeedKind::Export);
            }
        }
    }
    d.explore_reporting(img, &mut decoded);
    // Code pointers in data: relocation targets (always present in DLLs),
    // otherwise a scan of data sections. Addresses already known as
    // instruction starts are reached some other way (jump tables, calls).
    let mut candidates: BTreeSet<(u64, SeedKind)> = BTreeSet::new();
    if let Some(relocs) = &pe.relocations {
        for (k, &r) in relocs.iter().enumerate() {
            let site = pe.image_base + r as u64;
            let v = if pe.reloc_types.get(k) == Some(&crate::pe::REL_DIR64) {
                img.read_u64(site)
            } else {
                img.read_u32(site).map(|v| v as u64)
            };
            if let Some(v) = v {
                // Skip values inside code that are operands of instructions in
                // code (e.g. `push offset label`), unless they point at code.
                if img.is_code(v) {
                    candidates.insert((v, SeedKind::Relocation));
                }
            }
        }
    }
    // Executables often carry no relocations: then scan their data for
    // code pointers (each confirmed by decoding). With relocations, those
    // list every pointer (one without would break when the image is
    // rebased), and a scan only finds false ones: in debug information,
    // DWARF line tables hold an address for every statement, and each
    // would split its function. Discardable sections (debug information,
    // `.reloc`) hold no pointers the program uses.
    let relocated = pe.relocations.as_ref().is_some_and(|r| !r.is_empty());
    if cfg.scan_data && !pe.is_dll() && !relocated {
        for s in &pe.sections {
            if s.is_executable()
                || s.characteristics & 0xC0 == 0x80
                || s.characteristics & IMAGE_SCN_MEM_DISCARDABLE != 0
            {
                continue;
            }
            let start = pe.image_base + s.virtual_address as u64;
            let end = start + s.raw_size.min(s.mem_size()) as u64;
            for v in scan_data_for_code_pointers_in(img, start, end, pe.mode) {
                candidates.insert((v, SeedKind::DataScan));
            }
        }
    }
    d.address_taken.extend(candidates.iter().map(|&(v, _)| v));
    for (v, kind) in candidates {
        if !d.insts.contains(&v) {
            d.add_function_seed(v, kind);
        }
    }
    d.explore_reporting(img, &mut decoded);
    // setjmp returns a second time through longjmp, after its caller's
    // frame has moved on: its return sites must be entry points.
    let setjmp_slots: Vec<u64> = pe
        .imports
        .iter()
        .filter(|i| {
            let n = i.name.to_string().to_ascii_lowercase();
            n.contains("setjmp")
        })
        .map(|i| pe.image_base + i.iat_rva as u64)
        .collect();
    if !setjmp_slots.is_empty() {
        use iced_x86::{FlowControl, OpKind, Register};
        // `[slot]`, or `[rip+slot]` in 64-bit code.
        let via_slot = |i: &iced_x86::Instruction| {
            i.op0_kind() == OpKind::Memory
                && matches!(i.memory_base(), Register::None | Register::RIP)
                && i.memory_index() == Register::None
                && setjmp_slots.contains(&i.memory_displacement64())
        };
        // Import stubs: `jmp [slot]` (how MinGW calls undeclared imports).
        let stubs: Vec<u64> = d
            .iter(img)
            .filter(|i| i.flow_control() == FlowControl::IndirectBranch && via_slot(i))
            .map(|i| i.ip())
            .collect();
        let returns: Vec<u64> = d
            .iter(img)
            .filter(|i| {
                (i.flow_control() == FlowControl::IndirectCall && via_slot(i))
                    || (i.flow_control() == FlowControl::Call
                        && crate::lift::branch_target(i, 0).is_some_and(|t| stubs.contains(&t)))
            })
            .map(|i| i.next_ip())
            .collect();
        for r in returns {
            d.add_function_seed(r, SeedKind::Call);
        }
        d.explore_reporting(img, &mut decoded);
    }
    if let Some(report) = decoded {
        report(d.insts.len());
    }
    d
}

/// The host knows the phases by these numbers, which are not in the order
/// they run in: `Inline` comes before `Emit`.
#[repr(u32)]
pub enum PePhase {
    Discover = 0,
    Lift = 1,
    Optimize = 2,
    Emit = 3,
    /// Copying callees into their callers, which are then optimized again.
    Inline = 4,
}

/// Reports phase, completed work and total work (zero when still unknown).
pub type PeProgress<'a> = dyn FnMut(PePhase, usize, usize) + 'a;

/// Translates a PE file ahead of time. The mode (x86 or x86-64) comes from
/// the file. A 64-bit image preferred above 4 GB is folded below it when the
/// target is a 32-bit memory.
pub fn translate_pe(pe: &PeFile, cfg: &Config, profile: &[u64]) -> Result<Translation> {
    translate_pe_with_progress(pe, cfg, profile, None)
}

pub fn translate_pe_with_progress(
    pe: &PeFile,
    cfg: &Config,
    profile: &[u64],
    progress: Option<&mut PeProgress<'_>>,
) -> Result<Translation> {
    translate_pe_on(&OneThread, pe, cfg, profile, progress)
}

/// `translate_pe_with_progress` on several threads. The module is the same
/// for any number of them.
pub fn translate_pe_on(
    threads: &dyn Threads,
    pe: &PeFile,
    cfg: &Config,
    profile: &[u64],
    mut progress: Option<&mut PeProgress<'_>>,
) -> Result<Translation> {
    let mut cfg = cfg.clone().with_mode(pe.mode);
    if !cfg.codegen.mem64 && pe.image_base >> 32 != 0 {
        let mut low = pe.clone();
        low.fold_below_4gb()?;
        return translate_pe_on(threads, &low, &cfg, profile, progress);
    }
    if cfg.protected() {
        // The host works on the exact state at every call and return, and none
        // of its own functions may stand in for the image's code.
        cfg.c_abi = Some(false);
        cfg.builtins = false;
        cfg.native_heap = false;
        cfg.native_strings = false;
        cfg.inline &= !cfg.page_local;
    }
    match cfg.c_abi {
        Some(true) => cfg.lift.abi = CallAbi::c(),
        None if pe.is_wine_builtin() => cfg.lift.abi = CallAbi::c(),
        None => cfg.prove_flags_abi = true,
        Some(false) => {}
    }
    cfg.lift.define_all_flags = cfg.lift.abi.flags_dead_at_ret || cfg.prove_flags_abi;
    let is_ntdll = pe
        .dll_name
        .as_deref()
        .is_some_and(|n| n.eq_ignore_ascii_case("ntdll.dll"));
    cfg.native_heap &= is_ntdll;
    // The built-in and native function bodies read their arguments the
    // 32-bit way (from the stack).
    if pe.mode != Mode::X86 {
        cfg.builtins = false;
        cfg.native_heap = false;
        cfg.native_strings = false;
    }
    let img = pe.image()?;
    let meta = image_meta(pe);
    let names: HashMap<u64, String> = pe.code_names().into_iter().collect();
    let tried = if cfg.native_strings && pe.is_wine_builtin() {
        natives_tried(pe, &img)
    } else {
        HashMap::new()
    };
    within_engine_limits(&cfg, |cfg| {
        let mut d = if let Some(report) = &mut progress {
            report(PePhase::Discover, 0, 0);
            discover_pe_reporting(
                pe,
                &img,
                profile,
                cfg,
                Some(&mut |n| report(PePhase::Discover, n, 0)),
            )
        } else {
            discover_pe(pe, &img, profile, cfg)
        };
        translate_discovered_on(
            threads,
            &img,
            &mut d,
            cfg,
            Some(&meta),
            &names,
            &tried,
            progress.as_deref_mut(),
        )
    })
}

/// WebAssembly engines refuse a module with a longer function (WebAssembly
/// JavaScript Interface, implementation-defined limits).
pub const MAX_FUNCTION_BYTES: usize = 7_654_321;

/// Translates again with shorter functions while one is too long for the
/// engines. `LiftConfig::max_insts` leaves room for 150 bytes per
/// instruction, and few kinds take more.
fn within_engine_limits(
    cfg: &Config,
    mut translate: impl FnMut(&Config) -> Result<Translation>,
) -> Result<Translation> {
    let mut out = translate(cfg)?;
    let mut cfg = Cow::Borrowed(cfg);
    while out.report.longest_function > MAX_FUNCTION_BYTES && cfg.lift.max_insts > 100 {
        cfg.to_mut().lift.max_insts /= 4;
        drop(out);
        out = translate(&cfg)?;
    }
    Ok(out)
}

/// Native implementations to try first, by function entry: those
/// `builtin::NATIVE_TRY` has for this DLL's exports (or COFF symbols), with
/// the addresses of the symbols they need (all must be present).
fn natives_tried(pe: &PeFile, img: &crate::pe::Image) -> HashMap<u64, (&'static str, Vec<u32>)> {
    let mut out = HashMap::new();
    let Some(dll) = pe.dll_name.as_deref().map(str::to_ascii_lowercase) else {
        return out;
    };
    for n in crate::builtin::NATIVE_TRY
        .iter()
        .filter(|n| n.dlls.contains(&dll.as_str()))
    {
        let va = if n.name.starts_with('_') {
            pe.symbol(n.name)
        } else {
            pe.exports
                .iter()
                .find_map(|ex| match (&ex.name, &ex.target) {
                    (Some(name), ExportTarget::Rva(rva)) if name == n.name => {
                        Some(pe.image_base + *rva as u64)
                    }
                    _ => None,
                })
        };
        // 32-bit images only (see `translate_pe`).
        let args: Option<Vec<u32>> = n
            .symbols
            .iter()
            .map(|s| pe.symbol(s).map(|a| a as u32))
            .collect();
        if let (Some(va), Some(args)) = (va, args) {
            if img.is_code(va) {
                out.insert(va, (n.import, args));
            }
        }
    }
    out
}

/// Fast mode: translates code reachable from `entries` in `src`.
pub fn translate_region(
    src: &dyn CodeSource,
    entries: &[u64],
    cfg: &Config,
) -> Result<Translation> {
    translate_region_with_known(src, entries, &[], cfg)
}

/// Fast mode with a set of function entries already translated elsewhere,
/// which are called through the lookup rather than translated again.
pub fn translate_region_with_known(
    src: &dyn CodeSource,
    entries: &[u64],
    known: &[u64],
    cfg: &Config,
) -> Result<Translation> {
    within_engine_limits(cfg, |cfg| {
        let mut d = Discovery::new_in(cfg.mode());
        d.max_insts = cfg.lift.max_insts;
        for &k in known {
            if !entries.contains(&k) {
                d.functions.insert(k);
                d.external.insert(k);
            }
        }
        for &e in entries {
            d.add_function_seed(e, SeedKind::Profile);
        }
        d.explore(src);
        translate_discovered(src, &mut d, cfg, None, &HashMap::new(), &HashMap::new())
    })
}

/// Lifts, optimizes and generates code for every discovered function.
/// `names` (symbols by address) label functions in the module's name
/// section, for profilers and debuggers, and select native heap functions;
/// `tried` gives functions a native implementation to try first. The decoded
/// code in `d` is gone afterwards without `Config::keep_ir`.
pub fn translate_discovered(
    src: &dyn CodeSource,
    d: &mut Discovery,
    cfg: &Config,
    meta: Option<&ImageMeta>,
    names: &HashMap<u64, String>,
    tried: &HashMap<u64, (&'static str, Vec<u32>)>,
) -> Result<Translation> {
    translate_discovered_on(&OneThread, src, d, cfg, meta, names, tried, None)
}

/// `translate_discovered` on several threads.
#[allow(clippy::too_many_arguments)]
pub fn translate_discovered_on(
    threads: &dyn Threads,
    src: &dyn CodeSource,
    d: &mut Discovery,
    cfg: &Config,
    meta: Option<&ImageMeta>,
    names: &HashMap<u64, String>,
    tried: &HashMap<u64, (&'static str, Vec<u32>)>,
    mut progress: Option<&mut PeProgress<'_>>,
) -> Result<Translation> {
    cfg.check()?;
    if cfg.page_local {
        d.jump_tables.retain(|&pc, table| table.on_page(pc >> 12));
    }
    if cfg.by_function {
        return crate::pipeline::translate(threads, src, d, cfg, meta, names, tried, progress);
    }
    let mut report = Report::default();
    let mut progress = |phase, completed, total| {
        if let Some(report) = &mut progress {
            report(phase, completed, total);
        }
    };
    progress(PePhase::Lift, 0, 0);
    for k in d.seed_kinds.values() {
        *report.seeds.entry(format!("{k:?}")).or_default() += 1;
    }
    report.jump_tables = d.jump_tables.len();
    report.x86_instructions = d.insts.len();
    let mut funcs: Vec<Function> = vec![];
    let mut covered = (meta.is_some() && cfg.prove_flags_abi).then(HashSet::new);
    let mut joined =
        (covered.is_some() && cfg.opt_level > 0 && cfg.mode() == Mode::X86).then(HashSet::new);
    let mut done: BTreeSet<u64> = BTreeSet::new();
    loop {
        let todo: Vec<u64> = d.functions.iter().filter(|f| !done.contains(f)).collect();
        if todo.is_empty() {
            break;
        }
        for entry in todo {
            done.insert(entry);
            // Entries outside the decodable region (calls out of a fast-mode
            // window) are reached through the lookup instead.
            if !d.insts.contains(&entry) {
                continue;
            }
            let name = names.get(&entry);
            let native = name
                .and_then(|n| crate::builtin::native_heap(n))
                .filter(|_| cfg.native_heap);
            let builtin = name
                .and_then(|n| crate::builtin::Builtin::by_name(n))
                .filter(|_| cfg.builtins);
            let mut f = match (native, builtin) {
                (Some(n), _) => crate::builtin::native_body(entry, n, cfg.lift.mem64),
                (None, Some(b)) => crate::builtin::body(entry, b, cfg.lift.mem64),
                (None, None) => {
                    let (covered, joined) = (covered.as_mut(), joined.as_mut());
                    let (region, extra) = plan_region(src, d, entry, &cfg.lift, covered, joined);
                    for e in extra {
                        d.add_function_seed(e, SeedKind::Call);
                    }
                    if cfg.page_local && !region.on_one_page(src, d) {
                        continue;
                    }
                    let (mut f, unsupported) = lift_planned(src, d, &region, &cfg.lift);
                    // Lifting grows the lists as it goes; until the optimizer
                    // gets to the function, all others are lifted.
                    f.shrink_to_fit();
                    report.unsupported.extend(unsupported);
                    match tried.get(&entry) {
                        Some((n, args)) => crate::builtin::with_native_try(f, n, args.clone()),
                        None => f,
                    }
                }
            };
            f.trapping_mem = cfg.trapping_mem();
            funcs.push(f);
            if funcs.len() % 64 == 0 {
                progress(PePhase::Lift, funcs.len(), 0);
            }
        }
    }
    let sources = if cfg.codegen.report_source_ranges && cfg.mode() == Mode::X86 && meta.is_none() {
        source_ranges(src, d)
    } else {
        vec![]
    };
    let pages = smc_pages(src, d, cfg, meta);
    if !cfg.keep_ir {
        d.forget_code();
    }
    let total = funcs.len();
    progress(PePhase::Lift, total, 0);
    progress(PePhase::Optimize, 0, total);
    if !cfg.keeps_import_stubs(meta.is_some()) {
        call_through_import_stubs(&mut funcs);
    }
    if cfg.prove_flags_abi {
        let reading = flag_reading_slots(meta);
        // Condition reads name the flag operands they use once lowered
        // (`jp` after `sahf` reads only the flags `sahf` set).
        parallel::for_each(threads, &mut funcs, |_, f| opt::lower_flags(f), |_| {});
        let outside = reachable_from_outside(meta, d, || funcs.iter().map(|f| f.entry));
        report.flag_free_returns =
            prove_flags_abi_on(threads, &mut funcs, reading, outside.as_ref());
    }
    parallel::for_each(
        threads,
        &mut funcs,
        |_, f| opt::optimize(f, cfg.opt_level),
        |n| progress(PePhase::Optimize, n, total),
    );
    report.blocks = funcs.iter().map(|f| f.blocks.len()).sum();
    if cfg.opt_level > 0 && cfg.inline {
        progress(PePhase::Inline, 0, total);
        inline_on(
            threads,
            &mut funcs,
            |f| Plan::new(f),
            cfg.opt_level,
            |n, of| progress(PePhase::Inline, n, of),
        );
        if !cfg.inline_profile.is_empty() && cfg.mode() == Mode::X86 && !cfg.codegen.mem64 {
            let edges = &cfg.inline_profile;
            inline_on(
                threads,
                &mut funcs,
                |f| Plan::profiled(f, edges),
                cfg.opt_level,
                |_, _| {},
            );
        }
    }
    funcs.sort_by_key(|f| f.entry);
    report.functions = funcs.len();
    report.unsupported.sort();
    report.unsupported.dedup();
    let entries: Vec<u64> = funcs.iter().map(|f| f.entry).collect();
    let meta_json = serde_json::to_string(&Meta {
        abi_version: abi::abi_version(cfg.protected()),
        guest_limit: cfg.codegen.guest_limit,
        image: meta,
        report: &report,
    })?;
    // The code width follows the mode even with no functions (a DLL that
    // only forwards its exports).
    let mut gen = ModuleGen::new(&cfg.codegen, &funcs)
        .with_code64(cfg.mode() == Mode::X64 && cfg.codegen.mem64)
        .with_names(names)
        .with_code(src)
        .with_smc_ranges(sources);
    if let Some(pages) = pages {
        gen = gen.with_smc_pages(pages);
    }
    if cfg.page_local {
        gen = gen.without_direct_calls();
    }
    progress(PePhase::Emit, 0, total);
    let mut code: Vec<_> = funcs.into_iter().map(|f| (Some(f), None)).collect();
    parallel::for_each_with(
        threads,
        &mut code,
        Scratch::default,
        |scratch, _, (f, code)| {
            let f = if cfg.keep_ir {
                f.as_ref().map(Cow::Borrowed)
            } else {
                f.take().map(Cow::Owned)
            };
            *code = f.map(|f| gen.function_code(f, scratch));
        },
        |n| progress(PePhase::Emit, n, total),
    );
    let (ir, bodies): (Vec<_>, Vec<_>) = code.into_iter().unzip();
    let bodies: Vec<FunctionCode> = bodies.into_iter().flatten().collect();
    report.longest_function = bodies.iter().map(FunctionCode::max_size).max().unwrap_or(0);
    let wasm = gen.assemble(&entries, bodies, &meta_json);
    report.wasm_bytes = wasm.len();
    Ok(Translation {
        wasm,
        entries,
        report,
        ir: ir.into_iter().flatten().collect(),
    })
}

/// The import slots of functions that read the flags on entry. Wine's
/// exports never do, except `_chkesp` (MSVC debug builds' stack check after
/// calls).
pub(crate) fn flag_reading_slots(meta: Option<&ImageMeta>) -> HashSet<u64> {
    let slots = |m: &ImageMeta| {
        m.imports
            .iter()
            .filter(|i| i.name.to_string().contains("chkesp"))
            .map(|i| m.image_base + i.iat_rva as u64)
            .collect()
    };
    meta.map(slots).unwrap_or_default()
}

/// A DLL's functions are also called by other modules, which may read the
/// flags they return with: those whose address leaves the module (exports,
/// pointers in data, entries found at run time). Without relocations its
/// pointers are unknown: all of the `entries`. `None` for other images.
pub(crate) fn reachable_from_outside<I: Iterator<Item = u64>>(
    meta: Option<&ImageMeta>,
    d: &Discovery,
    entries: impl Fn() -> I,
) -> Option<HashSet<u64>> {
    let m = meta.filter(|m| m.is_dll)?;
    if !m.has_relocations || d.address_taken.is_empty() {
        return Some(entries().collect());
    }
    let mut out: HashSet<u64> = d.address_taken.iter().copied().collect();
    out.extend(m.exports.iter().filter_map(|ex| match ex.target {
        ExportTarget::Rva(rva) => Some(m.image_base + rva as u64),
        _ => None,
    }));
    let profile = d.seed_kinds.iter().filter(|(_, &k)| k == SeedKind::Profile);
    out.extend(profile.map(|(&va, _)| va));
    Some(out)
}

/// Inlines what `plan` decides. Each function made is optimized before its
/// thread makes the next: until then it takes much more memory.
fn inline_on(
    threads: &dyn Threads,
    funcs: &mut [Function],
    plan: impl for<'a> FnOnce(&'a mut [Function]) -> Plan<'a>,
    opt_level: u32,
    mut progress: impl FnMut(usize, usize),
) {
    let Plan { callers, bodies } = plan(funcs);
    let total = callers.len();
    let mut work: Vec<(usize, Option<Caller>, Option<Function>)> = callers
        .into_iter()
        .map(|c| (c.index, Some(c), None))
        .collect();
    parallel::for_each(
        threads,
        &mut work,
        |_, (_, caller, new)| {
            *new = caller.take().map(|c| {
                let mut f = c.inline(&bodies);
                opt::optimize(&mut f, opt_level);
                f
            });
        },
        |n| progress(n, total),
    );
    let new: Vec<(usize, Option<Function>)> = work.into_iter().map(|(i, _, f)| (i, f)).collect();
    for (i, f) in new {
        funcs[i] = f.unwrap();
    }
}

/// The address ranges the module was made from, for the runtime to watch:
/// decoded instructions and jump tables.
pub(crate) fn source_ranges(src: &dyn CodeSource, d: &Discovery) -> Vec<(u32, u32)> {
    let mut sources = BTreeSet::new();
    for i in d.iter(src) {
        sources.insert((i.ip() as u32, i.ip() as u32 + i.len() as u32));
    }
    for table in d
        .jump_tables
        .values()
        .filter(|table| !table.targets.is_empty())
    {
        let start = table.base as u32;
        let end = start + table.targets.len() as u32 * table.entry_size as u32;
        sources.insert((start, end));
    }
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for (start, end) in sources {
        if let Some((_, previous_end)) = ranges.last_mut().filter(|r| r.1 >= start) {
            *previous_end = (*previous_end).max(end);
        } else {
            ranges.push((start, end));
        }
    }
    ranges
}

/// The pages a protected PE that is not `Config::page_local` lists.
pub(crate) fn smc_pages(
    src: &dyn CodeSource,
    d: &Discovery,
    cfg: &Config,
    meta: Option<&ImageMeta>,
) -> Option<Vec<u32>> {
    (cfg.protected() && meta.is_some() && !cfg.page_local).then(|| {
        let ranges = source_ranges(src, d).into_iter();
        let pages: BTreeSet<u32> = ranges.flat_map(|(s, e)| s >> 12..=(e - 1) >> 12).collect();
        pages.into_iter().collect()
    })
}

/// A direct call to an import stub (`jmp [slot]`, how MinGW programs
/// call their imports) calls through the slot instead: one call instead of
/// two, and the lookup resolves the slot's target (which may itself be a
/// thunk the runtime resolved, see runtime/wine/thunks.mjs). Tail jumps
/// to stubs likewise. In 64-bit code the slot holds 8 bytes.
fn call_through_import_stubs(funcs: &mut [Function]) {
    let stubs: Stubs = funcs.iter().filter_map(import_stub).collect();
    funcs.iter_mut().for_each(|f| through_stubs(f, &stubs));
}

/// Import stubs: by entry, the slot, the size of what it holds, and the
/// types of its address and of that.
pub(crate) type Stubs = HashMap<u64, (u64, u8, Ty, Ty)>;

/// An entry of [`Stubs`] when `f` is one.
pub(crate) fn import_stub(f: &Function) -> Option<(u64, (u64, u8, Ty, Ty))> {
    let [b] = f.blocks.as_slice() else {
        return None;
    };
    let Term::JmpInd(v) = b.term else { return None };
    match b.insts.as_slice() {
        [Inst {
            dst: Some(c),
            op: Op::Const(slot),
            ..
        }, Inst {
            dst: Some(l),
            op: Op::Load { addr, mem },
            ..
        }] if *l == v
            && addr == c
            && mem.offset == 0
            && (mem.size == 4 || f.mode == Mode::X64 && mem.size == 8) =>
        {
            Some((f.entry, (*slot, mem.size, f.ty(*c), f.ty(*l))))
        }
        _ => None,
    }
}

/// See [`call_through_import_stubs`].
pub(crate) fn through_stubs(f: &mut Function, stubs: &Stubs) {
    if stubs.is_empty() {
        return;
    }
    for b in 0..f.blocks.len() {
        let target = match f.blocks[b].term {
            Term::Call {
                target: CallTarget::Direct(t),
                ..
            }
            | Term::Exit(t) => t,
            _ => continue,
        };
        let Some(&(slot, size, slot_ty, ty)) = stubs.get(&target) else {
            continue;
        };
        if target == f.entry {
            continue;
        }
        let eip = f.blocks[b].insts.last().map_or(f.blocks[b].addr, |i| i.eip);
        let c = f.new_vreg(slot_ty);
        let v = f.new_vreg(ty);
        let blk = &mut f.blocks[b];
        blk.insts.push(Inst {
            dst: Some(c),
            op: Op::Const(slot),
            eip,
        });
        blk.insts.push(Inst {
            dst: Some(v),
            op: Op::Load {
                addr: c,
                mem: Mem {
                    size,
                    signed: false,
                    space: Space::Trusted,
                    offset: 0,
                    atomic: false,
                },
            },
            eip,
        });
        blk.term = match blk.term {
            Term::Call { ret, cont, .. } => Term::Call {
                target: CallTarget::Indirect(v),
                ret,
                cont,
            },
            _ => Term::JmpInd(v),
        };
    }
}
/// Lazy flag state, which the C calling convention leaves dead across calls.
const FLAGS: [u32; 5] = crate::ir::FLAG_STATE;

/// For a module's functions (lifted, not yet optimized): finds the callees
/// that never need the flags on entry, so calls to them need not write the
/// flags back, and the functions whose callers never read the flags they
/// return with (as Delphi's runtime has its callers do), whose returns then
/// skip writing them back too. That holds of almost all compiled C, where
/// it saves the flag write-backs and often the flag computations
/// themselves. A program's functions are called by the program itself or by
/// system code, which never reads the flags after a call. A DLL's are also
/// called by other modules, whose reads are not seen here: `outside` lists
/// the entries other modules can reach, which keep the flags they return
/// with, as do functions the module never calls itself. Returns how many
/// functions return without writing the flags back.
///
/// Callees are found from the optimistic start (all of them) by removing
/// those that need the flags on entry until none does, so a function that
/// needs them only through its own callees is removed as well; returns
/// likewise, from all of them flag-free, until no caller reads the flags
/// after a call to a function assumed not to write them back.
pub fn prove_flags_abi(
    funcs: &mut [Function],
    reading_slots: HashSet<u64>,
    outside: Option<&HashSet<u64>>,
) -> usize {
    prove_flags_abi_on(&OneThread, funcs, reading_slots, outside)
}

fn prove_flags_abi_on(
    threads: &dyn Threads,
    funcs: &mut [Function],
    reading_slots: HashSet<u64>,
    outside: Option<&HashSet<u64>>,
) -> usize {
    let n = funcs.len();
    let index: HashMap<u64, usize> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.entry, i))
        .collect();
    // Who calls or jumps to whom, within the module; who leaves through an
    // indirect jump that is not an import stub.
    let mut callers: Vec<Vec<usize>> = vec![vec![]; n];
    let mut exits: Vec<Vec<usize>> = vec![vec![]; n];
    let mut jumps_anywhere = vec![false; n];
    for (i, f) in funcs.iter().enumerate() {
        for (b, blk) in f.blocks.iter().enumerate() {
            match blk.term {
                Term::Call {
                    target: CallTarget::Direct(t),
                    ..
                } => {
                    if let Some(&j) = index.get(&t) {
                        callers[j].push(i);
                    }
                }
                Term::Exit(t) => {
                    if let Some(&j) = index.get(&t) {
                        callers[j].push(i);
                        exits[i].push(j);
                    }
                }
                Term::JmpInd(v) => jumps_anywhere[i] |= opt::slot_of(f, b as BlockId, v).is_none(),
                _ => {}
            }
        }
    }
    let shared = std::sync::Arc::new(FlagFree {
        entries: index.keys().copied().collect(),
        needing: Default::default(),
        reading_slots,
    });
    for f in funcs.iter_mut() {
        f.abi.flags_dead_at_ret = true;
        f.abi.flag_free_callees = FlagFreeCallees::Known(shared.clone());
    }
    let mut need: Vec<Vec<u8>> = vec![vec![]; n];
    let mut queued = vec![true; n];
    let mut work: Vec<usize> = (0..n).collect();
    loop {
        // Callees that need the flags on entry, until none is added. Each
        // round looks at its functions with the callees found so far.
        while !work.is_empty() {
            let found = parallel::map(threads, &work, |&i| flags_needed(&funcs[i]));
            for (&i, n) in work.iter().zip(found) {
                queued[i] = false;
                need[i] = n;
            }
            let mut needing = shared.needing.write().unwrap();
            let mut next = vec![];
            for &i in &work {
                if need[i][0] != 0 && needing.insert(funcs[i].entry) {
                    for &c in &callers[i] {
                        if !queued[c] {
                            queued[c] = true;
                            next.push(c);
                        }
                    }
                }
            }
            work = next;
        }
        // Whose returns are observed: callees of calls whose continuation
        // needs the flags, and, through tail jumps, the functions those
        // leave through. (Calls and jumps through import slots reach other
        // modules, whose returns are not decided here.)
        let mut observed: Vec<bool> = match outside {
            None => vec![false; n],
            Some(o) => (0..n)
                .map(|i| o.contains(&funcs[i].entry) || callers[i].is_empty())
                .collect(),
        };
        let mut any = false;
        for (i, f) in funcs.iter().enumerate() {
            for (b, blk) in f.blocks.iter().enumerate() {
                if let Term::Call { target, cont, .. } = &blk.term {
                    if need[i][*cont as usize] == 0 {
                        continue;
                    }
                    match target {
                        CallTarget::Direct(t) => {
                            if let Some(&j) = index.get(t) {
                                observed[j] = true;
                            }
                        }
                        CallTarget::Indirect(v) => {
                            any |= opt::slot_of(f, b as BlockId, *v).is_none();
                        }
                    }
                }
            }
        }
        let mut stack: Vec<usize> = (0..n).filter(|&i| observed[i]).collect();
        while let Some(i) = stack.pop() {
            any |= jumps_anywhere[i];
            for &j in &exits[i] {
                if !observed[j] {
                    observed[j] = true;
                    stack.push(j);
                }
            }
        }
        // A function whose returns now keep the flags may pass its
        // caller's on to its callees: look at it again.
        for (i, f) in funcs.iter_mut().enumerate() {
            if (observed[i] || any) && f.abi.flags_dead_at_ret {
                f.abi.flags_dead_at_ret = false;
                queued[i] = true;
                work.push(i);
            }
        }
        if work.is_empty() {
            return funcs.iter().filter(|f| f.abi.flags_dead_at_ret).count();
        }
    }
}

/// For each block of `f`: which of the lazy flag vregs (bit k for
/// `FLAGS[k]`) the code from its start on reads before writing, itself or
/// by passing them on, unwritten, to code that reads them: a callee or
/// jump target that is not flag-free, or a caller when returns keep the
/// flags (`term_sync`). Faults do not count: the flags are not precise
/// there.
fn flags_needed(f: &Function) -> Vec<u8> {
    let flag_bit = |v: u32| FLAGS.iter().position(|&x| x == v).map(|k| 1u8 << k);
    let all = (1u8 << FLAGS.len()) - 1;
    let flag_mask: opt::StateMask = FLAGS.iter().map(|&v| 1u64 << v).sum();
    let at_term: Vec<u8> = (0..f.blocks.len())
        .map(|b| {
            let t = &f.blocks[b].term;
            let passes = t.syncs()
                && !matches!(t, Term::Fault { .. })
                && opt::term_sync(f, b as BlockId) & flag_mask != 0;
            if passes {
                all
            } else {
                0
            }
        })
        .collect();
    let mut need = vec![0u8; f.blocks.len()];
    let post: Vec<BlockId> = f.rpo().into_iter().rev().collect();
    loop {
        let mut changed = false;
        for &b in &post {
            let blk = &f.blocks[b as usize];
            let mut n = at_term[b as usize];
            // After a call the flags are the callee's.
            if !matches!(blk.term, Term::Call { .. }) {
                for s in blk.term.successors() {
                    n |= need[s as usize];
                }
            }
            for u in blk.term.uses() {
                n |= flag_bit(u).unwrap_or(0);
            }
            for inst in blk.insts.iter().rev() {
                if let Some(bit) = inst.dst.and_then(flag_bit) {
                    let used = n & bit != 0;
                    n &= !bit;
                    // A dead flag computation reads nothing.
                    if !used && !inst.op.has_side_effects() && !inst.op.may_fault() {
                        continue;
                    }
                }
                // Before optimization, condition and EFLAGS reads name the
                // flag state implicitly.
                if matches!(inst.op, Op::Cond(_) | Op::Eflags) {
                    n |= all;
                }
                for u in inst.op.uses() {
                    n |= flag_bit(u).unwrap_or(0);
                }
            }
            if n != need[b as usize] {
                need[b as usize] = n;
                changed = true;
            }
        }
        if !changed {
            return need;
        }
    }
}

/// Translates a single code snippet at `base` (used by the instruction test
/// suite): everything outside the snippet is an exit.
pub fn translate_snippet(code: &[u8], base: u64, cfg: &Config) -> (Function, Vec<(u64, String)>) {
    let src = crate::discover::FlatCode {
        base,
        bytes: code.to_vec(),
    };
    let mut d = Discovery::new_in(cfg.mode());
    d.add_function_seed(base, SeedKind::Profile);
    d.explore(&src);
    let lifted = lift_function(&src, &d, base, &cfg.lift);
    cfg.check().expect("settings for snippets");
    let mut f = lifted.func;
    f.trapping_mem = cfg.trapping_mem();
    opt::optimize(&mut f, cfg.opt_level);
    (f, lifted.unsupported)
}

/// Builds a module from already-optimized functions without direct calls
/// between them (their entries may coincide).
pub fn build_module(funcs: &[Function], cfg: &Config) -> Vec<u8> {
    let gen = ModuleGen::new(&cfg.codegen, funcs).without_direct_calls();
    gen.build(funcs, "{}")
}
