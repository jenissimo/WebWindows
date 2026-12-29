//! Translates the functions of a module one by one.
//!
//! The IR of a module takes many times the memory of its code. Each
//! function therefore goes all the way from x86 code to WebAssembly before
//! its IR is freed, and IR that is needed a second time is computed again,
//! but for a limited part of it (see [`KEPT`]) and for what is inlined into
//! other functions, which stays until the last of those is done.
//!
//! Each step needs all of the one before it. "One by one" are those that
//! need nothing else: threads share their functions, in any order.
//!
//! 1. [`plan`]: which blocks each function consists of. In order: one
//!    function can leave out what another has, and new ones come of it.
//! 2. [`Module::summarize`], one by one: lifts a function and notes what the
//!    others have to know about it.
//! 3. [`flow::prove`], at once: what functions may assume about the flags
//!    across calls and returns.
//! 4. [`Inlining::prepare`], one by one: optimizes the functions that seem
//!    small enough to be inlined, and shelves those that are.
//! 5. [`Inlining::prepare_profiled`], one by one: the same for the callees a
//!    profile names, which are inlined with what was inlined into them.
//! 6. [`Inlining::finish`], one by one: optimizes a function, replaces calls
//!    by what is on the shelf, optimizes the result and generates its code.
//! 7. [`Inlining::correct`], at once: whether to inline a callee can depend
//!    on how many calls of it there are once the functions are optimized,
//!    which is only known now; step 4 had to guess. The few functions where
//!    that makes a difference go through step 6 again.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;

use crate::abi;
use crate::builtin::{self, Builtin};
use crate::codegen::{FunctionCode, ModuleGen, Scratch};
use crate::discover::{CodeSource, Discovery, SeedKind};
use crate::hash::IntMap;
use crate::inline::{self, Call, Callee, Profile, Shape};
use crate::ir::*;
use crate::lift::{lift_planned, plan_region, Region};
use crate::opt;
use crate::parallel::{self, Threads};
use crate::translate::{
    callers, flag_reading_slots, import_stub, smc_pages, source_ranges, through_stubs, Config,
    ImageMeta, Meta, PePhase, PeProgress, Report, Stubs, Translation,
};

pub(crate) mod flow;

use flow::Flow;

#[allow(clippy::too_many_arguments)]
pub(crate) fn translate(
    threads: &dyn Threads,
    src: &dyn CodeSource,
    d: &mut Discovery,
    cfg: &Config,
    meta: Option<&ImageMeta>,
    names: &HashMap<u64, String>,
    tried: &HashMap<u64, (&'static str, Vec<u32>)>,
    mut progress: Option<&mut PeProgress<'_>>,
) -> Result<Translation> {
    let mut progress = |phase, completed, total| {
        if let Some(report) = &mut progress {
            report(phase, completed, total);
        }
    };
    let mut report = Report {
        jump_tables: d.jump_tables.len(),
        x86_instructions: d.insts.len(),
        ..Report::default()
    };
    for k in d.seed_kinds.values() {
        *report.seeds.entry(format!("{k:?}")).or_default() += 1;
    }

    progress(PePhase::Lift, 0, 0);
    let units = plan(src, d, cfg, meta.is_some(), names, |planned| {
        progress(PePhase::Lift, planned, 0)
    });
    let n = units.len();
    let entries: Vec<u64> = units.iter().map(|u| u.entry).collect();
    let mut module = Module::new(src, d, cfg, names, tried, units);
    if !cfg.keeps_import_stubs(meta.is_some()) {
        module.find_stubs();
    }
    let reading_slots = flag_reading_slots(meta);
    let mut summaries: Vec<Summary> = (0..n).map(|_| Summary::default()).collect();
    parallel::for_each(
        threads,
        &mut summaries,
        |i, summary| *summary = module.summarize(i, &reading_slots),
        |done| progress(PePhase::Lift, done, n),
    );
    let mut chosen: Vec<bool> = entries
        .iter()
        .map(|e| cfg.only.as_ref().is_none_or(|o| o.contains(e)))
        .collect();
    let mut round: Vec<usize> = (0..n).filter(|&i| chosen[i]).collect();
    for _ in 0..cfg.grow.1 {
        let mut next = vec![];
        for &c in round.iter().flat_map(|&i| &summaries[i].calls) {
            let c = c as usize;
            if !chosen[c] && summaries[c].shape.size <= cfg.grow.0 {
                chosen[c] = true;
                next.push(c);
            }
        }
        round = next;
    }
    let emits = |i: usize| chosen[i];
    let emitted: Vec<u64> = (0..n).filter(|&i| emits(i)).map(|i| entries[i]).collect();
    for summary in &mut summaries {
        report.unsupported.append(&mut summary.unsupported);
    }
    report.unsupported.sort();
    report.unsupported.dedup();
    if cfg.prove_flags_abi {
        let flows: Vec<Flow> = summaries.iter_mut().filter_map(|s| s.flow.take()).collect();
        let (needing, dead_at_ret) =
            flow::prove(&flows, entries.iter().copied(), &callers(meta, d));
        report.flag_free_returns = dead_at_ret.iter().filter(|dead| **dead).count();
        module.assume(needing, dead_at_ret, reading_slots);
    }

    // What the comparison in front of the call has let through is no usual target.
    let guessed = cfg.usual_targets.iter().map(|&(ret, to)| {
        (
            ret,
            if module.guesses.contains_key(&ret) {
                0
            } else {
                to
            },
        )
    });
    let guessed: Vec<(u64, u64)> = guessed.collect();
    // The code width follows the mode even with no functions (a DLL that
    // only forwards its exports).
    let mut gen = ModuleGen::for_entries(&cfg.codegen, &emitted)
        .with_code64(cfg.mode() == Mode::X64 && cfg.codegen.mem64)
        .with_names(names)
        .with_code(src)
        .with_usual_targets(match cfg.guess_targets {
            true => &guessed,
            false => &cfg.usual_targets,
        });
    if cfg.page_local {
        gen = gen.without_direct_calls();
    }
    let mut inlining = Inlining::new(&module, summaries);
    let mut done: Vec<Option<Finished>> = (0..n).map(|_| None).collect();
    let likely: Vec<usize> = (0..n).filter(|&i| inlining.likely[i]).collect();
    // Those take two steps of the work. It is reported in functions.
    let first = likely.len();
    let share = |steps: usize| (steps as u64 * n as u64 / (first + n).max(1) as u64) as usize;
    progress(PePhase::Optimize, 0, n);
    each(
        threads,
        &mut done,
        likely,
        |i, scratch| inlining.prepare(i, &gen, scratch),
        |done| progress(PePhase::Optimize, share(done), n),
    );
    let mut callees = inlining.profiled_callees();
    parallel::for_each(
        threads,
        &mut callees,
        |_, i| inlining.prepare_profiled(*i),
        |_| {},
    );
    parallel::for_each_with(
        threads,
        &mut done,
        Scratch::default,
        |scratch, i, done| {
            if !emits(i) {
                inlining.see(i);
            } else if done.is_none() {
                *done = Some(inlining.finish(i, &gen, scratch));
            }
            inlining.release(i);
        },
        |done| progress(PePhase::Optimize, share(first + done), n),
    );
    let mut again = inlining.correct();
    again.retain(|&i| emits(i));
    each(
        threads,
        &mut done,
        again,
        |i, scratch| Some(inlining.finish(i, &gen, scratch)),
        |_| {},
    );

    report.functions = n;
    let seen = inlining.seen.iter().filter_map(OnceLock::get);
    report.blocks = seen.map(|s| s.blocks).sum();
    if cfg.codegen.report_source_ranges && cfg.mode() == Mode::X86 && meta.is_none() {
        gen = gen.with_smc_ranges(source_ranges(src, d));
    }
    if let Some(pages) = smc_pages(src, d, cfg, meta) {
        gen = gen.with_smc_pages(pages);
    }
    drop(inlining);
    drop(module);
    if !cfg.keep_ir {
        d.forget_code();
    }
    let meta_json = serde_json::to_string(&Meta {
        abi_version: abi::abi_version(cfg.protected()),
        guest_limit: cfg.codegen.guest_limit,
        image: meta,
        report: &report,
    })?;
    progress(PePhase::Emit, 0, n);
    let (mut codes, mut ir) = (Vec::with_capacity(n), vec![]);
    let done = done.into_iter().enumerate().filter(|(i, _)| emits(*i));
    for f in done.filter_map(|(_, f)| f) {
        codes.push(f.code);
        ir.extend(f.ir.map(|f| *f));
    }
    report.longest_function = codes.iter().map(FunctionCode::max_size).max().unwrap_or(0);
    let wasm = gen.assemble(&emitted, codes, &meta_json);
    progress(PePhase::Emit, n, n);
    report.wasm_bytes = wasm.len();
    Ok(Translation {
        wasm,
        entries: emitted,
        report,
        ir,
    })
}

/// Puts what `work` makes of `functions` in their places in `done`.
fn each(
    threads: &dyn Threads,
    done: &mut [Option<Finished>],
    functions: Vec<usize>,
    work: impl Fn(usize, &mut Scratch) -> Option<Finished> + Sync,
    progress: impl FnMut(usize),
) {
    let mut results: Vec<(usize, Option<Finished>)> =
        functions.into_iter().map(|i| (i, None)).collect();
    parallel::for_each_with(
        threads,
        &mut results,
        Scratch::default,
        |scratch, _, (i, result)| *result = work(*i, scratch),
        progress,
    );
    for (i, result) in results {
        done[i] = result;
    }
}

/// A function to translate.
struct Unit {
    entry: u64,
    /// `None`: it has a body of our own (see [`substitute`]).
    region: Option<Region>,
}

/// The functions of a module by entry. `image`: it is a whole image rather
/// than a piece of code. Reports how many there are so far.
fn plan(
    src: &dyn CodeSource,
    d: &mut Discovery,
    cfg: &Config,
    image: bool,
    names: &HashMap<u64, String>,
    mut progress: impl FnMut(usize),
) -> Vec<Unit> {
    let mut covered = (image && cfg.prove_flags_abi).then(HashSet::new);
    let mut joined =
        (covered.is_some() && cfg.opt_level > 0 && cfg.mode() == Mode::X86).then(HashSet::new);
    let mut units = vec![];
    let mut todo: Vec<u64> = d.functions.iter().collect();
    while !todo.is_empty() {
        let mut more = BTreeSet::new();
        for entry in todo {
            // Entries outside the decodable region (calls out of a fast-mode
            // window) are reached through the lookup instead.
            if !d.insts.contains(&entry) {
                continue;
            }
            let region = substitute(entry, cfg, names).is_none().then(|| {
                let (covered, joined) = (covered.as_mut(), joined.as_mut());
                let (region, extra) = plan_region(src, d, entry, &cfg.lift, covered, joined);
                for e in extra {
                    d.add_function_seed(e, SeedKind::Call);
                    more.insert(e);
                }
                region
            });
            let whole = |r: &Region| !cfg.page_local || r.on_one_page(src, d);
            if !region.as_ref().is_none_or(whole) {
                continue;
            }
            units.push(Unit { entry, region });
            if units.len() % 64 == 0 {
                progress(units.len());
            }
        }
        todo = more.into_iter().collect();
    }
    progress(units.len());
    units.sort_unstable_by_key(|u| u.entry);
    units
}

/// The body used instead of the translated one.
fn substitute(entry: u64, cfg: &Config, names: &HashMap<u64, String>) -> Option<Function> {
    let name = names.get(&entry)?;
    if let Some(n) = builtin::native_heap(name).filter(|_| cfg.native_heap) {
        return Some(builtin::native_body(entry, n, cfg.lift.mem64));
    }
    let b = Builtin::by_name(name).filter(|_| cfg.builtins)?;
    Some(builtin::body(entry, b, cfg.lift.mem64))
}

/// How many IR instructions to keep between the first two times a function
/// is needed. It spares small modules, and all code translated at run time,
/// from being lifted twice, and takes less memory than large modules need
/// later anyway.
const KEPT: usize = 1 << 18;

/// What the functions are made from.
struct Module<'a> {
    src: &'a dyn CodeSource,
    d: &'a Discovery,
    cfg: &'a Config,
    names: &'a HashMap<u64, String>,
    tried: &'a HashMap<u64, (&'static str, Vec<u32>)>,
    units: Vec<Unit>,
    /// The functions by entry.
    index: IntMap<u64, u32>,
    stubs: Stubs,
    /// `Config::usual_targets` that are functions of this module.
    guesses: IntMap<u64, u64>,
    /// The callees that do not read the flags, and by function whether nobody
    /// reads those it returns with, once proved.
    flags: Option<(Arc<FlagFree>, Vec<bool>)>,
    /// Functions lifted already, and the size of all that were put here.
    kept: Vec<Mutex<Option<Box<Function>>>>,
    kept_size: AtomicUsize,
}

/// What others have to know of a function before it is optimized.
#[derive(Default)]
struct Summary {
    unsupported: Vec<(u64, String)>,
    flow: Option<Flow>,
    shape: Shape,
    calls: Box<[u32]>,
}

impl<'a> Module<'a> {
    fn new(
        src: &'a dyn CodeSource,
        d: &'a Discovery,
        cfg: &'a Config,
        names: &'a HashMap<u64, String>,
        tried: &'a HashMap<u64, (&'static str, Vec<u32>)>,
        units: Vec<Unit>,
    ) -> Module<'a> {
        let index: IntMap<u64, u32> = units.iter().zip(0..).map(|(u, i)| (u.entry, i)).collect();
        let usual = cfg.usual_targets.iter().filter(|_| cfg.guess_targets);
        let ours = |to: &u64| index.contains_key(to);
        let guesses = usual.filter(|(_, to)| ours(to)).copied().collect();
        Module {
            src,
            d,
            cfg,
            names,
            tried,
            kept: units.iter().map(|_| Mutex::new(None)).collect(),
            kept_size: AtomicUsize::new(0),
            units,
            index,
            guesses,
            stubs: Stubs::new(),
            flags: None,
        }
    }

    /// Has calls of import stubs go around those (see `through_stubs`).
    fn find_stubs(&mut self) {
        let one_block = |u: &&Unit| u.region.as_ref().is_none_or(|r| r.blocks.len() == 1);
        let candidates = self.units.iter().filter(one_block);
        let stubs = candidates.filter_map(|u| import_stub(&self.translated(u).0));
        self.stubs = stubs.collect();
    }

    /// The function as it is in the image, or our own.
    fn translated(&self, unit: &Unit) -> (Function, Vec<(u64, String)>) {
        let Some(region) = &unit.region else {
            let own = substitute(unit.entry, self.cfg, self.names);
            return (own.expect("a unit without a region has a body"), vec![]);
        };
        let (f, unsupported) = lift_planned(self.src, self.d, region, &self.cfg.lift);
        let f = match self.tried.get(&unit.entry) {
            Some((name, args)) => builtin::with_native_try(f, name, args.clone()),
            None => f,
        };
        (f, unsupported)
    }

    /// Function `i` before anything is known of the others.
    fn lifted(&self, i: usize) -> (Function, Vec<(u64, String)>) {
        let (mut f, unsupported) = self.translated(&self.units[i]);
        f.trapping_mem = self.cfg.trapping_mem();
        f.parallel = self.cfg.codegen.atomics;
        through_stubs(&mut f, &self.stubs);
        if self.cfg.guess_targets {
            inline::guess_targets(&mut f, |ret| self.guesses.get(&ret).copied());
        }
        // Condition reads name the flag operands they use once lowered
        // (`jp` after `sahf` reads only the flags `sahf` set).
        opt::lower_flags(&mut f);
        (f, unsupported)
    }

    fn summarize(&self, i: usize, reading_slots: &HashSet<u64>) -> Summary {
        let (mut f, unsupported) = self.lifted(i);
        let flow = || Flow::new(&f, &self.index, reading_slots);
        let summary = Summary {
            unsupported,
            flow: self.cfg.prove_flags_abi.then(flow),
            shape: Shape::of(&f),
            calls: self.calls(&f),
        };
        let size = summary.shape.size;
        if self.kept_size.fetch_add(size, Ordering::Relaxed) + size <= KEPT {
            f.shrink_to_fit();
            *self.kept[i].lock().unwrap() = Some(Box::new(f));
        }
        summary
    }

    /// Function `i` optimized, with nothing inlined.
    fn optimized(&self, i: usize) -> Function {
        let kept = self.kept[i].lock().unwrap().take();
        let mut f = kept.map_or_else(|| self.lifted(i).0, |f| *f);
        if let Some((callees, dead_at_ret)) = &self.flags {
            f.abi.flags_dead_at_ret = dead_at_ret[i];
            f.abi.flag_free_callees = FlagFreeCallees::Known(callees.clone());
        }
        opt::optimize(&mut f, self.cfg.opt_level);
        f
    }

    /// The functions of the module `f` calls, once for each call.
    fn calls(&self, f: &Function) -> Box<[u32]> {
        let callees = inline::direct_calls(f).filter_map(|c| self.index.get(&c.target).copied());
        callees.collect()
    }

    /// Takes over what `flow::prove` found.
    fn assume(&mut self, needing: Vec<bool>, dead_at_ret: Vec<bool>, reading_slots: HashSet<u64>) {
        let entries = || self.units.iter().map(|u| u.entry);
        let needing = entries().zip(needing);
        let callees = FlagFree {
            entries: entries().collect(),
            needing: needing
                .filter_map(|(entry, needs)| needs.then_some(entry))
                .collect(),
            reading_slots,
        };
        self.flags = Some((Arc::new(callees), dead_at_ret));
    }
}

/// How many times larger functions are before they are optimized, at most,
/// for nearly all of them. One that is not is found in step 7.
const SHRINKS: usize = 4;

/// What decides about inlining, of an optimized function.
struct Seen {
    shape: Shape,
    calls: Box<[u32]>,
    blocks: usize,
}

struct Finished {
    code: FunctionCode,
    /// With `Config::keep_ir`.
    ir: Option<Box<Function>>,
}

struct Inlining<'a> {
    module: &'a Module<'a>,
    enabled: bool,
    /// By function, before it is optimized: the functions it calls, and how
    /// many calls of it there are.
    calls: Vec<Box<[u32]>>,
    sites: Vec<u32>,
    /// The functions step 4 looks at.
    likely: Vec<bool>,
    /// The functions to inline.
    callees: Vec<OnceLock<Callee>>,
    /// Their IR while it is needed, and how many functions need it still,
    /// itself included.
    shelf: Vec<Mutex<Option<Arc<Function>>>>,
    needed_by: Vec<AtomicU32>,
    seen: Vec<OnceLock<Seen>>,
    profile: Profile,
    /// The callees of the profile, if they can be inlined.
    profiled: IntMap<u32, OnceLock<(Callee, Arc<Function>)>>,
}

impl<'a> Inlining<'a> {
    fn new(module: &'a Module<'a>, summaries: Vec<Summary>) -> Inlining<'a> {
        let cfg = module.cfg;
        let enabled = cfg.opt_level > 0 && cfg.inline;
        let n = summaries.len();
        let mut sites = vec![0; n];
        let mut needed_by = vec![1; n];
        let (mut calls, mut shapes) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (i, summary) in summaries.into_iter().enumerate() {
            let mut called = summary.calls.into_vec();
            called.iter().for_each(|&c| sites[c as usize] += 1);
            called.sort_unstable();
            called.dedup();
            called.retain(|&c| c as usize != i);
            called.iter().for_each(|&c| needed_by[c as usize] += 1);
            calls.push(called.into_boxed_slice());
            shapes.push(summary.shape);
        }
        let likely = |(mut shape, &sites): (Shape, &u32)| {
            shape.size /= SHRINKS;
            enabled && sites > 0 && shape.is_callee(sites)
        };
        let likely = shapes.into_iter().zip(&sites).map(likely).collect();
        let edges: &[(u64, u64)] = match enabled && cfg.mode() == Mode::X86 && !cfg.codegen.mem64 {
            true => &cfg.inline_profile,
            false => &[],
        };
        let most = if cfg.only.is_some() { usize::MAX } else { 512 };
        let profile = Profile::new(edges, most);
        let profiled = profile.callees().filter_map(|e| module.index.get(&e));
        Inlining {
            module,
            enabled,
            calls,
            sites,
            likely,
            callees: (0..n).map(|_| OnceLock::new()).collect(),
            shelf: (0..n).map(|_| Mutex::new(None)).collect(),
            needed_by: needed_by.into_iter().map(AtomicU32::new).collect(),
            seen: (0..n).map(|_| OnceLock::new()).collect(),
            profiled: profiled.map(|&i| (i, OnceLock::new())).collect(),
            profile,
        }
    }

    /// Function `i` with nothing inlined.
    fn optimized(&self, i: usize) -> Function {
        let f = self.module.optimized(i);
        self.seen[i].get_or_init(|| Seen {
            shape: Shape::of(&f),
            calls: self.module.calls(&f),
            blocks: f.blocks.len(),
        });
        f
    }

    /// Function `i` is not generated, but others are to know what it is like.
    fn see(&self, i: usize) {
        if self.seen[i].get().is_none() {
            self.optimized(i);
        }
    }

    /// The same, from the shelf if it is there.
    fn body(&self, i: usize) -> Arc<Function> {
        let shelved = self.shelf[i].lock().unwrap().clone();
        shelved.unwrap_or_else(|| Arc::new(self.optimized(i)))
    }

    /// Function `i` with its small callees inlined.
    fn with_callees(&self, i: usize) -> Arc<Function> {
        let f = self.body(i);
        let callee = |entry| {
            let g = *self.module.index.get(&entry)?;
            self.callees[g as usize].get().copied()
        };
        let (calls, _) = inline::choose(&f, inline::size(&f), callee);
        self.inlined(f, calls, |g| self.body(g))
    }

    fn inlined(
        &self,
        f: Arc<Function>,
        calls: Vec<(Call, usize)>,
        body: impl Fn(usize) -> Arc<Function>,
    ) -> Arc<Function> {
        if calls.is_empty() {
            return f;
        }
        let calls: Vec<_> = calls.into_iter().map(|(call, g)| (call, body(g))).collect();
        let mut f = match Arc::try_unwrap(f) {
            Ok(f) => inline::inline_into(Cow::Owned(f), &calls),
            Err(f) => inline::inline_into(Cow::Borrowed(&f), &calls),
        };
        opt::optimize(&mut f, self.module.cfg.opt_level);
        Arc::new(f)
    }

    /// Optimizes a likely callee, and shelves it if it is one. One that is
    /// not is finished here if nothing can be inlined into it.
    fn prepare(&self, i: usize, gen: &ModuleGen, scratch: &mut Scratch) -> Option<Finished> {
        let mut f = self.optimized(i);
        let shape = Shape::of(&f);
        if shape.is_callee(self.sites[i]) {
            self.callees[i].get_or_init(|| Callee::new(i, shape));
            f.shrink_to_fit();
            *self.shelf[i].lock().unwrap() = Some(Arc::new(f));
            return None;
        }
        let waits = self.calls[i].iter().any(|&c| self.likely[c as usize]);
        let profiled = self.profile.has_caller(f.entry);
        (!waits && !profiled).then(|| self.generate(Arc::new(f), gen, scratch))
    }

    fn profiled_callees(&self) -> Vec<usize> {
        self.profiled.keys().map(|&i| i as usize).collect()
    }

    fn prepare_profiled(&self, i: usize) {
        let f = self.with_callees(i);
        let shape = Shape::of(&f);
        if std::env::var("WHY").is_ok() {
            let ways: Vec<String> = f
                .blocks
                .iter()
                .filter(|b| {
                    !matches!(
                        b.term,
                        Term::Jump(_)
                            | Term::Branch { .. }
                            | Term::Call { .. }
                            | Term::Ret(_)
                            | Term::Fault { .. }
                            | Term::None
                    )
                })
                .map(|b| format!("{:?}", b.term).chars().take(14).collect())
                .collect();
            println!(
                "why {:x} size {} ok {} {}",
                f.entry,
                shape.size,
                shape.is_profiled_callee(),
                ways.join(" ")
            );
        }
        if shape.is_profiled_callee() {
            let callee = (Callee::new(i, shape), f);
            self.profiled[&(i as u32)].get_or_init(|| callee);
        }
    }

    fn finish(&self, i: usize, gen: &ModuleGen, scratch: &mut Scratch) -> Finished {
        let f = match self.profiled.get(&(i as u32)).and_then(OnceLock::get) {
            Some((_, f)) => f.clone(),
            None => self.with_callees(i),
        };
        let profiled = |i: u32| self.profiled.get(&i)?.get();
        let callee = |entry| Some(profiled(*self.module.index.get(&entry)?)?.0);
        let (calls, _) = self.profile.choose(&f, callee);
        if std::env::var("WHY").is_ok() {
            for c in inline::direct_calls(&f) {
                let took = calls.iter().any(|(k, _)| k.target == c.target);
                println!("call {:x} {:x} took {took}", f.entry, c.target);
            }
        }
        let body = |g: usize| profiled(g as u32).expect("it was chosen").1.clone();
        let f = self.inlined(f, calls, body);
        self.generate(f, gen, scratch)
    }

    fn generate(&self, f: Arc<Function>, gen: &ModuleGen, scratch: &mut Scratch) -> Finished {
        if self.module.cfg.keep_ir {
            let code = gen.function_code(Cow::Borrowed(&f), scratch);
            let ir = Some(Box::new(Arc::unwrap_or_clone(f)));
            return Finished { code, ir };
        }
        let code = match Arc::try_unwrap(f) {
            Ok(f) => gen.function_code(Cow::Owned(f), scratch),
            Err(f) => gen.function_code(Cow::Borrowed(&f), scratch),
        };
        Finished { code, ir: None }
    }

    /// Function `i` is finished: clears the shelf of what nobody else needs.
    fn release(&self, i: usize) {
        for &c in self.calls[i].iter().chain([&(i as u32)]) {
            if self.needed_by[c as usize].fetch_sub(1, Ordering::AcqRel) == 1 {
                *self.shelf[c as usize].lock().unwrap() = None;
            }
        }
    }

    /// Decides what to inline by the functions as they are now that all are
    /// optimized. Returns those for which that is not what was inlined.
    fn correct(&mut self) -> Vec<usize> {
        if !self.enabled {
            return vec![];
        }
        let seen = |s: &'_ OnceLock<Seen>| s.get().map(|s| (s.shape, s.calls.clone()));
        let seen: Vec<_> = self.seen.iter().filter_map(seen).collect();
        let mut sites = vec![0; seen.len()];
        for &c in seen.iter().flat_map(|(_, calls)| calls) {
            sites[c as usize] += 1;
        }
        let mut again = BTreeSet::new();
        let mut wrong = vec![false; seen.len()];
        for (i, &(shape, _)) in seen.iter().enumerate() {
            let callee = shape.is_callee(sites[i]).then(|| Callee::new(i, shape));
            wrong[i] = callee.is_some() != self.callees[i].get().is_some();
            self.callees[i] = callee.map_or_else(OnceLock::new, OnceLock::from);
        }
        for (i, (_, calls)) in seen.iter().enumerate() {
            if calls.iter().any(|&c| wrong[c as usize] && c as usize != i) {
                again.insert(i);
            }
        }
        for i in self.profiled_callees() {
            if again.contains(&i) {
                self.profiled.insert(i as u32, OnceLock::new());
                self.prepare_profiled(i);
                let callers = self.profile.callers(self.module.units[i].entry);
                let callers = callers.filter_map(|e| self.module.index.get(&e));
                again.extend(callers.map(|&c| c as usize));
            }
        }
        again.into_iter().collect()
    }
}
