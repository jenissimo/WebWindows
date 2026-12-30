//! One module of the functions of several images that a program spends most
//! of its time in.
//!
//! In their own modules, functions of different images reach each other
//! through the lookup; here they call each other directly. The images are not
//! analysed again. The module of each says where its functions start and what
//! holds of them ([`crate::abi::FACTS_SECTION`]), so only the code asked for has to
//! be decoded: every other function is a border.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{ensure, Result};

use crate::abi::facts;
use crate::discover::{CodeSource, Discovery};
use crate::ir::{CallAbi, FlagFree, Mode};
use crate::parallel::Threads;
use crate::pe::{Image, PeFile};
use crate::pipeline::{self, Known};
use crate::translate::{flag_reading_slots, image_meta, Config, PeProgress, Translation};

/// Functions up to this size (bytes of x86 code) come along with those that
/// call them, and so do those they call, up to this depth: the engine inlines
/// functions of up to 500 bytes of WebAssembly, but only within a module.
const SMALL: u64 = 128;
const DEPTH: usize = 2;
/// So do those that call nothing up to this many x86 instructions. In their
/// image's module they are mostly merged into their callers (`inline`), and
/// a list of what a program runs does not have them for that reason.
const LEAF: usize = 400;
/// Places that are followed before the functions they call, so that those of the
/// hottest come before colder places when not all fit.
const AT_ONCE: usize = 64;

/// An image at its place in memory, with the functions of its module.
pub struct HotImage {
    image: Image,
    names: Vec<(u64, String)>,
    reading_slots: HashSet<u64>,
    /// Entries with their `abi::facts`.
    functions: Vec<(u64, u8)>,
}

impl HotImage {
    /// `functions`: as the module of `pe` lists them.
    pub fn new(pe: &PeFile, functions: impl Iterator<Item = (u64, u8)>) -> Result<HotImage> {
        ensure!(pe.mode == Mode::X86, "only for 32-bit code");
        ensure!(!pe.is_wine_builtin(), "Wine's own code has another ABI");
        let image = pe.image()?;
        Ok(HotImage {
            names: pe.code_names(),
            reading_slots: flag_reading_slots(Some(&image_meta(pe))),
            functions: functions.filter(|&(va, _)| image.is_code(va)).collect(),
            image,
        })
    }
}

/// Images at different addresses as one source.
struct Images(Vec<Image>);

impl Images {
    fn of(&self, va: u64) -> Option<&Image> {
        self.0.iter().find(|i| i.contains(va))
    }
}

impl CodeSource for Images {
    fn bytes(&self, va: u64) -> &[u8] {
        self.of(va).map_or(&[], |i| i.bytes_from(va))
    }
    fn is_code(&self, va: u64) -> bool {
        self.of(va).is_some_and(|i| i.is_code(va))
    }
    fn is_readonly(&self, va: u64) -> bool {
        self.of(va).is_some_and(|i| CodeSource::is_readonly(i, va))
    }
}

/// Translates the functions around the places in `hottest`, addresses in the code
/// of `images` with the most important first, and the small ones that those call.
/// No more are added once they have `max_insts` x86 instructions together. An
/// entry inside of another function (`facts::INSIDE`) only gets a function of its
/// own when it is one of the places.
pub fn translate_hot_on(
    threads: &dyn Threads,
    images: Vec<HotImage>,
    hottest: &[u64],
    max_insts: usize,
    cfg: &Config,
    progress: Option<&mut PeProgress<'_>>,
) -> Result<Translation> {
    ensure!(
        cfg.mode() == Mode::X86 && !cfg.codegen.mem64 && !cfg.protected(),
        "only for 32-bit code in fast mode"
    );
    let mut cfg = cfg.clone();
    cfg.lift.abi = CallAbi::default();
    cfg.lift.define_all_flags = true;
    cfg.prove_flags_abi = true;
    (cfg.native_heap, cfg.native_strings) = (false, false);

    let places: HashSet<u64> = hottest.iter().copied().collect();
    let mut names = HashMap::new();
    let mut flags = FlagFree::default();
    let mut dead_at_ret = HashSet::new();
    let mut functions = vec![];
    let mut sources = vec![];
    for i in images {
        names.extend(i.names);
        flags.reading_slots.extend(i.reading_slots);
        for (va, known) in i.functions {
            flags.entries.insert(va);
            if known & facts::READS_FLAGS != 0 {
                flags.needing.insert(va);
            }
            if known & facts::RETURNS_NO_FLAGS != 0 {
                dead_at_ret.insert(va);
            }
            // Many are in their image's module that a program rarely goes on at.
            let inside = known & facts::INSIDE != 0;
            if !inside || places.contains(&va) {
                functions.push((va, inside));
            }
        }
        sources.push(i.image);
    }
    let src = Images(sources);
    let mut d = Discovery::bounded(cfg.lift.max_insts, &functions);
    choose(&src, &mut d, hottest, max_insts, &cfg.usual_targets);
    let known = Known {
        flags: Arc::new(flags),
        dead_at_ret,
    };
    pipeline::translate(
        threads,
        &src,
        &mut d,
        &cfg,
        None,
        Some(known),
        &names,
        &HashMap::new(),
        progress,
    )
}

/// Follows the code of the functions to translate.
fn choose(
    src: &Images,
    d: &mut Discovery,
    places: &[u64],
    max_insts: usize,
    usual_targets: &[(u64, u64)],
) {
    let around = |&va: &u64| {
        let image = src.of(va).filter(|i| i.is_code(va))?;
        d.function_around(va).filter(|&entry| image.contains(entry))
    };
    let places: Vec<u64> = places.iter().filter_map(around).collect();
    let mut usual = usual_targets.to_vec();
    let mut leaves = HashMap::new();
    for places in places.chunks(AT_ONCE) {
        let mut round = places.to_vec();
        for _ in 0..=DEPTH {
            d.explore_functions(src, &round, max_insts);
            let mut next = d.take_left_for();
            usual.retain(|&(ret, to)| {
                let taken = d.insts.contains(&ret);
                if taken {
                    next.insert(to);
                }
                !taken
            });
            let along = |&va: &u64| {
                let after = d.functions.first_from(va + 1);
                let small = after.is_some_and(|after| after - va <= SMALL);
                let mut leaf = || *leaves.entry(va).or_insert_with(|| d.is_leaf(src, va, LEAF));
                d.functions.contains(&va) && (small || leaf())
            };
            round = next.into_iter().filter(along).collect();
        }
    }
}

/// A function's byte in `abi::FACTS_SECTION`.
pub(crate) fn fact(reads_flags: bool, dead_at_ret: bool, inside: bool) -> u8 {
    let bit = |set: bool, bit: u8| if set { bit } else { 0 };
    bit(reads_flags, facts::READS_FLAGS)
        | bit(dead_at_ret, facts::RETURNS_NO_FLAGS)
        | bit(inside, facts::INSIDE)
}
