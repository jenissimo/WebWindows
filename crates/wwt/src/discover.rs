//! Layers 2 and 3 — Discover code and decode it.
//!
//! Recursive descent from a set of seeds (entry point, exports, TLS
//! callbacks, relocation targets, run-time profile) decodes reachable
//! instructions with `iced-x86`, records basic-block leaders and function
//! entries, and recovers jump tables behind indirect jumps.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};

use crate::addr::AddrSet;
use crate::hash::IntMap;
use crate::ir::Mode;
use crate::lift::branch_target;
use crate::pe::Image;

/// Where code bytes come from: a PE image on disk or a snapshot of guest
/// memory at run time.
pub trait CodeSource: Sync {
    /// Bytes starting at `va`, as many as are available.
    fn bytes(&self, va: u64) -> &[u8];
    /// Whether `va` is plausibly executable code.
    fn is_code(&self, va: u64) -> bool;
    fn table_hint(&self, _base: u64) -> Option<&[u8]> {
        None
    }
    fn read_u32(&self, va: u64) -> Option<u32> {
        let b = self.bytes(va);
        (b.len() >= 4).then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_u64(&self, va: u64) -> Option<u64> {
        let b = self.bytes(va);
        (b.len() >= 8).then(|| u64::from_le_bytes(b[..8].try_into().unwrap()))
    }
    /// Whether a value stored at `va` can be assumed to stay constant, so a
    /// jump table there can be trusted (read-only data or code).
    fn is_readonly(&self, va: u64) -> bool;
    /// The function holding `va` when the image describes its functions
    /// (x86-64 `.pdata`): [begin, end).
    fn function_range(&self, _va: u64) -> Option<(u64, u64)> {
        None
    }
}

impl CodeSource for Image {
    fn bytes(&self, va: u64) -> &[u8] {
        self.bytes_from(va)
    }
    fn is_code(&self, va: u64) -> bool {
        Image::is_code(self, va)
    }
    fn is_readonly(&self, va: u64) -> bool {
        self.section_of(va).is_some_and(|s| !s.is_writable())
    }
    fn function_range(&self, va: u64) -> Option<(u64, u64)> {
        Image::function_range(self, va)
    }
}

/// A flat region of memory with every byte treated as code, used for
/// snippets in tests and for run-time (fast mode) translation.
pub struct FlatCode {
    pub base: u64,
    pub bytes: Vec<u8>,
}

impl CodeSource for FlatCode {
    fn bytes(&self, va: u64) -> &[u8] {
        if va < self.base || (va - self.base) as usize >= self.bytes.len() {
            return &[];
        }
        &self.bytes[(va - self.base) as usize..]
    }
    fn is_code(&self, va: u64) -> bool {
        va >= self.base && ((va - self.base) as usize) < self.bytes.len()
    }
    fn is_readonly(&self, _va: u64) -> bool {
        true
    }
}

pub struct HintedCode<'a> {
    pub code: FlatCode,
    pub data: &'a [u8],
}

impl CodeSource for HintedCode<'_> {
    fn bytes(&self, va: u64) -> &[u8] {
        self.code.bytes(va)
    }
    fn is_code(&self, va: u64) -> bool {
        self.code.is_code(va)
    }
    fn is_readonly(&self, va: u64) -> bool {
        self.code.is_code(va)
    }
    fn table_hint(&self, base: u64) -> Option<&[u8]> {
        let mut records = self.data;
        for _ in 0..8 {
            let (header, tail) = records.split_at_checked(8)?;
            let address = u32::from_le_bytes(header[..4].try_into().ok()?);
            let len = u32::from_le_bytes(header[4..].try_into().ok()?) as usize;
            if len > 1024 {
                return None;
            }
            let (bytes, rest) = tail.split_at_checked(len)?;
            if base == u64::from(address) {
                return Some(bytes);
            }
            records = rest;
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct JumpTable {
    /// Address of the first table entry.
    pub base: u64,
    /// Targets in table order.
    pub targets: Vec<u64>,
    /// Bytes per entry: 4, or 8 for x86-64 tables of absolute addresses.
    /// The jump's table load reads entry `(load address - base) / size`.
    pub entry_size: u32,
    /// Whether the program may write it: then the jump checks that the entry
    /// it loaded is still the one read here.
    pub writable: bool,
}

impl JumpTable {
    /// Whether all of the table is on the 4 KB page numbered `page`.
    pub(crate) fn on_page(&self, page: u64) -> bool {
        let end = self.base + self.targets.len() as u64 * self.entry_size as u64;
        self.base >> 12 == page && end.saturating_sub(1) >> 12 == page
    }
}

#[derive(Debug, Default)]
pub struct Discovery {
    /// 32-bit or 64-bit code (selects the decoder).
    pub mode: Mode,
    /// The most instructions in a block (`LiftConfig::max_insts`), 0 for any
    /// number.
    pub max_insts: usize,
    /// Where instructions start. They are decoded again when needed (see
    /// `Reader`), which takes less time than finding them among so many.
    pub insts: AddrSet,
    /// Addresses where a basic block must start.
    pub leaders: AddrSet,
    /// Function entry points.
    pub functions: AddrSet,
    /// Jump tables keyed by the address of the indirect `jmp`.
    pub jump_tables: IntMap<u64, JumpTable>,
    /// Addresses where decoding failed.
    pub invalid: AddrSet,
    /// Where each seed came from, for reporting.
    pub seed_kinds: BTreeMap<u64, SeedKind>,
    /// Function entries translated elsewhere (fast mode): treated as
    /// functions but not decoded or translated again.
    pub external: BTreeSet<u64>,
    /// The code addresses found in the image's data and in instructions: all
    /// that a pointer may hold. `None` when they are not looked for.
    pub pointers: Option<AddrSet>,
    /// Data addresses the decoded code refers to (RIP-relative and absolute
    /// memory operands, `lea`): a table without a known bound ends where
    /// code refers to the next thing.
    pub data_refs: AddrSet,
    /// Leaders whose code was followed, and those of them where it ended in
    /// an indirect jump.
    explored: AddrSet,
    before_indirect: AddrSet,
    /// Targets of the calls followed.
    called: AddrSet,
    /// Set when only the code of some functions is wanted (see `bounded`).
    bounds: Option<Bounds>,
}

#[derive(Debug, Default)]
struct Bounds {
    /// Entries that the code around them may contain.
    inside: AddrSet,
    /// Functions that the code followed calls or jumps to.
    left_for: BTreeSet<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SeedKind {
    Entry,
    Export,
    TlsCallback,
    Relocation,
    DataScan,
    Profile,
    Call,
    /// x86-64 `.pdata` function table.
    Pdata,
}

pub fn decode_one(src: &dyn CodeSource, va: u64) -> Option<Instruction> {
    decode_one_in(src, va, Mode::X86)
}

pub fn decode_one_in(src: &dyn CodeSource, va: u64, mode: Mode) -> Option<Instruction> {
    Reader::new(src, mode).decode(va)
}

/// Decodes instructions of a source, most of them following one another.
struct Reader<'a> {
    src: &'a dyn CodeSource,
    mode: Mode,
    /// A decoder of the code from the first address to the second.
    current: Option<(u64, u64, Decoder<'a>)>,
}

impl<'a> Reader<'a> {
    fn new(src: &'a dyn CodeSource, mode: Mode) -> Reader<'a> {
        Reader {
            src,
            mode,
            current: None,
        }
    }

    fn decode(&mut self, va: u64) -> Option<Instruction> {
        let covers = |(start, end, _): &(u64, u64, Decoder)| (*start..*end).contains(&va);
        if !self.current.as_ref().is_some_and(covers) {
            let bytes = self.src.bytes(va);
            if bytes.is_empty() {
                return None;
            }
            let decoder = Decoder::with_ip(self.mode.bitness(), bytes, va, DecoderOptions::NONE);
            self.current = Some((va, va.saturating_add(bytes.len() as u64), decoder));
        }
        let (start, _, decoder) = self.current.as_mut()?;
        let at = (va - *start) as usize;
        if decoder.position() != at {
            decoder.set_position(at).ok()?;
        }
        decoder.set_ip(va);
        let i = decoder.decode();
        (i.code() != Code::INVALID).then_some(i)
    }
}

/// True for instructions after which execution does not fall through.
pub fn ends_block(i: &Instruction) -> bool {
    !matches!(i.flow_control(), FlowControl::Next)
}

/// Instructions that never return or fall through.
fn no_fallthrough(i: &Instruction) -> bool {
    match i.flow_control() {
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Return => {
            true
        }
        FlowControl::Exception => true,
        FlowControl::Interrupt => matches!(i.mnemonic(), Mnemonic::Int3 | Mnemonic::Hlt),
        _ => matches!(i.mnemonic(), Mnemonic::Ud2 | Mnemonic::Hlt),
    }
}

impl Discovery {
    pub fn new() -> Discovery {
        Discovery::default()
    }

    pub fn new_in(mode: Mode) -> Discovery {
        Discovery {
            mode,
            ..Discovery::default()
        }
    }

    /// For code whose functions are known: their entries, each with whether it
    /// is inside of another function. Only what `explore_functions` is asked
    /// for is followed, up to the next function.
    pub(crate) fn bounded(max_insts: usize, functions: &[(u64, bool)]) -> Discovery {
        let mut d = Discovery {
            max_insts,
            ..Discovery::default()
        };
        let mut bounds = Bounds::default();
        for &(va, inside) in functions {
            d.functions.insert(va);
            if inside {
                d.seed_kinds.insert(va, SeedKind::Profile);
                bounds.inside.insert(va);
            } else {
                d.leaders.insert(va);
            }
        }
        d.bounds = Some(bounds);
        d
    }

    /// The function that starts at `va`, or the one that it is probably part of,
    /// unless that has code in several places. Before anything is explored.
    pub(crate) fn function_around(&self, va: u64) -> Option<u64> {
        let known = self.functions.contains(&va).then_some(va);
        known.or_else(|| self.leaders.last_up_to(va))
    }

    /// Explores the code of the functions at `entries`, one after another
    /// until `max_insts` instructions are known.
    pub(crate) fn explore_functions(
        &mut self,
        src: &dyn CodeSource,
        entries: &[u64],
        max_insts: usize,
    ) {
        let mut reader = Reader::new(src, self.mode);
        for &entry in entries {
            if self.insts.len() >= max_insts {
                break;
            }
            if !self.explored.contains(&entry) {
                self.leaders.insert(entry);
                self.explore_work(&mut reader, VecDeque::from([entry]), &mut None);
            }
        }
    }

    /// The functions that the code explored since the last time calls or jumps to
    /// (`bounded`).
    pub(crate) fn take_left_for(&mut self) -> BTreeSet<u64> {
        let bounds = self.bounds.as_mut();
        bounds.map_or_else(BTreeSet::new, |b| std::mem::take(&mut b.left_for))
    }

    pub fn add_function_seed(&mut self, va: u64, kind: SeedKind) {
        self.functions.insert(va);
        self.leaders.insert(va);
        self.seed_kinds.entry(va).or_insert(kind);
    }

    /// Adds the functions `pointers` lead to and all those reach.
    ///
    /// Without relocations some only look like pointers (three letters and a
    /// zero, for one), and would add code that starts in the middle of an
    /// instruction. Those that lead to what looks like the start of a function
    /// come first, so that the others can be told from it.
    pub fn add_pointers(
        &mut self,
        src: &dyn CodeSource,
        pointers: BTreeSet<(u64, SeedKind)>,
        progress: &mut Option<&mut dyn FnMut(usize)>,
    ) {
        if let Some(known) = &mut self.pointers {
            pointers.iter().for_each(|(va, _)| _ = known.insert(*va));
        }
        // Known instructions are reached some other way.
        let (likely, others): (Vec<_>, Vec<_>) = pointers
            .into_iter()
            .filter(|(va, _)| !self.insts.contains(va))
            .partition(|&(va, _)| follows_code_end(src, va));
        let text = |va: u64| {
            let bytes = va.to_le_bytes();
            bytes[..3].iter().all(u8::is_ascii_alphanumeric) && va >> 24 == 0
        };
        let mut added = AddrSet::default();
        for (likely, pointers) in [(true, likely), (false, others)] {
            for (va, kind) in pointers {
                let doubtful = kind == SeedKind::DataScan
                    && (self.insts.contains(&va)
                        || self.inside_inst(src, va)
                        || !likely && text(va));
                if !doubtful {
                    self.add_function_seed(va, kind);
                    added.insert(va);
                }
            }
            self.explore_reporting(src, progress);
        }
        // Many of the pointers are entries of jump tables. Their cases are no
        // functions: each would hold a copy of the code after the switch.
        let mut wrong = AddrSet::default();
        for (jump, table) in &self.jump_tables {
            for case in table.targets.iter().filter(|case| *case > jump) {
                wrong.insert(*case);
            }
        }
        for va in added
            .iter()
            .filter(|va| self.seed_kinds[va] == SeedKind::DataScan)
        {
            if self.inside_inst(src, va) {
                wrong.insert(va);
            }
        }
        let is_function =
            |va: &u64| !wrong.contains(va) || !added.contains(va) || self.called.contains(va);
        let functions = std::mem::take(&mut self.functions);
        for va in functions.iter().filter(is_function) {
            self.functions.insert(va);
        }
        self.seed_kinds.retain(|va, _| is_function(va));
    }

    /// Frees what only lifting needs: the decoded code and what is known
    /// of its structure within functions.
    pub(crate) fn forget_code(&mut self) {
        self.insts = AddrSet::default();
        self.leaders = AddrSet::default();
        self.jump_tables = IntMap::default();
        self.data_refs = AddrSet::default();
        self.explored = AddrSet::default();
        self.before_indirect = AddrSet::default();
        self.called = AddrSet::default();
    }

    /// Explores everything reachable from the current functions and leaders.
    /// `region` restricts decoding to `[start, end)` when given.
    pub fn explore(&mut self, src: &dyn CodeSource) {
        self.explore_reporting(src, &mut None);
    }

    pub(crate) fn explore_reporting(
        &mut self,
        src: &dyn CodeSource,
        progress: &mut Option<&mut dyn FnMut(usize)>,
    ) {
        // Following known code again leads nowhere new, except to a table
        // that can be read, or read better, now that more is decoded.
        let work: VecDeque<u64> = self
            .leaders
            .iter()
            .filter(|a| !self.explored.contains(a) || self.before_indirect.contains(a))
            .collect();
        self.explore_work(&mut Reader::new(src, self.mode), work, progress);
    }

    fn explore_work(
        &mut self,
        reader: &mut Reader,
        mut work: VecDeque<u64>,
        progress: &mut Option<&mut dyn FnMut(usize)>,
    ) {
        let src = reader.src;
        // Indirect jumps whose table bound was not found when first seen.
        let mut deferred: Vec<(u64, Instruction)> = vec![];
        loop {
            self.explore_from(reader, &mut work, &mut deferred, progress);
            if deferred.is_empty() {
                break;
            }
            // With more code decoded, the range checks may be visible now.
            // Only when none of the waiting tables resolves are the rest read
            // without a bound (up to where entries stop being code): their
            // targets are guesses, and a wrong one decodes data as code.
            let pending = std::mem::take(&mut deferred);
            let mut found = false;
            for unbounded in [false, true] {
                for &(va, inst) in &pending {
                    if self.jump_tables.contains_key(&va) {
                        continue;
                    }
                    if let Some(jt) = self.jump_table(src, va, &inst, unbounded) {
                        for &t in &jt.targets {
                            self.lead(t, &mut work);
                        }
                        self.jump_tables.insert(va, jt);
                        found = true;
                    }
                }
                if found {
                    break;
                }
            }
            deferred = pending
                .into_iter()
                .filter(|(va, _)| !self.jump_tables.contains_key(va))
                .collect();
            if !found {
                // Anything left is not a table.
                break;
            }
        }
    }

    /// The instruction known to start at `va`.
    pub fn inst(&self, src: &dyn CodeSource, va: u64) -> Option<Instruction> {
        let known = self.insts.contains(&va);
        known.then(|| decode_one_in(src, va, self.mode)).flatten()
    }

    /// All known instructions, by address.
    pub fn iter<'a>(&'a self, src: &'a dyn CodeSource) -> impl Iterator<Item = Instruction> + 'a {
        let mut reader = Reader::new(src, self.mode);
        self.insts.iter().filter_map(move |va| reader.decode(va))
    }

    fn add_refs(&mut self, src: &dyn CodeSource, i: &Instruction) {
        for k in 0..i.op_count() {
            if let Some(pointers) = &mut self.pointers {
                let immediate = matches!(
                    i.op_kind(k),
                    OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
                );
                if immediate && src.is_code(i.immediate(k)) {
                    pointers.insert(i.immediate(k));
                }
            }
            // RIP-relative, or absolute (32-bit tables: `[table + i*4]`).
            if i.op_kind(k) == OpKind::Memory
                && (i.memory_base() == Register::None
                    || (matches!(i.memory_base(), Register::RIP | Register::EIP)
                        && i.memory_index() == Register::None))
            {
                self.data_refs.insert(i.memory_displacement64());
            }
        }
    }
    fn jump_table(
        &self,
        src: &dyn CodeSource,
        va: u64,
        inst: &Instruction,
        unbounded: bool,
    ) -> Option<JumpTable> {
        match self.mode {
            Mode::X86 => find_jump_table(self, src, va, inst, unbounded),
            Mode::X64 => find_jump_table64(self, src, va, inst, unbounded),
        }
    }

    /// Makes `t` a leader. All leaders are in `work` or were taken from it:
    /// a new one goes there.
    fn lead(&mut self, t: u64, work: &mut VecDeque<u64>) {
        if self.leaders.insert(t) {
            work.push_back(t);
        } else if let Some(bounds) = &mut self.bounds {
            if self.functions.contains(&t) {
                bounds.left_for.insert(t);
            }
        }
    }

    fn explore_from(
        &mut self,
        reader: &mut Reader,
        work: &mut VecDeque<u64>,
        deferred: &mut Vec<(u64, Instruction)>,
        progress: &mut Option<&mut dyn FnMut(usize)>,
    ) {
        while let Some(start) = work.pop_front() {
            if self.external.contains(&start) {
                continue;
            }
            self.explored.insert(start);
            let Some(inst) = self.follow(reader, start, work, progress) else {
                continue;
            };
            let next = inst.next_ip();
            match inst.flow_control() {
                FlowControl::ConditionalBranch => {
                    if let Some(t) = branch_target(&inst, 0) {
                        self.lead(t, work);
                    }
                    self.lead(next, work);
                }
                FlowControl::UnconditionalBranch => {
                    if let Some(t) = branch_target(&inst, 0) {
                        self.lead(t, work);
                    }
                }
                FlowControl::Call => {
                    let target = branch_target(&inst, 0);
                    if let Some((bounds, t)) = self.bounds.as_mut().zip(target) {
                        bounds.left_for.insert(t);
                    } else if let Some(t) = target {
                        // `call $+5` is a get-PC idiom, not a call.
                        if t != next && self.called.insert(t) {
                            self.functions.insert(t);
                            self.seed_kinds.entry(t).or_insert(SeedKind::Call);
                        }
                        self.lead(t, work);
                    }
                    self.lead(next, work);
                }
                FlowControl::IndirectCall => self.lead(next, work),
                FlowControl::IndirectBranch => {
                    self.before_indirect.insert(start);
                    // A table whose range check is not decoded yet (its
                    // dispatch block reached first through a branch)
                    // waits; see `explore_reporting`.
                    match self.jump_table(reader.src, inst.ip(), &inst, false) {
                        Some(jt) => {
                            for &t in &jt.targets {
                                self.lead(t, work);
                            }
                            self.jump_tables.insert(inst.ip(), jt);
                        }
                        None => deferred.push((inst.ip(), inst)),
                    }
                }
                FlowControl::Return => {}
                _ => {
                    if !no_fallthrough(&inst) {
                        self.lead(next, work);
                    }
                }
            }
        }
    }

    /// Decodes from `start` to the next control-flow instruction, which it
    /// returns, unless a leader or something other than code comes first. A
    /// run that is too long for one block gets a leader where the next starts.
    fn follow(
        &mut self,
        reader: &mut Reader,
        start: u64,
        work: &mut VecDeque<u64>,
        progress: &mut Option<&mut dyn FnMut(usize)>,
    ) -> Option<Instruction> {
        let mut va = start;
        for followed in 1.. {
            let code = reader.src.is_code(va);
            let Some(inst) = code.then(|| reader.decode(va)).flatten() else {
                self.invalid.insert(va);
                return None;
            };
            if self.insts.insert(va) {
                self.add_refs(reader.src, &inst);
                if let Some(report) = progress {
                    let decoded = self.insts.len();
                    if decoded % 4096 == 0 {
                        report(decoded);
                    }
                }
            }
            if inst.flow_control() != FlowControl::Next {
                return Some(inst);
            }
            va = inst.next_ip();
            if followed == self.max_insts {
                self.lead(va, work);
            }
            if let Some(bounds) = &self.bounds {
                if bounds.inside.contains(&va) {
                    self.lead(va, work);
                }
            }
            if self.leaders.contains(&va) {
                return None;
            }
        }
        None
    }

    /// Instructions of the basic block starting at `start`, ending at a
    /// control-flow instruction, a leader or undecodable bytes.
    pub fn block<'a>(&'a self, src: &'a dyn CodeSource, start: u64) -> Block<'a> {
        Block {
            disc: self,
            reader: Reader::new(src, self.mode),
            start,
            at: Some(start),
            fall: None,
        }
    }
    /// Whether `va` falls inside (not at the start of) a decoded instruction.
    fn inside_inst(&self, src: &dyn CodeSource, va: u64) -> bool {
        (1..15u64).any(|back| {
            va.checked_sub(back)
                .and_then(|a| self.inst(src, a))
                .is_some_and(|i| i.next_ip() > va)
        })
    }

    /// Finds the instruction that ends just before `va` in linear order.
    fn prev_inst(&self, src: &dyn CodeSource, va: u64) -> Option<Instruction> {
        // Several decodings can end at `va` when code was also decoded from
        // a wrong address (the tail bytes of a real instruction read as
        // another one). The real one has the longest run of instructions
        // before it.
        let mut best: Option<(usize, Instruction)> = None;
        for c in self.prev_candidates(src, va) {
            let mut depth = 0;
            let mut at = c.ip();
            while depth < 8 {
                match self.prev_candidates(src, at).next() {
                    Some(p) => {
                        at = p.ip();
                        depth += 1;
                    }
                    None => break,
                }
            }
            if best.as_ref().is_none_or(|(d, _)| depth > *d) {
                best = Some((depth, c));
            }
        }
        best.map(|(_, i)| i)
    }

    fn prev_candidates<'a>(
        &'a self,
        src: &'a dyn CodeSource,
        va: u64,
    ) -> impl Iterator<Item = Instruction> + 'a {
        (1..=15u64).filter_map(move |back| {
            let a = va.checked_sub(back)?;
            self.inst(src, a).filter(|i| i.next_ip() == va)
        })
    }
}

/// The instructions of a basic block, see [`Discovery::block`].
pub struct Block<'a> {
    disc: &'a Discovery,
    reader: Reader<'a>,
    start: u64,
    at: Option<u64>,
    /// After the last instruction: where execution goes on when the block ran
    /// into a leader or its last instruction can fall through.
    pub fall: Option<u64>,
}

impl Iterator for Block<'_> {
    type Item = Instruction;

    fn next(&mut self) -> Option<Instruction> {
        let va = self.at.take()?;
        let known = self.disc.insts.contains(&va);
        let Some(inst) = known.then(|| self.reader.decode(va)).flatten() else {
            // Falling through into bytes that were not decoded (outside
            // the region): leave the function there; decoding is retried
            // when execution actually reaches them.
            self.fall = (va != self.start).then_some(va);
            return None;
        };
        let next = inst.next_ip();
        if ends_block(&inst) {
            self.fall = (!no_fallthrough(&inst)).then_some(next);
        } else if self.disc.leaders.contains(&next) {
            self.fall = Some(next);
        } else {
            self.at = Some(next);
        }
        Some(inst)
    }
}

// ---- Jump tables ---------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Sym {
    Const(u32),
    Reg(Register),
    Add(Box<Sym>, Box<Sym>),
    Mul(Box<Sym>, u32),
    Load(Box<Sym>),
    Unknown,
}

impl Sym {
    fn add(a: Sym, b: Sym) -> Sym {
        match (a, b) {
            (Sym::Const(x), Sym::Const(y)) => Sym::Const(x.wrapping_add(y)),
            (Sym::Unknown, _) | (_, Sym::Unknown) => Sym::Unknown,
            (a, b) => Sym::Add(Box::new(a), Box::new(b)),
        }
    }
    /// Splits `const + rest`.
    fn split_const(&self) -> (u32, Vec<Sym>) {
        match self {
            Sym::Const(c) => (*c, vec![]),
            Sym::Add(a, b) => {
                let (ca, mut ra) = a.split_const();
                let (cb, rb) = b.split_const();
                ra.extend(rb);
                (ca.wrapping_add(cb), ra)
            }
            other => (0, vec![other.clone()]),
        }
    }
}

/// Symbolic value of `reg` just before instruction `idx` of `insts`.
fn sym_reg(insts: &[Instruction], idx: usize, reg: Register, depth: u32) -> Sym {
    if depth > 8 {
        return Sym::Unknown;
    }
    let reg = reg.full_register32();
    for j in (0..idx).rev() {
        let i = &insts[j];
        if i.op_count() == 0 || i.op0_kind() != OpKind::Register {
            continue;
        }
        if i.op0_register().full_register32() != reg {
            // Instructions that write registers implicitly would break the
            // slice; they rarely appear between a table load and its jump.
            continue;
        }
        if i.op0_register().size() != 4 {
            return Sym::Unknown;
        }
        let src = |n: u32| sym_operand(insts, j, i, n, depth + 1);
        return match i.mnemonic() {
            Mnemonic::Mov => src(1),
            Mnemonic::Lea => sym_mem_addr(insts, j, i, depth + 1),
            Mnemonic::Add => Sym::add(src(0), src(1)),
            Mnemonic::Shl | Mnemonic::Sal => match i.op1_kind() {
                OpKind::Immediate8 => {
                    let s = i.immediate8() as u32 & 31;
                    Sym::Mul(Box::new(src(0)), 1 << s)
                }
                _ => Sym::Unknown,
            },
            Mnemonic::Imul if i.op_count() == 3 => match src(1) {
                Sym::Unknown => Sym::Unknown,
                s => Sym::Mul(Box::new(s), i.immediate32()),
            },
            Mnemonic::Movzx => Sym::Unknown,
            _ => Sym::Unknown,
        };
    }
    Sym::Reg(reg)
}

fn sym_mem_addr(insts: &[Instruction], idx: usize, i: &Instruction, depth: u32) -> Sym {
    if i.memory_segment() == Register::FS || i.memory_segment() == Register::GS {
        return Sym::Unknown;
    }
    let mut s = Sym::Const(i.memory_displacement32());
    if i.memory_base() != Register::None {
        s = Sym::add(s, sym_reg(insts, idx, i.memory_base(), depth));
    }
    if i.memory_index() != Register::None {
        let ix = sym_reg(insts, idx, i.memory_index(), depth);
        let sc = i.memory_index_scale();
        s = Sym::add(
            s,
            if sc == 1 {
                ix
            } else {
                Sym::Mul(Box::new(ix), sc)
            },
        );
    }
    s
}

fn sym_operand(insts: &[Instruction], idx: usize, i: &Instruction, n: u32, depth: u32) -> Sym {
    match i.op_kind(n) {
        OpKind::Register => sym_reg(insts, idx, i.op_register(n), depth),
        OpKind::Immediate32 | OpKind::Immediate8to32 => Sym::Const(i.immediate(n) as u32),
        OpKind::Memory => {
            if i.memory_size().size() != 4 {
                return Sym::Unknown;
            }
            Sym::Load(Box::new(sym_mem_addr(insts, idx, i, depth)))
        }
        _ => Sym::Unknown,
    }
}

/// Recognizes `jmp [table + index*4]` (directly or through a register
/// loaded in the same block) and reads the table's entries.
fn find_jump_table(
    d: &Discovery,
    src: &dyn CodeSource,
    jmp_va: u64,
    jmp: &Instruction,
    unbounded: bool,
) -> Option<JumpTable> {
    // Collect the block's instructions leading up to the jump, walking back
    // through fall-through predecessors.
    let mut insts = vec![*jmp];
    let mut va = jmp_va;
    while insts.len() < 12 {
        let Some(p) = d.prev_inst(src, va) else { break };
        if matches!(
            p.flow_control(),
            FlowControl::UnconditionalBranch | FlowControl::Return | FlowControl::IndirectBranch
        ) {
            break;
        }
        insts.push(p);
        va = p.ip();
    }
    insts.reverse();
    let jidx = insts.len() - 1;
    let target = sym_operand(&insts, jidx, jmp, 0, 0);
    let Sym::Load(addr) = target else {
        return None;
    };
    let (base, rest) = addr.split_const();
    // Expect exactly one scaled index term with scale 4.
    if rest.len() != 1 || !matches!(&rest[0], Sym::Mul(_, 4)) {
        return None;
    }
    let base = base as u64;
    let writable = !src.is_readonly(base) && !src.is_code(base);
    let index = match &rest[0] {
        Sym::Mul(r, 4) => match **r {
            Sym::Reg(r) => Some(r),
            _ => None,
        },
        _ => None,
    };
    let bound = find_bound(&insts).or_else(|| guard_bound(d, src, &insts, jidx, index?));
    if bound.is_none() && (!unbounded || writable) {
        return None;
    }
    if writable {
        if let Some(hint) = src.table_hint(base) {
            let count = bound? as usize;
            if count == 0
                || count > hint.len() / 4
                || insts[..jidx].last().is_some_and(|guard| {
                    guard.flow_control() == FlowControl::ConditionalBranch
                        && !src.is_code(guard.near_branch_target())
                })
            {
                return None;
            }
            let mut distinct = BTreeSet::new();
            let mut targets = Vec::with_capacity(count);
            for chunk in hint[..count * 4].chunks_exact(4) {
                let t = u64::from(u32::from_le_bytes(chunk.try_into().ok()?));
                distinct.insert(t);
                if !src.is_code(t) || distinct.len() > 64 {
                    return None;
                }
                targets.push(t);
            }
            return Some(JumpTable {
                base,
                targets,
                entry_size: 4,
                writable: true,
            });
        }
    }
    let extent = if bound.is_none() {
        function_extent(d, src, jmp_va)
    } else {
        None
    };
    let limit = bound.unwrap_or(1024).min(4096) as u64;
    let mut targets = vec![];
    let jmp_section_code = src.is_code(jmp_va);
    for k in 0..limit {
        let Some(t) = src.read_u32(base + k * 4) else {
            break;
        };
        let t = t as u64;
        if !src.is_code(t) || !jmp_section_code {
            break;
        }
        // Without a known bound, stop where another table or code starts,
        // or at a target outside the jump's function.
        if bound.is_none()
            && ((k > 0
                && (base + k * 4 == t
                    || d.functions.contains(&(base + k * 4))
                    || d.data_refs.contains(&(base + k * 4))))
                || extent.is_some_and(|(lo, hi)| t < lo || t >= hi))
        {
            break;
        }
        targets.push(t);
    }
    if targets.is_empty() {
        return None;
    }
    Some(JumpTable {
        base,
        targets,
        entry_size: 4,
        writable,
    })
}

/// The instructions of the block before `jmp_va` (walking back through
/// fall-through predecessors), ending with the jump.
fn block_before(
    d: &Discovery,
    src: &dyn CodeSource,
    jmp_va: u64,
    jmp: &Instruction,
) -> Vec<Instruction> {
    let mut insts = vec![*jmp];
    let mut va = jmp_va;
    while insts.len() < 12 {
        let Some(p) = d.prev_inst(src, va) else { break };
        if matches!(
            p.flow_control(),
            FlowControl::UnconditionalBranch | FlowControl::Return | FlowControl::IndirectBranch
        ) {
            break;
        }
        insts.push(p);
        va = p.ip();
    }
    insts.reverse();
    insts
}

/// The last instruction before `idx` whose first operand is register `r`
/// (any size), and its index.
fn last_write(insts: &[Instruction], idx: usize, r: Register) -> Option<(usize, Instruction)> {
    let full = r.full_register();
    (0..idx).rev().find_map(|j| {
        let i = &insts[j];
        (i.op_count() > 0
            && i.op0_kind() == OpKind::Register
            && i.op0_register().full_register() == full)
            .then_some((j, *i))
    })
}

/// A constant address loaded into `r` before `idx` (`lea r, [rip+X]` or
/// `mov r, imm`).
fn const_reg(insts: &[Instruction], idx: usize, r: Register) -> Option<u64> {
    let (_, i) = last_write(insts, idx, r)?;
    match i.mnemonic() {
        Mnemonic::Lea if i.memory_index() == Register::None => match i.memory_base() {
            Register::RIP | Register::None => Some(i.memory_displacement64()),
            _ => None,
        },
        Mnemonic::Mov if matches!(i.op1_kind(), OpKind::Immediate64 | OpKind::Immediate32to64) => {
            Some(i.immediate(1))
        }
        _ => None,
    }
}

/// x86-64 jump tables:
/// * `jmp [table + index*8]`: absolute 8-byte entries;
/// * `lea b, [rip+X]; mov e, [b + index*4 + D]; add r, b; jmp r`: 4-byte
///   entries relative to X, the image base for MSVC (D is the table's RVA)
///   and the table itself for GCC and Clang (`movsxd`, D = 0).
fn find_jump_table64(
    d: &Discovery,
    src: &dyn CodeSource,
    jmp_va: u64,
    jmp: &Instruction,
    unbounded: bool,
) -> Option<JumpTable> {
    let insts = block_before(d, src, jmp_va, jmp);
    let jidx = insts.len() - 1;
    if !src.is_code(jmp_va) {
        return None;
    }
    // The table's bound, from a check of `index` before instruction `at`.
    // With none, the entries end where a target leaves the jump's own
    // function: reading on would take the next table's entries, relative to
    // another base, as code addresses.
    let bounds = |index: Register, at: usize| {
        let bound = find_bound(&insts).or_else(|| guard_bound(d, src, &insts, at, index));
        if bound.is_none() && !unbounded {
            return None;
        }
        let range = if bound.is_none() {
            function_extent(d, src, jmp_va)
        } else {
            None
        };
        Some((bound, range))
    };
    let in_range = |t: u64, bound: Option<u32>, range: Option<(u64, u64)>| {
        range.is_none_or(|(lo, hi)| t >= lo && t < hi)
            && (bound.is_some() || !d.inside_inst(src, t))
    };
    let mut targets = vec![];
    if jmp.op0_kind() == OpKind::Memory {
        if jmp.memory_base() != Register::None
            || jmp.memory_index() == Register::None
            || jmp.memory_index_scale() != 8
        {
            return None;
        }
        let (bound, range) = bounds(jmp.memory_index(), jidx)?;
        let limit = bound.unwrap_or(1024).min(4096) as u64;
        let base = jmp.memory_displacement64();
        if !src.is_readonly(base) && !src.is_code(base) {
            return None;
        }
        for k in 0..limit {
            let Some(t) = src.read_u64(base + k * 8) else {
                break;
            };
            if !src.is_code(t) || !in_range(t, bound, range) {
                break;
            }
            if bound.is_none()
                && k > 0
                && (d.functions.contains(&(base + k * 8)) || d.data_refs.contains(&(base + k * 8)))
            {
                break;
            }
            targets.push(t);
        }
        return (!targets.is_empty()).then_some(JumpTable {
            base,
            targets,
            entry_size: 8,
            writable: false,
        });
    }
    if jmp.op0_kind() != OpKind::Register {
        return None;
    }
    // add r, b (either order)
    let (aidx, add) = last_write(&insts, jidx, jmp.op0_register())?;
    if add.mnemonic() != Mnemonic::Add || add.op1_kind() != OpKind::Register {
        return None;
    }
    let (r1, r2) = (add.op0_register(), add.op1_register());
    // The load of one operand from [b + index*4 + D].
    for (loaded, other) in [(r1, r2), (r2, r1)] {
        let Some((lidx, load)) = last_write(&insts, aidx, loaded) else {
            continue;
        };
        if !matches!(load.mnemonic(), Mnemonic::Mov | Mnemonic::Movsxd)
            || load.op1_kind() != OpKind::Memory
            || load.memory_size().size() != 4
            || load.memory_index() == Register::None
            || load.memory_index_scale() != 4
        {
            continue;
        }
        let b = load.memory_base();
        if b == Register::None || b.full_register() != other.full_register() {
            continue;
        }
        let Some(x) = const_reg(&insts, lidx, b) else {
            continue;
        };
        let base = x.wrapping_add(load.memory_displacement64());
        if !src.is_readonly(base) && !src.is_code(base) {
            return None;
        }
        let (bound, range) = bounds(load.memory_index(), lidx)?;
        let limit = bound.unwrap_or(1024).min(4096) as u64;
        for k in 0..limit {
            let Some(e) = src.read_u32(base + k * 4) else {
                break;
            };
            // GCC's entries are signed offsets from the table.
            let t = x.wrapping_add(e as i32 as i64 as u64);
            if !src.is_code(t) || !in_range(t, bound, range) {
                break;
            }
            if bound.is_none()
                && k > 0
                && (d.functions.contains(&(base + k * 4)) || d.data_refs.contains(&(base + k * 4)))
            {
                break;
            }
            targets.push(t);
        }
        return (!targets.is_empty()).then_some(JumpTable {
            base,
            targets,
            entry_size: 4,
            writable: false,
        });
    }
    None
}

/// Looks for `cmp x, imm` followed by `ja`/`jae` guarding the jump.
fn find_bound(insts: &[Instruction]) -> Option<u32> {
    for w in insts.windows(2).rev() {
        let (c, j) = (&w[0], &w[1]);
        if c.mnemonic() == Mnemonic::Cmp && is_immediate(c.op1_kind()) {
            // The compare's own width: `cmp ax, 0x35` bounds a table indexed
            // by a zero-extended 16-bit value.
            let imm = c.immediate(1) as u32;
            return match j.condition_code() {
                ConditionCode::a => imm.checked_add(1),
                ConditionCode::ae => Some(imm),
                _ => None,
            };
        }
    }
    None
}

/// The extent of the function holding `va`: its `.pdata` range when the
/// image has one, otherwise from the closest known function entry at or
/// before `va` to the next one.
fn function_extent(d: &Discovery, src: &dyn CodeSource, va: u64) -> Option<(u64, u64)> {
    src.function_range(va).or_else(|| {
        let lo = d.functions.last_up_to(va)?;
        let hi = d.functions.first_from(va + 1).unwrap_or(u64::MAX);
        Some((lo, hi))
    })
}

/// The bound of a table whose dispatch block (`insts`) is reached by a
/// branch rather than by falling through from its range check (`cmp i, N;
/// jbe block` elsewhere, typically a little earlier): looks back up to 64
/// instructions for that guard. It counts only when it checks `index`, the
/// register the table load at `insts[at]` uses, and nothing in the block
/// changes that register first (a call clobbers the volatile ones), other
/// than extending it in place (`mov eax, eax`).
fn guard_bound(
    d: &Discovery,
    src: &dyn CodeSource,
    insts: &[Instruction],
    at: usize,
    index: Register,
) -> Option<u32> {
    let full = index.full_register();
    let volatile = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::EAX,
        Register::ECX,
        Register::EDX,
    ];
    for i in &insts[..at] {
        if i.flow_control() == FlowControl::Call && volatile.contains(&full) {
            return None;
        }
        let writes = i.op_count() > 0
            && i.op0_kind() == OpKind::Register
            && i.op0_register().full_register() == full
            && !matches!(i.mnemonic(), Mnemonic::Cmp | Mnemonic::Test);
        let extends = matches!(
            i.mnemonic(),
            Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsxd
        ) && i.op1_kind() == OpKind::Register
            && i.op1_register().full_register() == full;
        if writes && !extends {
            return None;
        }
    }
    let block = insts[0].ip();
    let mut va = block;
    for _ in 0..64 {
        let j = d.prev_inst(src, va)?;
        va = j.ip();
        if j.flow_control() != FlowControl::ConditionalBranch || j.near_branch_target() != block {
            continue;
        }
        let c = d.prev_inst(src, va)?;
        if c.mnemonic() != Mnemonic::Cmp
            || c.op0_kind() != OpKind::Register
            || c.op0_register().full_register() != full
            || !is_immediate(c.op1_kind())
        {
            return None;
        }
        let imm = c.immediate(1) as u32;
        return match j.condition_code() {
            ConditionCode::be => imm.checked_add(1),
            ConditionCode::b => Some(imm),
            _ => None,
        };
    }
    None
}

fn is_immediate(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate8to16
            | OpKind::Immediate32
            | OpKind::Immediate8to32
            | OpKind::Immediate32to64
            | OpKind::Immediate8to64
    )
}

/// Scans a data range for 32-bit values that point at valid instruction
/// starts in code, returning plausible code pointers (vtables, callback
/// tables). Each candidate is confirmed by decoding a few instructions.
pub fn scan_data_for_code_pointers(src: &dyn CodeSource, start: u64, end: u64) -> Vec<u64> {
    scan_data_for_code_pointers_in(src, start, end, Mode::X86)
}

/// [`scan_data_for_code_pointers`] for `mode`: x86-64 pointers are 8-byte
/// values at 8-byte alignment.
pub fn scan_data_for_code_pointers_in(
    src: &dyn CodeSource,
    start: u64,
    end: u64,
    mode: Mode,
) -> Vec<u64> {
    let mut out = vec![];
    if mode == Mode::X64 {
        let mut va = (start + 7) & !7;
        while va + 8 <= end {
            if let Some(v) = src.read_u64(va) {
                if src.is_code(v) && plausible_function_start(src, v, mode) {
                    out.push(v);
                }
            }
            va += 8;
        }
        out.sort_unstable();
        out.dedup();
        return out;
    }
    let mut va = start;
    while va + 4 <= end {
        if let Some(v) = src.read_u32(va) {
            let v = v as u64;
            if src.is_code(v) && plausible_function_start(src, v, mode) {
                out.push(v);
            }
        }
        va += 4;
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Whether the code before `va` ends there: a jump or return, perhaps with
/// padding.
fn follows_code_end(src: &dyn CodeSource, va: u64) -> bool {
    let before = src.bytes(va.wrapping_sub(6)).get(..6);
    before.is_none_or(|b| {
        matches!(
            b,
            [.., 0xc3 | 0xcc | 0x90]
                | [.., 0xc2, _, _]
                | [_, 0xe9, ..]
                | [.., 0xeb, _]
                | [0xff, 0x25, ..]
                // mov eax, eax; mov edi, edi; lea eax, [eax]; lea ecx, [ecx]
                | [.., 0x8b, 0xc0 | 0xff]
                | [.., 0x8d, 0x40 | 0x49, 0]
        )
    })
}

/// Whether a pointer to `va` may be one to a function. Code sections also
/// hold data (jump tables, Delphi's class data), which has pointers too.
pub(crate) fn plausible_function_start(src: &dyn CodeSource, va: u64, mode: Mode) -> bool {
    let points_to_code = |at: u64| src.read_u32(at).is_some_and(|v| src.is_code(v as u64));
    if mode == Mode::X86
        && points_to_code(va)
        && (points_to_code(va + 4) || points_to_code(va.wrapping_sub(4)))
    {
        return false;
    }
    let mut a = va;
    for _ in 0..4 {
        let Some(i) = decode_one_in(src, a, mode) else {
            return false;
        };
        if matches!(
            i.mnemonic(),
            Mnemonic::Int3 | Mnemonic::Hlt | Mnemonic::In | Mnemonic::Out
        ) || i.is_privileged()
        {
            return false;
        }
        // Real code rarely starts with these patterns that zero bytes decode to.
        if i.code() == Code::Add_rm8_r8 && i.op0_kind() == OpKind::Memory {
            return false;
        }
        if ends_block(&i) {
            return true;
        }
        a = i.next_ip();
    }
    true
}

pub fn is_conditional(i: &Instruction) -> bool {
    i.flow_control() == FlowControl::ConditionalBranch
}
