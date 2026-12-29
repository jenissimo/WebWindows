//! The contract between translated code, the runtime kernel and the host:
//! the per-thread CPU state layout, flag-state encoding and fault codes.
//!
//! Everything here is shared with the JavaScript runtime, which reads the
//! values from [`abi_json`] instead of hard-coding them.

use serde::Serialize;

/// Byte offsets inside the per-thread CPU state struct. The struct lives in
/// the native region of the shared memory; translated functions receive its
/// address as their only parameter.
pub mod cpu {
    /// The eight general registers in x86 encoding order
    /// (eax, ecx, edx, ebx, esp, ebp, esi, edi), 4 bytes each.
    pub const GPR: u32 = 0;
    pub const EIP: u32 = 32;
    /// Lazy flag state: kind, result and operands (see [`super::flags`]).
    pub const FK: u32 = 36;
    pub const FR: u32 = 40;
    pub const FA: u32 = 44;
    pub const FB: u32 = 48;
    pub const FC: u32 = 52;
    /// Direction flag as 0 or 1.
    pub const DF: u32 = 56;
    /// System eflags bits (IF, TF, AC, ID...) that are not tracked lazily.
    pub const EFLAGS_SYS: u32 = 60;
    pub const FS_BASE: u32 = 64;
    pub const GS_BASE: u32 = 68;
    /// Segment selectors es, cs, ss, ds, fs, gs as u16.
    pub const SEG_SEL: u32 = 72;
    /// x87: top-of-stack index (0..7), control word, status word (without
    /// top), tag word.
    pub const FPU_TOP: u32 = 84;
    pub const FPU_CW: u32 = 88;
    pub const FPU_SW: u32 = 90;
    pub const FPU_TAG: u32 = 92;
    /// x87 physical registers st0..st7 stored as f64.
    pub const FPU_ST: u32 = 96;
    /// MMX registers mm0..mm7 (i64).
    pub const MMX: u32 = 160;
    /// SSE registers xmm0..xmm7 (16 bytes each).
    pub const XMM: u32 = 224;
    pub const MXCSR: u32 = 352;
    /// Information about the last fault raised by translated code.
    pub const FAULT_CODE: u32 = 356;
    pub const FAULT_ADDR: u32 = 360;
    /// Set by translated code that re-enters itself to resume at a loop
    /// header (see `crate::osr`): the distance from the function's entry to
    /// it; 0 for a plain entry. No other code runs until it is 0 again.
    pub const RESUME: u32 = 364;
    /// When this thread's time slice ends, in the units of the `tick` word
    /// (milliseconds): translated loops call `preempt` once the tick reaches
    /// it, so a thread that spins without system calls still lets others run.
    pub const PREEMPT_AT: u32 = 368;
    /// Non-zero while some page with translated code may be written (the
    /// runtime sets it in every thread's state): stores then go through the
    /// store map, which notices writes to code. Zero when no such page is
    /// writable, as for programs whose code is in read-only image sections:
    /// stores then only need the guest-limit check, which they can share
    /// with nearby accesses. Runtimes that do not track page protections
    /// leave it set.
    pub const CODE_WRITABLE: u32 = 372;
    /// Translated calls currently nested in WebAssembly calls on this
    /// thread: past a limit a call unwinds to the dispatch loop instead.
    pub const CALL_DEPTH: u32 = 376;
    /// Non-zero when code translated with `CodegenConfig::smc_record` has
    /// marked pages in the store map (`store_map::WRITTEN`). Code translated
    /// with `CodegenConfig::atomics` leaves it to the host and looks at the
    /// marks of its own pages: another processor may have made them.
    pub const SMC_WRITTEN: u32 = 380;
    /// Scratch space for the host and kernel.
    pub const SCRATCH: u32 = 384;
    // Protected mode only (`CodegenConfig::protected`), up to `PAGE_TLB`.
    /// Physical address of the guest's page directory, or zero for flat memory.
    pub const PAGE_DIRECTORY: u32 = 416;
    /// Guest RAM size under paging. The runtime's native memory follows it.
    pub const PAGE_RAM_SIZE: u32 = 420;
    /// Non-zero if the host has an MMIO aperture to service non-identity data.
    pub const PAGE_HAS_MMIO: u32 = 424;
    /// Instructions the thread has executed, modulo 2^32. `PREEMPT_AT` is in
    /// the same units.
    pub const RETIRED_INSNS: u32 = 428;
    /// Up to 16 bytes transferred by one MMIO access.
    pub const MMIO_DATA: u32 = 432;
    /// Address of the page permission cache (see [`super::page_tlb`]), or zero.
    pub const PAGE_TLB: u32 = 448;
    // What `cpuid` answers. The host may write these; zeros are its defaults.
    /// Leaf 1's EAX: family, model and stepping.
    pub const CPU_SIGNATURE: u32 = 452;
    /// Processors of the machine, one core each; at most 64.
    pub const CPU_COUNT: u32 = 456;
    /// The number of the one that runs this thread.
    pub const CPU_NUMBER: u32 = 460;
    /// 8 bytes: the address of the last value of the time stamp counter, 8
    /// aligned bytes that all processors of the machine share. With 0 the
    /// counter only moves with the `tick` word.
    pub const TSC_LAST: u32 = 464;
    pub const FPU_I64: u32 = 512;
    pub const FPU_I64_VALID: u32 = 576;
    /// Half-open range of translated pages touched by the current instruction.
    /// A zero end means there is no pending invalidation.
    pub const SMC_FIRST_PAGE: u32 = 580;
    pub const SMC_END_PAGE: u32 = 584;
    #[cfg(not(feature = "call-samples"))]
    pub const SIZE: u32 = 640;
    #[cfg(feature = "call-samples")]
    pub const CALL_SAMPLES: u32 = 640;
    #[cfg(feature = "call-samples")]
    pub const CALL_SAMPLE_CAPACITY: u32 = 32768;
    #[cfg(feature = "call-samples")]
    pub const CALL_SAMPLE_PERIOD: u32 = 1024;
    #[cfg(feature = "call-samples")]
    pub const SIZE: u32 = CALL_SAMPLES + 16 * CALL_SAMPLE_CAPACITY;
    #[cfg(feature = "call-samples")]
    const _: () = assert!(
        CALL_SAMPLE_CAPACITY.is_power_of_two()
            && CALL_SAMPLE_PERIOD.is_power_of_two()
            && CALL_SAMPLE_PERIOD >= 16
    );
    /// Where code translated with `CodegenConfig::record_calls` notes its
    /// indirect calls, past the structs of both modes: slots of two words, the
    /// address the call returns to and its target. Only a host that asks for
    /// it has to allocate them.
    #[cfg(not(feature = "call-samples"))]
    pub const CALL_TARGETS: u32 = 1024;
    #[cfg(feature = "call-samples")]
    pub const CALL_TARGETS: u32 = SIZE;
    pub const CALL_TARGET_SLOTS: u32 = 512;
    const _: () = assert!(CALL_TARGETS >= SIZE && CALL_TARGETS >= super::cpu64::SIZE);

    /// The slot of the call that returns to `ret`. Others may share it.
    pub const fn call_target_slot(ret: u32) -> u32 {
        let hash = ret.wrapping_mul(0x9e37_79b1);
        CALL_TARGETS + 8 * (hash >> (32 - CALL_TARGET_SLOTS.trailing_zeros()))
    }

    // Diagnostic x86 builds use the padding after the SMC range, and their
    // call samples the x64 extension, so the x64 emitter writes neither.
    #[cfg(feature = "event-counters")]
    pub const EVENT_COUNTERS: u32 = SMC_END_PAGE + 4;
    #[cfg(feature = "event-counters")]
    pub const EVENT_COUNT: u32 = 13;
    #[cfg(feature = "event-counters")]
    const _: () = assert!(EVENT_COUNTERS + EVENT_COUNT * 4 <= SIZE);

    pub const fn gpr(i: u32) -> u32 {
        GPR + i * 4
    }
}

/// The cache of pages a walk of the guest's tables admitted: one byte per page
/// of the 4 GB address space, for pages mapped to themselves.
pub mod page_tlb {
    pub const BYTES: u32 = 1 << 20;
    /// The host allocates it in slots of eight bytes.
    pub const SLOTS: u32 = BYTES / 8;
    /// The page can be read and executed.
    pub const READ: i32 = 1;
    pub const WRITE: i32 = 2;
    /// A page directory and its 1024 page tables, which follow it. Writes to
    /// them always walk, so that they can empty the cache.
    pub const TABLE_BYTES: u32 = 0x401000;
}

/// The x86-64 CPU struct. It keeps every field of [`cpu`] that does not
/// widen (EIP, FK, DF, segment selectors, x87, MMX, xmm0-7, MXCSR, fault
/// information, scratch) at the same offset, and adds the 64-bit fields in
/// an extension after the 32-bit struct. The 32-bit GPR, lazy-operand and
/// segment-base slots are unused in this layout.
pub mod cpu64 {
    /// The sixteen general registers (rax, rcx, rdx, rbx, rsp, rbp, rsi,
    /// rdi, r8..r15), 8 bytes each.
    pub const GPR: u32 = 640;
    // x87 and MMX code writes the exact-integer registers in both modes.
    #[cfg(not(feature = "call-samples"))]
    const _: () = assert!(GPR >= super::cpu::SIZE);
    /// Lazy flag result and operands, 8 bytes each.
    pub const FR: u32 = 768;
    pub const FA: u32 = 776;
    pub const FB: u32 = 784;
    pub const FC: u32 = 792;
    pub const FS_BASE: u32 = 800;
    pub const GS_BASE: u32 = 808;
    /// xmm8..xmm15 (16 bytes each); xmm0..7 stay at [`super::cpu::XMM`].
    pub const XMM8: u32 = 816;
    /// The instruction pointer of 64-bit code (8 bytes); [`super::cpu::EIP`]
    /// is unused in this layout.
    pub const RIP: u32 = 944;
    pub const SIZE: u32 = 960;

    pub const fn gpr(i: u32) -> u32 {
        GPR + i * 8
    }
}

/// Lazy flag encoding. `FK` holds `op | width_code << 8`; `FR`, `FA`, `FB`
/// and `FC` hold the result and operands needed to compute each flag.
pub mod flags {
    pub const CF: u32 = 1 << 0;
    pub const PF: u32 = 1 << 2;
    pub const AF: u32 = 1 << 4;
    pub const ZF: u32 = 1 << 6;
    pub const SF: u32 = 1 << 7;
    pub const TF: u32 = 1 << 8;
    pub const IF: u32 = 1 << 9;
    pub const DF: u32 = 1 << 10;
    pub const OF: u32 = 1 << 11;
    /// The six arithmetic flags tracked lazily.
    pub const ARITH: u32 = CF | PF | AF | ZF | SF | OF;

    /// `FR` already holds the arithmetic flags in eflags bit positions.
    pub const EXPLICIT: u32 = 0;
    /// res = a + b
    pub const ADD: u32 = 1;
    /// res = a + b + c
    pub const ADC: u32 = 2;
    /// res = a - b
    pub const SUB: u32 = 3;
    /// res = a - b - c
    pub const SBB: u32 = 4;
    /// res = a op b with CF = OF = 0
    pub const LOGIC: u32 = 5;
    /// res = a + 1, c = carry flag before the instruction
    pub const INC: u32 = 6;
    /// res = a - 1, c = carry flag before the instruction
    pub const DEC: u32 = 7;
    /// res = -a
    pub const NEG: u32 = 8;
    /// res = a << b (1 <= b <= 31)
    pub const SHL: u32 = 9;
    /// res = a >>> b
    pub const SHR: u32 = 10;
    /// res = a >> b (arithmetic)
    pub const SAR: u32 = 11;
    /// Multiplication: res = low part, b = 1 if the high part is significant.
    pub const MUL: u32 = 12;
    /// `sahf`: res = SF, ZF, AF, PF and CF in eflags bit positions, a = the
    /// overflow flag (0 or 1), which `sahf` keeps. Apart from `EXPLICIT`,
    /// so that reading the flags `sahf` sets does not read the old ones.
    pub const SAHF: u32 = 13;
    pub const NUM_OPS: u32 = 14;

    pub const fn kind(op: u32, width_bits: u32) -> u32 {
        let code = match width_bits {
            8 => 0,
            16 => 1,
            64 => 3,
            _ => 2,
        };
        op | code << 8
    }
    pub const fn op_of(kind: u32) -> u32 {
        kind & 0xff
    }
    pub const fn width_of(kind: u32) -> u32 {
        8 << (kind >> 8 & 3)
    }
}

/// Fault codes passed to the host's `fault` import, which returns the
/// address to continue at. Values are the Windows exception codes.
pub mod fault {
    pub const ACCESS_VIOLATION: u32 = 0xC000_0005;
    pub const INTEGER_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
    pub const INTEGER_OVERFLOW: u32 = 0xC000_0095;
    /// `bound` with an index outside the bounds (#BR).
    pub const ARRAY_BOUNDS_EXCEEDED: u32 = 0xC000_008C;
    pub const ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
    pub const PRIVILEGED_INSTRUCTION: u32 = 0xC000_0096;
    pub const BREAKPOINT: u32 = 0x8000_0003;
    pub const SINGLE_STEP: u32 = 0x8000_0004;
    /// Not a Windows code: the translator could not translate an instruction.
    pub const UNSUPPORTED: u32 = 0xE057_0001;
    /// Not a Windows code: `int n` (software interrupt).
    pub const SOFTWARE_INTERRUPT: u32 = 0xE057_0002;
    /// Not a Windows code: an access violation on a write (the host raises
    /// ACCESS_VIOLATION with the write flag).
    pub const ACCESS_VIOLATION_WRITE: u32 = 0xE057_0003;
    /// Not a Windows code: execution reached an address with no code (the
    /// runtime raises ACCESS_VIOLATION with the execute flag).
    pub const ACCESS_VIOLATION_EXECUTE: u32 = 0xE057_0004;
    /// Not a Windows code: a general protection fault (far transfers and
    /// selector loads); the host raises ACCESS_VIOLATION [0, 0xffffffff].
    pub const GENERAL_PROTECTION: u32 = 0xE057_0005;
    /// `LiftConfig::port_out32`: `out dx, eax`, which `hle_out32` did not complete. The
    /// information is 0 when it was not asked, else -1.
    pub const PORT_OUT32: u32 = 0xE057_0006;
    /// A guest store completed. Unwind and resume at the next guest instruction.
    pub const SMC_RESUME: u32 = 0xE057_0008;
}

/// Flags of an access in `TRAPS_SECTION`. With `OPERAND`, the x86
/// instruction's memory operand is described, so the runtime can report
/// the address it accessed (from the registers as last written back):
/// base and index registers (0 for none, else 1 + the register's number,
/// eax = 1), log2 of the scale and the segment (0, 1 for fs, 2 for gs).
pub mod trap {
    pub const WRITE: u32 = 1;
    pub const OPERAND: u32 = 2;
    pub const BASE_SHIFT: u32 = 4;
    pub const INDEX_SHIFT: u32 = 8;
    pub const SCALE_SHIFT: u32 = 12;
    pub const SEG_SHIFT: u32 = 14;
}

/// Addresses with special meaning to the dispatcher.
pub mod addr {
    /// Lowest valid guest address; everything below is the null region.
    pub const NULL_LIMIT: u32 = 0x0001_0000;
    /// The same, given the mode: in protected mode the page tables decide
    /// whether the first pages can be accessed.
    pub const fn null_limit(protected: bool) -> u32 {
        if protected {
            0
        } else {
            NULL_LIMIT
        }
    }
    /// Returning to this address stops the dispatcher loop (used as the
    /// return address of thread entry points).
    pub const STOP: u32 = 0xFFFF_FFF0;
    /// The stop address of 64-bit code, beyond any guest address (and exact
    /// as a JavaScript number).
    pub const STOP64: u64 = 1 << 52;
    /// Returning to this address also stops the dispatcher loop: the host
    /// switches threads (the thread resumes later where it left off).
    pub const YIELD: u32 = 0xFFFF_FFE0;
    /// The yield address of 64-bit code, next to `STOP64`.
    pub const YIELD64: u64 = STOP64 + 0x20;
    /// Whether `a` is one of these: there is no code, so only returning it
    /// gets a program there.
    pub const fn is_for_dispatcher(a: u64) -> bool {
        a == STOP as u64 || a == YIELD as u64 || a == STOP64 || a == YIELD64
    }
}

/// The store map (import `store_map`): one byte per 4 KB page of the 4 GB
/// address space (of the guest region, when that is larger, with 64-bit
/// memory). Stores to a page whose byte is zero need no further checks;
/// any other value sends the store down a slow path that checks the address
/// precisely and invalidates translated code on the page. With 64-bit
/// memory every store checks its address first and the map only marks code.
pub mod store_map {
    /// The page holds translated code: a store invalidates the page's
    /// translations (resets its lookup entry to `zero_l2`, clears this bit).
    pub const CODE: u8 = 1;
    /// The page is in the null region, is the last guest page (where an
    /// access can straddle the guest limit) or lies above the guest limit.
    pub const EDGE: u8 = 2;
    /// A store crossing the end of this page can reach translated code.
    pub const CODE_NEXT: u8 = 4;
    /// A store reached translated code on this page, or crossed into the
    /// next one, and the host has not looked yet (`cpu::SMC_WRITTEN`).
    pub const WRITTEN: u8 = 8;
    /// Only on page 0, which is never written or run: a processor is in the
    /// middle of a `lock`ed operation across the border of eight aligned
    /// bytes (see `codegen::locked`).
    pub const SPLIT_LOCK: u8 = 0x80;
}

/// Where the runtime puts its tables, as offsets from the guest limit (the
/// start of the native region). Modules translated for a known guest limit
/// (`CodegenConfig::guest_limit`) use these as constant addresses instead
/// of reading the `lookup_l1`, `zero_l2` and `store_map` imports; the
/// runtime checks that its layout matches before loading such a module.
pub mod native_layout {
    /// Nothing in the first 64 KB above the guest limit: a store within
    /// `CHECK_WINDOW` (codegen) of a checked address can land there without
    /// harming the runtime, so stores share checks the way loads do.
    pub const GUARD: u32 = 0x1_0000;
    /// First level of the address lookup: one u32 per 4 KB page.
    pub const LOOKUP_L1: u32 = GUARD;
    /// The empty second level.
    pub const ZERO_L2: u32 = GUARD + 0x40_0000;
    /// The store map: one byte per 4 KB page.
    pub const STORE_MAP: u32 = GUARD + 0x40_4000;
}

/// Names of the module imports every translated module expects.
pub mod imports {
    pub const MODULE: &str = "env";
    pub const MEMORY: &str = "memory";
    pub const TABLE: &str = "table";
    pub const TABLE_BASE: &str = "table_base";
    pub const LOOKUP_L1: &str = "lookup_l1";
    pub const GUEST_LIMIT: &str = "guest_limit";
    pub const STORE_MAP: &str = "store_map";
    /// The empty second level of the lookup: translated code points a
    /// page's first-level entry here when a store hits its code.
    pub const ZERO_L2: &str = "zero_l2";
    /// 64-bit code only: the number of 4 KB pages the first-level lookup
    /// table covers. Targets at or above go through its last entry, which
    /// points at an empty second-level table.
    pub const CODE_PAGES: &str = "code_pages";
    pub const FAULT: &str = "fault";
    /// Protected mode: `mmio(cpu, linear, size, write) -> failing linear
    /// address, or -1`. The data is in `cpu::MMIO_DATA`.
    pub const MMIO: &str = "mmio";
    /// `LiftConfig::port_out32`: `hle_out32(config, cpu) -> done?`, for `out dx, eax`.
    pub const HLE_OUT32: &str = "hle_out32";
    pub const HLE_OUT32_CONFIG: &str = "hle_out32_config";
    pub const MATH: &str = "math";
    pub const SIN: &str = "sin";
    pub const COS: &str = "cos";
    /// `preempt(cpu, eip) -> yield?`: a loop's slice deadline passed; non-zero
    /// when the host switches threads (the thread resumes at `eip`).
    pub const PREEMPT: &str = "preempt";
    /// Address of a u32 millisecond counter the host keeps current.
    pub const TICK: &str = "tick";
}

/// Custom section listing the x86 address of each translated function, in
/// table order: a little-endian u32 count followed by that many u32s.
pub const FUNCS_SECTION: &str = "wwt.funcs";
/// The same for 64-bit code (x86-64 on a 64-bit memory): a u32 count
/// followed by that many u64 addresses.
pub const FUNCS64_SECTION: &str = "wwt.funcs64";
/// Custom section with JSON metadata about the translation.
pub const META_SECTION: &str = "wwt.meta";
/// Custom section with, per translated function in table order, the
/// emulation code generation left in it (`codegen::Residue`), as JSON.
pub const RESIDUE_SECTION: &str = "wwt.residue";
/// Fast mode's trapping accesses (`CodegenConfig::mem_traps`): a u32 count,
/// then per access four u32s: the module offset of its load or store
/// instruction (the position engines give for a trap there), its x86
/// address, flags (`trap`) and the x86 memory operand's displacement.
pub const TRAPS_SECTION: &str = "wwt.traps";
/// Custom section with the pages that a linked PE in protected mode, or a
/// module of functions of several images (`hot`), has code or jump tables on, as
/// little-endian u32s.
pub const SMC_PAGES_SECTION: &str = "wwt.smc_pages";
/// A whole 32-bit image in fast mode: custom section with what holds of each
/// function in table order, a byte of [`facts`] each.
pub const FACTS_SECTION: &str = "wwt.facts";

/// Without its byte, a function reads the flags and returns with them.
pub mod facts {
    /// It may read the flags its caller has set.
    pub const READS_FLAGS: u8 = 1;
    /// None of its callers reads the flags it returns with.
    pub const RETURNS_NO_FLAGS: u8 = 2;
    /// Another function contains its code. A program was seen to go on there.
    pub const INSIDE: u8 = 4;
}
/// Bumped whenever generated code changes incompatibly, to invalidate caches.
pub const ABI_VERSION: u32 = 11;
/// The same for protected mode, whose modules need other imports.
pub const PROTECTED_ABI_VERSION: u32 = 12;

pub const fn abi_version(protected: bool) -> u32 {
    if protected {
        PROTECTED_ABI_VERSION
    } else {
        ABI_VERSION
    }
}
/// Every translated module exports its lazy-flags evaluator under this
/// name: `(fk, fr, fa, fb, fc) -> eflags` (the arithmetic flags).
pub const EFLAGS_EXPORT: &str = "eflags";

#[derive(Serialize)]
struct AbiJson {
    version: u32,
    cpu: std::collections::BTreeMap<&'static str, u32>,
    cpu64: std::collections::BTreeMap<&'static str, u32>,
    flags: std::collections::BTreeMap<&'static str, u32>,
    fault: std::collections::BTreeMap<&'static str, u32>,
    stop_address: u32,
    stop_address64: u64,
    yield_address: u32,
    yield_address64: u64,
    null_limit: u32,
    native_layout: std::collections::BTreeMap<&'static str, u32>,
    funcs_section: &'static str,
    funcs64_section: &'static str,
    meta_section: &'static str,
    traps_section: &'static str,
    trap: std::collections::BTreeMap<&'static str, u32>,
}

/// The ABI as JSON for the JavaScript runtime.
pub fn abi_json() -> String {
    serde_json::to_string_pretty(&abi()).unwrap()
}

/// The ABI of modules made in protected mode.
pub fn protected_abi_json() -> String {
    let mut abi = abi();
    abi.version = PROTECTED_ABI_VERSION;
    abi.null_limit = addr::null_limit(true);
    // The host tells the modes apart by which of these there are.
    abi.cpu.remove("SMC_WRITTEN");
    abi.cpu.extend([
        ("RETIRED_INSNS", cpu::RETIRED_INSNS),
        ("PAGE_DIRECTORY", cpu::PAGE_DIRECTORY),
        ("PAGE_RAM_SIZE", cpu::PAGE_RAM_SIZE),
        ("PAGE_HAS_MMIO", cpu::PAGE_HAS_MMIO),
        ("MMIO_DATA", cpu::MMIO_DATA),
        ("PAGE_TLB", cpu::PAGE_TLB),
        ("PAGE_TLB_SLOTS", page_tlb::SLOTS),
    ]);
    serde_json::to_string_pretty(&abi).unwrap()
}

fn abi() -> AbiJson {
    use cpu::*;
    let cpu = [
        ("GPR", GPR),
        ("EIP", EIP),
        ("FK", FK),
        ("FR", FR),
        ("FA", FA),
        ("FB", FB),
        ("FC", FC),
        ("DF", DF),
        ("EFLAGS_SYS", EFLAGS_SYS),
        ("FS_BASE", FS_BASE),
        ("GS_BASE", GS_BASE),
        ("SEG_SEL", SEG_SEL),
        ("FPU_TOP", FPU_TOP),
        ("FPU_CW", FPU_CW),
        ("FPU_SW", FPU_SW),
        ("FPU_TAG", FPU_TAG),
        ("FPU_ST", FPU_ST),
        ("MMX", MMX),
        ("XMM", XMM),
        ("MXCSR", MXCSR),
        ("FAULT_CODE", FAULT_CODE),
        ("FAULT_ADDR", FAULT_ADDR),
        ("RESUME", RESUME),
        ("PREEMPT_AT", PREEMPT_AT),
        ("CODE_WRITABLE", CODE_WRITABLE),
        ("CALL_DEPTH", CALL_DEPTH),
        ("SMC_WRITTEN", SMC_WRITTEN),
        ("SCRATCH", SCRATCH),
        ("CPU_SIGNATURE", CPU_SIGNATURE),
        ("CPU_COUNT", CPU_COUNT),
        ("CPU_NUMBER", CPU_NUMBER),
        ("TSC_LAST", TSC_LAST),
        ("FPU_I64", FPU_I64),
        ("FPU_I64_VALID", FPU_I64_VALID),
        ("SMC_FIRST_PAGE", SMC_FIRST_PAGE),
        ("SMC_END_PAGE", SMC_END_PAGE),
        #[cfg(feature = "event-counters")]
        ("EVENT_COUNTERS", EVENT_COUNTERS),
        #[cfg(feature = "event-counters")]
        ("EVENT_COUNT", EVENT_COUNT),
        #[cfg(feature = "call-samples")]
        ("CALL_SAMPLES", CALL_SAMPLES),
        #[cfg(feature = "call-samples")]
        ("CALL_SAMPLE_CAPACITY", CALL_SAMPLE_CAPACITY),
        #[cfg(feature = "call-samples")]
        ("CALL_SAMPLE_PERIOD", CALL_SAMPLE_PERIOD),
        ("CALL_TARGETS", CALL_TARGETS),
        ("CALL_TARGET_SLOTS", CALL_TARGET_SLOTS),
        ("SIZE", SIZE),
    ]
    .into_iter()
    .collect();
    let cpu64 = [
        ("GPR", cpu64::GPR),
        ("FR", cpu64::FR),
        ("FA", cpu64::FA),
        ("FB", cpu64::FB),
        ("FC", cpu64::FC),
        ("FS_BASE", cpu64::FS_BASE),
        ("GS_BASE", cpu64::GS_BASE),
        ("XMM8", cpu64::XMM8),
        ("RIP", cpu64::RIP),
        ("SIZE", cpu64::SIZE),
    ]
    .into_iter()
    .collect();
    let fl = [
        ("CF", flags::CF),
        ("PF", flags::PF),
        ("AF", flags::AF),
        ("ZF", flags::ZF),
        ("SF", flags::SF),
        ("TF", flags::TF),
        ("IF", flags::IF),
        ("DF", flags::DF),
        ("OF", flags::OF),
        ("EXPLICIT", flags::EXPLICIT),
    ]
    .into_iter()
    .collect();
    let fault = [
        ("ACCESS_VIOLATION", fault::ACCESS_VIOLATION),
        ("INTEGER_DIVIDE_BY_ZERO", fault::INTEGER_DIVIDE_BY_ZERO),
        ("INTEGER_OVERFLOW", fault::INTEGER_OVERFLOW),
        ("ARRAY_BOUNDS_EXCEEDED", fault::ARRAY_BOUNDS_EXCEEDED),
        ("ILLEGAL_INSTRUCTION", fault::ILLEGAL_INSTRUCTION),
        ("PRIVILEGED_INSTRUCTION", fault::PRIVILEGED_INSTRUCTION),
        ("BREAKPOINT", fault::BREAKPOINT),
        ("SINGLE_STEP", fault::SINGLE_STEP),
        ("UNSUPPORTED", fault::UNSUPPORTED),
        ("SOFTWARE_INTERRUPT", fault::SOFTWARE_INTERRUPT),
        ("ACCESS_VIOLATION_WRITE", fault::ACCESS_VIOLATION_WRITE),
        ("ACCESS_VIOLATION_EXECUTE", fault::ACCESS_VIOLATION_EXECUTE),
        ("SMC_RESUME", fault::SMC_RESUME),
        ("GENERAL_PROTECTION", fault::GENERAL_PROTECTION),
        ("PORT_OUT32", fault::PORT_OUT32),
    ]
    .into_iter()
    .collect();
    AbiJson {
        version: ABI_VERSION,
        cpu,
        cpu64,
        flags: fl,
        fault,
        stop_address: addr::STOP,
        stop_address64: addr::STOP64,
        yield_address: addr::YIELD,
        yield_address64: addr::YIELD64,
        null_limit: addr::NULL_LIMIT,
        native_layout: [
            ("LOOKUP_L1", native_layout::LOOKUP_L1),
            ("ZERO_L2", native_layout::ZERO_L2),
            ("STORE_MAP", native_layout::STORE_MAP),
        ]
        .into_iter()
        .collect(),
        funcs_section: FUNCS_SECTION,
        funcs64_section: FUNCS64_SECTION,
        meta_section: META_SECTION,
        traps_section: TRAPS_SECTION,
        trap: [
            ("WRITE", trap::WRITE),
            ("OPERAND", trap::OPERAND),
            ("BASE_SHIFT", trap::BASE_SHIFT),
            ("INDEX_SHIFT", trap::INDEX_SHIFT),
            ("SCALE_SHIFT", trap::SCALE_SHIFT),
            ("SEG_SHIFT", trap::SEG_SHIFT),
        ]
        .into_iter()
        .collect(),
    }
}
