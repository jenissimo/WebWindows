//! The translator as a WebAssembly module with a minimal C ABI, so the
//! runtime can translate code it discovers while running (fast mode).
//!
//! Exports:
//! * `wwt_alloc(len) -> ptr` / `wwt_free(ptr, len)`
//! * `wwt_translate(code, code_len, base, entries, n_entries, known,
//!   n_known, opt_level, flags) -> ptr` — returns a buffer `[len: u32][module bytes]`; free it
//!   with `wwt_free(ptr, len + 4)`. `base` is a u64 and `entries`/`known`
//!   are arrays of u64 addresses.
//! * `wwt_translate_pe(file, len, profile, n_profile, opt_level, flags) ->
//!   ptr` — ahead-of-time translation of a whole .exe/.dll (`profile` is
//!   an array of u64 addresses).
//! * `wwt_hot_image(file, len, functions, facts, n_functions) -> taken` for each
//!   image, then `wwt_translate_hot(places, n_places, targets, n_targets,
//!   max_insts, opt_level, flags, progress) -> ptr`: one module of the
//!   functions of those images at these places (see `wwt::hot`).
//! * `wwt_kernel() -> ptr` — the runtime kernel module, same format;
//!   `wwt_kernel64()` for a 64-bit (memory64) memory and
//!   `wwt_kernel_code64()` for x86-64 code on one (64-bit code addresses).
//! * `wwt_abi() -> ptr` — the ABI JSON, same format; `wwt_abi_protected()`
//!   for modules made with `FLAG_PROTECTED`.

#[cfg(any(target_arch = "wasm32", test))]
mod heap;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
mod threads;

use std::sync::Mutex;

use wwt::codegen::Protected;
use wwt::discover::{CodeSource, FlatCode, HintedCode};
use wwt::hot::HotImage;

/// Bit 0: disable memory checks; bit 1: disable code-write checks; bit 2:
/// the code is x86-64 (for `wwt_translate`; PE files carry their own mode);
/// bit 3: target a 64-bit (memory64) memory; bit 4: fast mode (see
/// `CodegenConfig::mem_traps`); bit 5: 32-bit x86 the guest can write
/// (`CodegenConfig::smc_deopt`); bit 6: report the source ranges; bit 7:
/// 32-bit x86 that only records code writes (`CodegenConfig::smc_record`).
///
/// Bit 8: protected mode (`Config::with_protected`), which overrides bits 0,
/// 1, 4, 5, 6 and 7. Only with it, bit 9: data accesses go to device
/// registers, too (`Protected::mmio`); bit 10: the guest has no page tables
/// (`Protected::flat`); bit 11: `Config::page_local`, for PE files.
///
/// Bit 13: `LiftConfig::port_out32`; bit 14: `CodegenConfig::record_calls`.
const FLAG_NO_MEM_CHECKS: u32 = 1;
const FLAG_NO_SMC_CHECKS: u32 = 2;
const FLAG_X64: u32 = 4;
const FLAG_MEM64: u32 = 8;
const FLAG_MEM_TRAPS: u32 = 16;
const FLAG_SMC_DEOPT: u32 = 32;
const FLAG_SOURCE_RANGES: u32 = 64;
const FLAG_SMC_RECORD: u32 = 128;
const FLAG_PROTECTED: u32 = 1 << 8;
const FLAG_MMIO: u32 = 1 << 9;
const FLAG_FLAT: u32 = 1 << 10;
const FLAG_PAGE_LOCAL: u32 = 1 << 11;
/// `CodegenConfig::atomics`: guest threads run in parallel.
const FLAG_ATOMICS: u32 = 1 << 12;
const FLAG_PORT_OUT32: u32 = 1 << 13;
const FLAG_RECORD_CALLS: u32 = 1 << 14;

fn apply_flags(cfg: wwt::Config, flags: u32) -> wwt::Config {
    let mut cfg = cfg;
    let mc = flags & FLAG_NO_MEM_CHECKS == 0;
    let sc = flags & FLAG_NO_SMC_CHECKS == 0;
    cfg.lift.mem_checks = mc;
    cfg.codegen.mem_checks = mc;
    cfg.codegen.mem_traps = flags & FLAG_MEM_TRAPS != 0;
    cfg.lift.smc_checks = sc;
    cfg.codegen.smc_checks = sc;
    let precise = sc && flags & (FLAG_X64 | FLAG_MEM64) == 0;
    let deopt = precise && flags & FLAG_SMC_DEOPT != 0;
    let record = precise && !deopt && flags & FLAG_SMC_RECORD != 0;
    cfg.lift.smc_record = record;
    cfg.codegen.smc_record = record;
    cfg.lift.smc_deopt = deopt;
    cfg.codegen.smc_deopt = deopt;
    cfg.codegen.report_source_ranges = deopt || flags & FLAG_SOURCE_RANGES != 0;
    if flags & FLAG_PROTECTED != 0 {
        cfg = cfg.with_protected(Protected {
            mmio: flags & FLAG_MMIO != 0,
            flat: flags & FLAG_FLAT != 0,
        });
        cfg.page_local = flags & FLAG_PAGE_LOCAL != 0;
    }
    cfg.lift.port_out32 = flags & FLAG_PORT_OUT32 != 0;
    cfg.codegen.record_calls = flags & FLAG_RECORD_CALLS != 0;
    cfg.codegen.guest_limit = guest_limit(flags);
    if flags & (FLAG_X64 | FLAG_MEM64 | FLAG_NO_MEM_CHECKS | FLAG_PROTECTED) == 0 {
        cfg.lift.rep_fill_limit = cfg.codegen.guest_limit;
    }
    let mode = if flags & FLAG_X64 != 0 {
        wwt::ir::Mode::X64
    } else {
        wwt::ir::Mode::X86
    };
    cfg.with_mode(mode)
        .with_mem64(flags & FLAG_MEM64 != 0)
        .with_atomics(flags & FLAG_ATOMICS != 0)
}

/// Bits 16-31 of `flags`: the guest limit in MB the module will run under
/// (see `CodegenConfig::guest_limit`), or 0 to read it at run time.
fn guest_limit(flags: u32) -> Option<u32> {
    match flags >> 16 {
        0 => None,
        mb => Some(mb << 20),
    }
}

#[no_mangle]
pub extern "C" fn wwt_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr` must come from `wwt_alloc` (or a result) with the same length.
#[no_mangle]
pub unsafe extern "C" fn wwt_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len.max(1)));
}

/// `bytes` with their length in front. A module comes with room for that:
/// a copy of a large one would raise the memory peak.
fn result(mut bytes: Vec<u8>) -> *mut u8 {
    let len = bytes.len();
    bytes.reserve_exact(4);
    bytes.extend_from_slice(&[0; 4]);
    bytes.copy_within(..len, 4);
    bytes[..4].copy_from_slice(&(len as u32).to_le_bytes());
    let mut out = std::mem::ManuallyDrop::new(bytes);
    out.shrink_to_fit();
    out.as_mut_ptr()
}

/// # Safety
/// The pointers must describe valid buffers in this module's memory.
#[no_mangle]
pub unsafe extern "C" fn wwt_translate(
    code: *const u8,
    code_len: usize,
    base: u64,
    entries: *const u64,
    n_entries: usize,
    known: *const u64,
    n_known: usize,
    opt_level: u32,
    flags: u32,
) -> *mut u8 {
    wwt_translate_with_data(
        code,
        code_len,
        base,
        entries,
        n_entries,
        known,
        n_known,
        opt_level,
        flags,
        std::ptr::null(),
        0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn wwt_translate_with_data(
    code: *const u8,
    code_len: usize,
    base: u64,
    entries: *const u64,
    n_entries: usize,
    known: *const u64,
    n_known: usize,
    opt_level: u32,
    flags: u32,
    data: *const u8,
    data_len: usize,
) -> *mut u8 {
    let code = std::slice::from_raw_parts(code, code_len).to_vec();
    let entries = std::slice::from_raw_parts(entries, n_entries).to_vec();
    let known = if n_known == 0 {
        vec![]
    } else {
        std::slice::from_raw_parts(known, n_known).to_vec()
    };
    let cfg = apply_flags(
        if opt_level == 0 {
            wwt::Config::fast()
        } else {
            wwt::Config::default()
        },
        flags,
    );
    let src = FlatCode { base, bytes: code };
    let hinted;
    let src: &dyn CodeSource = if data_len == 0
        || data_len > 8256
        || code_len > 4096
        || opt_level == 0
        || flags & (FLAG_X64 | FLAG_PROTECTED) != 0
    {
        &src
    } else {
        hinted = HintedCode {
            code: src,
            data: std::slice::from_raw_parts(data, data_len),
        };
        &hinted
    };
    match wwt::translate::translate_region_with_known(src, &entries, &known, &cfg) {
        Ok(t) => result(t.wasm),
        Err(_) => result(vec![]),
    }
}

/// Translates a whole PE file ahead of time, with `profile` addresses (code
/// found at run time on earlier launches) as extra entry points. Returns an
/// empty buffer on failure.
///
/// # Safety
/// The pointers must describe valid buffers in this module's memory.
#[no_mangle]
pub unsafe extern "C" fn wwt_translate_pe(
    file: *const u8,
    file_len: usize,
    profile: *const u64,
    n_profile: usize,
    opt_level: u32,
    flags: u32,
) -> *mut u8 {
    translate_pe_impl(
        file,
        file_len,
        profile,
        n_profile,
        opt_level,
        flags,
        &[],
        &[],
        None,
    )
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "bottleship")]
extern "C" {
    fn pe_progress(phase: u32, completed: usize, total: usize);
}

/// Translates a PE with progress reported through the host import.
///
/// # Safety
/// The pointers follow the same contract as `wwt_translate_pe`.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn wwt_translate_pe_with_progress(
    file: *const u8,
    file_len: usize,
    profile: *const u64,
    n_profile: usize,
    opt_level: u32,
    flags: u32,
) -> *mut u8 {
    translate_pe_impl(
        file,
        file_len,
        profile,
        n_profile,
        opt_level,
        flags,
        &[],
        &[],
        Some(&mut |phase, completed, total| pe_progress(phase as u32, completed, total)),
    )
}

/// Optional PE32 inlining hints. Each record is a caller and callee VA in
/// little-endian order. Earlier records take precedence within a caller.
///
/// # Safety
/// The PE and seed pointers follow `wwt_translate_pe`. For 1..=512 records,
/// `edges` must point to at least `8 * n_edges` readable bytes.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn wwt_translate_pe_with_inline_profile(
    file: *const u8,
    file_len: usize,
    profile: *const u64,
    n_profile: usize,
    opt_level: u32,
    flags: u32,
    edges: *const u8,
    n_edges: usize,
    progress: u32,
) -> *mut u8 {
    wwt_translate_pe_with_call_profile(
        file,
        file_len,
        profile,
        n_profile,
        opt_level,
        flags,
        edges,
        n_edges,
        std::ptr::null(),
        0,
        progress,
    )
}

/// `wwt_translate_pe_with_inline_profile` with another optional hint: where
/// indirect calls mostly go. Each record is the address a call returns to and
/// the VA of the usual callee, in little-endian order. The call compares and
/// goes to that function directly when the image has it.
///
/// # Safety
/// As `wwt_translate_pe_with_inline_profile`. `targets` must point to at
/// least `8 * n_targets` readable bytes, unless `n_targets` is 0.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn wwt_translate_pe_with_call_profile(
    file: *const u8,
    file_len: usize,
    profile: *const u64,
    n_profile: usize,
    opt_level: u32,
    flags: u32,
    edges: *const u8,
    n_edges: usize,
    targets: *const u8,
    n_targets: usize,
    progress: u32,
) -> *mut u8 {
    let edges = if (1..=512).contains(&n_edges) && !edges.is_null() {
        std::slice::from_raw_parts(edges, n_edges * 8)
    } else {
        &[]
    };
    let targets = if n_targets != 0 && !targets.is_null() {
        std::slice::from_raw_parts(targets, n_targets * 8)
    } else {
        &[]
    };
    let mut report = |phase, completed, total| pe_progress(phase as u32, completed, total);
    translate_pe_impl(
        file,
        file_len,
        profile,
        n_profile,
        opt_level,
        flags,
        edges,
        targets,
        if progress != 0 {
            Some(&mut report)
        } else {
            None
        },
    )
}

unsafe fn translate_pe_impl(
    file: *const u8,
    file_len: usize,
    profile: *const u64,
    n_profile: usize,
    opt_level: u32,
    flags: u32,
    edges: &[u8],
    targets: &[u8],
    progress: Option<&mut wwt::translate::PeProgress<'_>>,
) -> *mut u8 {
    let data = std::slice::from_raw_parts(file, file_len).to_vec();
    let profile = if n_profile == 0 {
        vec![]
    } else {
        std::slice::from_raw_parts(profile, n_profile).to_vec()
    };
    let mut cfg = apply_flags(
        if opt_level == 0 {
            wwt::Config::fast()
        } else {
            wwt::Config::default()
        },
        flags,
    );
    let Ok(pe) = wwt::pe::PeFile::parse(data) else {
        return result(vec![]);
    };
    cfg.inline_profile = pairs(edges);
    cfg.usual_targets = pairs(targets);
    match wwt::translate::translate_pe_on(&THREADS, &pe, &cfg, &profile, progress) {
        Ok(t) => result(t.wasm),
        Err(_) => result(vec![]),
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
const THREADS: threads::WorkerThreads = threads::WorkerThreads;
#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
const THREADS: wwt::parallel::OneThread = wwt::parallel::OneThread;

/// Little-endian pairs of addresses.
fn pairs(bytes: &[u8]) -> Vec<(u64, u64)> {
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap()) as u64;
    let pair = |b: &[u8]| (word(&b[..4]), word(&b[4..]));
    bytes.chunks_exact(8).map(pair).collect()
}

/// For the next `wwt_translate_hot`. Taken one by one, the host can free each
/// file before it brings the next.
static HOT_IMAGES: Mutex<Vec<HotImage>> = Mutex::new(vec![]);

/// Adds an image for `wwt_translate_hot`: a PE file with the base it is mapped
/// at, and what its module says of its functions, `n_functions` addresses from
/// `wwt.funcs` and as many bytes from `wwt.facts`. Returns 0 when it is none
/// that can be used.
///
/// # Safety
/// The pointers must describe valid buffers in this module's memory.
#[no_mangle]
pub unsafe extern "C" fn wwt_hot_image(
    file: *const u8,
    file_len: usize,
    functions: *const u32,
    facts: *const u8,
    n_functions: usize,
) -> u32 {
    let data = std::slice::from_raw_parts(file, file_len).to_vec();
    let entries = std::slice::from_raw_parts(functions, n_functions).iter();
    let facts = std::slice::from_raw_parts(facts, n_functions).iter();
    let functions = entries.zip(facts).map(|(&va, &facts)| (va as u64, facts));
    let image = wwt::pe::PeFile::parse(data).and_then(|pe| HotImage::new(&pe, functions));
    let Ok(image) = image else {
        return 0;
    };
    HOT_IMAGES.lock().unwrap().push(image);
    1
}

/// Translates the functions around `places` (the most important first) of the
/// images added into one module, up to about `max_insts` x86 instructions.
/// `targets` and `progress` are as for `wwt_translate_pe_with_call_profile`,
/// but a target can be in any of the images. Returns an empty buffer on failure.
///
/// # Safety
/// The pointers must describe valid buffers in this module's memory.
#[no_mangle]
pub unsafe extern "C" fn wwt_translate_hot(
    places: *const u32,
    n_places: usize,
    targets: *const u8,
    n_targets: usize,
    max_insts: usize,
    opt_level: u32,
    flags: u32,
    progress: u32,
) -> *mut u8 {
    let images = std::mem::take(&mut *HOT_IMAGES.lock().unwrap());
    let places = std::slice::from_raw_parts(places, n_places).iter();
    let places: Vec<u64> = places.map(|&va| va as u64).collect();
    let mut cfg = apply_flags(
        if opt_level == 0 {
            wwt::Config::fast()
        } else {
            wwt::Config::default()
        },
        flags,
    );
    if n_targets != 0 {
        cfg.usual_targets = pairs(std::slice::from_raw_parts(targets, n_targets * 8));
    }
    let mut report = |phase, completed, total| {
        #[cfg(target_arch = "wasm32")]
        pe_progress(phase as u32, completed, total);
        #[cfg(not(target_arch = "wasm32"))]
        let _: (wwt::translate::PePhase, usize, usize) = (phase, completed, total);
    };
    let progress: Option<&mut wwt::translate::PeProgress<'_>> = match progress {
        0 => None,
        _ => Some(&mut report),
    };
    match wwt::hot::translate_hot_on(&THREADS, images, &places, max_insts, &cfg, progress) {
        Ok(t) => result(t.wasm),
        Err(_) => result(vec![]),
    }
}

#[no_mangle]
pub extern "C" fn wwt_kernel() -> *mut u8 {
    result(wwt::kernel::kernel_wasm())
}

#[no_mangle]
pub extern "C" fn wwt_kernel64() -> *mut u8 {
    result(wwt::kernel::kernel64_wasm())
}

#[no_mangle]
pub extern "C" fn wwt_kernel_code64() -> *mut u8 {
    result(wwt::kernel::kernel_code64_wasm())
}

#[no_mangle]
pub extern "C" fn wwt_abi() -> *mut u8 {
    result(wwt::abi::abi_json().into_bytes())
}

#[no_mangle]
pub extern "C" fn wwt_abi_protected() -> *mut u8 {
    result(wwt::abi::protected_abi_json().into_bytes())
}
