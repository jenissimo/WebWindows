//! A module of functions of several images: each is translated as in the module
//! of its own image, without the rest of that being looked at.

use std::path::Path;

use iced_x86::FlowControl;
use wasmparser::{Operator, Parser, Payload};
use wwt::abi::{facts, FACTS_SECTION, FUNCS_SECTION, SMC_PAGES_SECTION};
use wwt::hot::{translate_hot_on, HotImage};
use wwt::parallel::NativeThreads;
use wwt::pe::PeFile;
use wwt::translate::{discover_pe, translate_pe, Config, Translation};

const PROGRAMS: [&str; 4] = ["hello", "floats-O1", "jumps-O2", "switch-O2"];
const ALL: usize = usize::MAX;

fn program(name: &str) -> PeFile {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries");
    PeFile::parse(std::fs::read(fixtures.join(format!("{name}.exe"))).unwrap()).unwrap()
}

fn config() -> Config {
    let mut cfg = Config::default();
    cfg.codegen.mem_traps = true;
    cfg.lift.smc_checks = false;
    cfg.codegen.smc_checks = false;
    cfg
}

fn section<'a>(wasm: &'a [u8], name: &str) -> Option<&'a [u8]> {
    Parser::new(0)
        .parse_all(wasm)
        .find_map(|p| match p.unwrap() {
            Payload::CustomSection(c) if c.name() == name => Some(c.data()),
            _ => None,
        })
}

/// The functions that the module of an image lists, with their facts.
fn functions(module: &Translation) -> Vec<(u64, u8)> {
    let entries = section(&module.wasm, FUNCS_SECTION).unwrap()[4..].chunks(4);
    let entries = entries.map(|e| u32::from_le_bytes(e.try_into().unwrap()) as u64);
    let facts = section(&module.wasm, FACTS_SECTION).unwrap();
    assert_eq!(entries.len(), facts.len());
    entries.zip(facts.iter().copied()).collect()
}

/// `images` with their own modules.
fn hot(
    images: &[(&PeFile, &Translation)],
    places: &[u64],
    max_insts: usize,
    cfg: &Config,
) -> Translation {
    let image = |&(pe, module): &(&PeFile, &Translation)| {
        HotImage::new(pe, functions(module).into_iter()).unwrap()
    };
    let images = images.iter().map(image).collect();
    let t = translate_hot_on(&NativeThreads(3), images, places, max_insts, cfg, None).unwrap();
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&t.wasm)
        .expect("valid module");
    t
}

/// Everything but the custom sections.
fn code(wasm: &[u8]) -> Vec<&[u8]> {
    let payloads = Parser::new(0).parse_all(wasm);
    let sections = payloads.filter_map(|p| p.unwrap().as_section());
    let standard = sections.filter(|(id, _)| *id != 0);
    standard
        .map(|(_, range)| &wasm[range.start as usize..range.end as usize])
        .collect()
}

/// Addresses in the middle of functions, as programs are seen to go on at.
fn resumed(pe: &PeFile) -> Vec<u64> {
    let d = discover_pe(pe, &pe.image().unwrap(), &[], &config());
    let inside = d.leaders.iter().filter(|va| !d.functions.contains(va));
    inside.step_by(23).collect()
}

#[test]
fn all_of_an_image_comes_out_as_in_its_own_module() {
    for name in PROGRAMS {
        let pe = program(name);
        for profile in [vec![], resumed(&pe)] {
            let own = translate_pe(&pe, &config(), &profile).unwrap();
            let inside = |f: &&(u64, u8)| f.1 & facts::INSIDE != 0;
            let inside = functions(&own).iter().filter(inside).count();
            assert_eq!(inside, profile.len());
            let again = hot(&[(&pe, &own)], &own.entries, ALL, &config());
            assert_eq!(own.entries, again.entries, "{name}");
            assert!(code(&own.wasm) == code(&again.wasm), "{name}");
        }
    }
}

/// The addresses of the functions that the one at `entry` calls directly.
fn calls(module: &Translation, entry: u64) -> Vec<u64> {
    let mut imported = 0;
    let mut bodies = vec![];
    let mut first = 0;
    for payload in Parser::new(0).parse_all(&module.wasm) {
        match payload.unwrap() {
            Payload::ImportSection(imports) => {
                let all = imports.into_imports().map(|i| i.unwrap().ty);
                let functions = all.filter(|ty| matches!(ty, wasmparser::TypeRef::Func(_)));
                imported = functions.count() as u32;
            }
            Payload::ElementSection(elements) => {
                let element = elements.into_iter().next().unwrap().unwrap();
                let wasmparser::ElementItems::Functions(items) = element.items else {
                    panic!("no functions");
                };
                first = items.into_iter().next().unwrap().unwrap();
            }
            Payload::CodeSectionEntry(body) => bodies.push(body),
            _ => {}
        }
    }
    let at = module.entries.iter().position(|&e| e == entry).unwrap();
    let body = &bodies[(first - imported) as usize + at];
    let ops = body.get_operators_reader().unwrap().into_iter();
    let called = ops.filter_map(|op| match op.unwrap() {
        Operator::Call { function_index: n } | Operator::ReturnCall { function_index: n } => {
            Some(n)
        }
        _ => None,
    });
    let of_module = called.filter_map(|n| n.checked_sub(first));
    let entry_of = |n: u32| module.entries.get(n as usize).copied();
    of_module.filter_map(entry_of).collect()
}

#[test]
fn functions_of_two_images_call_each_other_directly() {
    let near = program("switch-O2");
    let mut far = program("jumps-O2");
    far.rebase(0x1000_0000).unwrap();
    let own = [&near, &far].map(|pe| translate_pe(pe, &config(), &[]).unwrap());
    let images = [(&near, &own[0]), (&far, &own[1])];
    let image = near.image().unwrap();
    let d = discover_pe(&near, &image, &[], &config());
    let indirect = |i: &iced_x86::Instruction| i.flow_control() == FlowControl::IndirectCall;
    let returns = d.iter(&image).filter(indirect).map(|i| i.next_ip());
    let callee = far.entry_point().unwrap();
    let places: Vec<u64> = own[0].entries.iter().copied().chain([callee]).collect();
    let callers = |cfg: &Config| {
        let module = hot(&images, &places, ALL, cfg);
        let calls = |e: &&u64| image.contains(**e) && calls(&module, **e).contains(&callee);
        let callers = module.entries.iter().filter(calls).count();
        (module, callers)
    };

    let mut cfg = config();
    assert_eq!(callers(&cfg).1, 0);
    cfg.usual_targets = returns.map(|ret| (ret, callee)).collect();
    let (with, callers) = callers(&cfg);
    assert!(callers > 1);
    let pages = section(&with.wasm, SMC_PAGES_SECTION).unwrap().chunks(4);
    let pages: Vec<u64> = pages
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()) as u64)
        .collect();
    assert!(with.entries.iter().all(|e| pages.contains(&(e >> 12))));
}

#[test]
fn an_entry_inside_of_a_function_comes_only_when_asked_for() {
    let pe = program("jumps-O2");
    let own = translate_pe(&pe, &config(), &resumed(&pe)).unwrap();
    let all = functions(&own).into_iter();
    let (inside, outer): (Vec<_>, Vec<_>) = all.partition(|f| f.1 & facts::INSIDE != 0);
    let mut places: Vec<u64> = outer.iter().map(|f| f.0).collect();
    let without = hot(&[(&pe, &own)], &places, ALL, &config());
    assert_eq!(without.entries, places);
    places.push(inside[0].0);
    let with = hot(&[(&pe, &own)], &places, ALL, &config());
    places.sort_unstable();
    assert_eq!(with.entries, places);
}

#[test]
fn a_small_callee_comes_along_and_no_more_than_allowed() {
    let pe = program("floats-O1");
    let own = translate_pe(&pe, &config(), &[]).unwrap();
    let images = [(&pe, &own)];
    let entry = pe.entry_point().unwrap();
    let with_callees = hot(&images, &[entry], ALL, &config());
    assert!(with_callees.entries.len() > 1);
    assert!(with_callees.entries.len() < own.entries.len() / 2);
    assert_eq!(hot(&images, &[entry], 1, &config()).entries, [entry]);
    // An address in the function does as well, one outside of the code not.
    let places = [0, 8, entry + 2, u32::MAX as u64];
    assert_eq!(hot(&images, &places, 1, &config()).entries, [entry]);
    let nothing = hot(&images, &[pe.image_base, 0], ALL, &config());
    assert!(nothing.entries.is_empty());
}

/// How many bytes of x86 code there are up to the next function, and whether
/// the function at `entry` leaves its code other than by returning.
fn shape(pe: &PeFile, entries: &[u64], entry: u64) -> (u64, bool) {
    let image = pe.image().unwrap();
    let d = discover_pe(pe, &image, &[], &config());
    let end = entries
        .iter()
        .copied()
        .filter(|&e| e > entry)
        .min()
        .unwrap();
    let mut code = d.iter(&image).filter(|i| (entry..end).contains(&i.ip()));
    let leaves = code.any(|i| match i.flow_control() {
        FlowControl::Call | FlowControl::IndirectCall | FlowControl::IndirectBranch => true,
        FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
            !(entry..end).contains(&i.near_branch_target())
        }
        _ => false,
    });
    (end - entry, leaves)
}

#[test]
fn a_larger_callee_comes_along_when_it_calls_nothing() {
    let (mut along, mut left) = (0, 0);
    for name in PROGRAMS {
        let pe = program(name);
        let own = translate_pe(&pe, &config(), &[]).unwrap();
        let last = *own.entries.iter().max().unwrap();
        for &caller in own.entries.iter().take(200) {
            let module = hot(&[(&pe, &own)], &[caller], ALL, &config());
            for callee in calls(&own, caller) {
                if callee == caller || callee == last {
                    continue;
                }
                let (bytes, leaves) = shape(&pe, &own.entries, callee);
                if bytes <= 128 {
                    continue;
                }
                let has = module.entries.contains(&callee);
                if leaves {
                    left += usize::from(!has);
                } else {
                    assert!(has, "{name}: {callee:x} of {caller:x}");
                    along += 1;
                }
            }
        }
    }
    assert!(along > 0 && left > 0, "{along} {left}");
}

#[test]
fn without_facts_the_flags_are_kept() {
    let pe = program("floats-O1");
    let own = translate_pe(&pe, &config(), &[]).unwrap();
    let careful = own.entries.iter().map(|&e| (e, facts::READS_FLAGS));
    let images = vec![HotImage::new(&pe, careful).unwrap()];
    let t = translate_hot_on(
        &NativeThreads(1),
        images,
        &own.entries,
        ALL,
        &config(),
        None,
    )
    .unwrap();
    assert_eq!(t.entries, own.entries);
    assert!(t.wasm.len() > own.wasm.len());
}
