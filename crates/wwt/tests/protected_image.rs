//! PE files translated for protected mode: what the host has to drop when the
//! guest writes to a page.

use std::collections::BTreeSet;
use std::path::Path;

use wasmparser::{Parser, Payload};
use wwt::abi::SMC_PAGES_SECTION;
use wwt::codegen::Protected;
use wwt::pe::PeFile;
use wwt::translate::{translate_pe, Config, Translation};

fn translate(page_local: bool) -> Translation {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/binaries/switch-O2.exe");
    let pe = PeFile::parse(std::fs::read(path).unwrap()).unwrap();
    let protected = Protected {
        mmio: true,
        flat: false,
    };
    let cfg = Config {
        page_local,
        ..Config::default().with_protected(protected)
    };
    translate_pe(&pe, &cfg, &[]).unwrap()
}

/// The module's list of pages, and its direct calls between functions of the
/// image.
fn pages_and_calls(t: &Translation) -> (Option<BTreeSet<u32>>, usize) {
    let (mut pages, mut calls, mut imports, mut functions) = (None, 0, 0, 0);
    let entries = t.entries.len() as u32;
    for payload in Parser::new(0).parse_all(&t.wasm) {
        match payload.unwrap() {
            Payload::ImportSection(section) => {
                let all = section.into_imports().map(Result::unwrap);
                imports = all
                    .filter(|i| matches!(i.ty, wasmparser::TypeRef::Func(_)))
                    .count() as u32;
            }
            // The second half are the small functions that nobody calls.
            Payload::FunctionSection(section) => functions = section.count() / 2,
            Payload::CodeSectionEntry(body) => {
                let first = imports + functions - entries;
                for op in body.get_operators_reader().unwrap() {
                    use wasmparser::Operator as O;
                    if let O::Call { function_index } | O::ReturnCall { function_index } =
                        op.unwrap()
                    {
                        calls += usize::from(function_index >= first);
                    }
                }
            }
            Payload::CustomSection(section) if section.name() == SMC_PAGES_SECTION => {
                let (words, _) = section.data().as_chunks();
                pages = Some(words.iter().map(|b| u32::from_le_bytes(*b)).collect());
            }
            _ => {}
        }
    }
    (pages, calls)
}

#[test]
fn a_linked_image_lists_its_pages() {
    let t = translate(false);
    let (pages, calls) = pages_and_calls(&t);
    let pages = pages.expect("a list of pages");
    assert!(t.entries.iter().all(|e| pages.contains(&(*e as u32 >> 12))));
    assert!(pages.len() > 1 && calls > 0);
}

#[test]
fn functions_of_a_page_local_image_stand_alone() {
    let t = translate(true);
    assert!(!t.entries.is_empty());
    assert_eq!(pages_and_calls(&t), (None, 0));
    assert!(t.entries.len() < translate(false).entries.len());
}
