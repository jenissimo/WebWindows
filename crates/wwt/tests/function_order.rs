//! A function's code does not depend on which functions had theirs
//! generated before it: the module is the same in any order.

use std::borrow::Cow;

use wasmparser::{KnownCustom, Name, Operator, Parser, Payload, TypeRef};
use wwt::abi::{imports::PREEMPT, TRAPS_SECTION};
use wwt::codegen::{ModuleGen, Scratch};
use wwt::ir::*;

/// Enough for the numbers of the last ones to take two bytes.
const FUNCTIONS: usize = 200;

/// Of the guest reads, to tell them from those of the CPU state. The first
/// one at an address has the size of the null region in its place.
const DISPLACEMENT: u32 = 0x5678;
const NULL_REGION: u32 = 0x10000;

fn entry(i: usize) -> u64 {
    0x401000 + 0x10 * i as u64
}

/// Calls each of `helpers` and reads guest memory after each call, then
/// leaves by `term`.
fn function(i: usize, helpers: &[Helper], term: Term) -> Function {
    let mut f = Function::new(entry(i));
    f.new_block(entry(i));
    f.new_block(entry(i));
    let mut insts = vec![];
    for &h in helpers {
        let (params, ret) = h.signature();
        let args: Vec<V> = params.iter().map(|&ty| f.new_vreg(ty)).collect();
        insts.extend(args.iter().map(|&v| (v, Op::Const(3))));
        insts.push((f.new_vreg(ret), Op::CallHelper(h, args)));
        let (addr, mut mem) = (EAX, Mem::guest(4));
        mem.offset = DISPLACEMENT;
        insts.push((ECX, Op::Load { addr, mem }));
    }
    let eip = entry(i);
    let insts = insts.into_iter().map(|(dst, op)| Inst {
        dst: Some(dst),
        op,
        eip,
    });
    f.blocks[0].insts = insts.collect();
    f.blocks[0].term = term;
    f.blocks[1].term = Term::Ret(EAX);
    f
}

/// The module's functions, with the names of those that each calls.
fn functions() -> Vec<(Function, Vec<String>)> {
    use Helper::*;
    let native_try = Term::NativeTry {
        name: "tried",
        args: vec![7],
        fallback: 1,
    };
    let mut all = vec![
        (vec![BcdToBin, F64ToF80Lo], Term::Exit(entry(FUNCTIONS - 1))),
        (vec![F64ToF80Lo, F80ToF64, BcdToBin], native_try),
        (vec![], Term::Native("left")),
        (vec![BinToBcd, F80ToF64], Term::Native("also_left")),
    ];
    while all.len() < FUNCTIONS {
        let i = all.len();
        let helpers = [vec![DivU128, BinToBcd], vec![F64ToF80Hi], vec![]];
        let to = Term::Exit(entry(i * 7 % FUNCTIONS));
        all.push((helpers[i % 3].clone(), to));
    }
    let make = |(i, (helpers, term)): (usize, (Vec<Helper>, Term))| {
        let mut calls: Vec<String> = helpers.iter().map(|h| format!("helper_{h:?}")).collect();
        calls.push(match &term {
            Term::Exit(to) => format!("x86_{to:x}"),
            Term::Native(name) | Term::NativeTry { name, .. } => name.to_string(),
            _ => unreachable!(),
        });
        (function(i, &helpers, term), calls)
    };
    all.into_iter().enumerate().map(make).collect()
}

fn module(funcs: &[Function], order: impl Iterator<Item = usize>) -> Vec<u8> {
    let mut cfg = wwt::Config::default();
    cfg.codegen.mem_traps = true;
    let entries: Vec<u64> = funcs.iter().map(|f| f.entry).collect();
    let gen = ModuleGen::for_entries(&cfg.codegen, &entries);
    let mut scratch = Scratch::default();
    let mut bodies: Vec<_> = order
        .map(|i| (i, gen.function_code(Cow::Borrowed(&funcs[i]), &mut scratch)))
        .collect();
    bodies.sort_by_key(|&(i, _)| i);
    let bodies = bodies.into_iter().map(|(_, code)| code).collect();
    gen.assemble(&entries, bodies, "{}")
}

#[test]
fn code_is_the_same_in_any_order() {
    let (funcs, calls): (Vec<_>, Vec<_>) = functions().into_iter().unzip();
    let wasm = module(&funcs, 0..FUNCTIONS);
    assert!(wasm == module(&funcs, (0..FUNCTIONS).rev()));
    let odd_first = (1..FUNCTIONS).step_by(2).chain((0..FUNCTIONS).step_by(2));
    assert!(wasm == module(&funcs, odd_first));

    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&wasm)
        .expect("valid module");
    let mut names: Vec<String> = vec![];
    let mut called: Vec<Vec<u32>> = vec![];
    let mut loads = vec![];
    let mut traps = vec![];
    for payload in Parser::new(0).parse_all(&wasm) {
        match payload.unwrap() {
            Payload::ImportSection(imports) => {
                for import in imports.into_imports() {
                    let import = import.unwrap();
                    if let TypeRef::Func(_) = import.ty {
                        names.push(import.name.to_string());
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let mut calls = vec![];
                let mut ops = body.get_operators_reader().unwrap();
                while !ops.eof() {
                    match ops.read_with_offset().unwrap() {
                        (Operator::Call { function_index: n }, _) => calls.push(n),
                        (Operator::ReturnCall { function_index: n }, _) => calls.push(n),
                        (Operator::I32Load { memarg }, at)
                            if [DISPLACEMENT, NULL_REGION].contains(&(memarg.offset as u32)) =>
                        {
                            loads.push(at as u32)
                        }
                        _ => {}
                    }
                }
                called.push(calls);
            }
            Payload::CustomSection(c) if c.name() == TRAPS_SECTION => {
                let rows = c.data()[4..].chunks(16);
                traps.extend(rows.map(|r| u32::from_le_bytes(r[..4].try_into().unwrap())));
            }
            Payload::CustomSection(c) => {
                let KnownCustom::Name(sections) = c.as_known() else {
                    continue;
                };
                for section in sections {
                    if let Name::Function(map) = section.unwrap() {
                        for naming in map {
                            let naming = naming.unwrap();
                            assert_eq!(naming.index as usize, names.len());
                            names.push(naming.name.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // The second half are the small functions that nobody calls.
    let own = called.len() / 2;
    let called = &called[own - FUNCTIONS..own];
    for (i, (called, expected)) in called.iter().zip(&calls).enumerate() {
        let mut called: Vec<&String> = called.iter().map(|&n| &names[n as usize]).collect();
        // A jump back asks whether to yield.
        called.retain(|&name| name != PREEMPT);
        assert_eq!(called, expected.iter().collect::<Vec<_>>(), "function {i}");
    }
    assert!(!traps.is_empty());
    assert_eq!(traps, loads);
}
