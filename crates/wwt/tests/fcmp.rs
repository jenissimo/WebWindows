//! Branches on an x87 comparison read through the status word branch on the
//! comparison itself once optimized.

use wwt::ir::*;
use wwt::translate::translate_snippet;

/// fld qword [ecx]; fcomp qword [ecx+8]; fnstsw ax; `test`; jcc +7;
/// mov dword [edx], 1; ret; mov dword [edx], 2; ret
fn idiom(test: &[u8], jcc: u8) -> Vec<u8> {
    let mut code = vec![0xdd, 0x01, 0xdc, 0x59, 0x08, 0xdf, 0xe0];
    code.extend_from_slice(test);
    code.extend_from_slice(&[jcc, 0x07]);
    code.extend_from_slice(&[0xc7, 0x02, 0x01, 0, 0, 0, 0xc3, 0xc7, 0x02, 0x02, 0, 0, 0, 0xc3]);
    code
}

/// The operations from the branch condition back to the comparisons.
fn condition(code: &[u8]) -> Vec<String> {
    let (f, unsupported) = translate_snippet(code, 0x401000, &wwt::Config::default());
    assert!(unsupported.is_empty(), "{unsupported:?}");
    let blk = f
        .blocks
        .iter()
        .find(|b| matches!(b.term, Term::Branch { .. }))
        .expect("a branch");
    let Term::Branch { cond, .. } = blk.term else { unreachable!() };
    let mut out = vec![];
    let mut todo = vec![(cond, blk.insts.len())];
    while let Some((v, pos)) = todo.pop() {
        let Some(at) = blk.insts[..pos].iter().rposition(|i| i.dst == Some(v)) else {
            continue;
        };
        match &blk.insts[at].op {
            Op::Bin(op @ (BinOp::F64Lt | BinOp::F64Gt | BinOp::F64Eq | BinOp::F64Le | BinOp::F64Ge | BinOp::F64Ne), ..) => {
                out.push(format!("{op:?}"))
            }
            Op::Bin(op, a, b) => {
                out.push(format!("{op:?}"));
                todo.extend([(*a, at), (*b, at)]);
            }
            Op::Un(op, a) => {
                out.push(format!("{op:?}"));
                todo.push((*a, at));
            }
            Op::Copy(a) => todo.push((*a, at)),
            op => out.push(format!("{op:?}")),
        }
    }
    out
}

#[test]
fn test_ah_5_jp_is_not_less() {
    assert_eq!(condition(&idiom(&[0xf6, 0xc4, 0x05], 0x7a)), ["I32Eqz", "F64Lt"]);
}

#[test]
fn test_ah_41_jne_is_not_greater() {
    assert_eq!(condition(&idiom(&[0xf6, 0xc4, 0x41], 0x75)), ["I32Eqz", "F64Gt"]);
}

#[test]
fn test_ah_41_je_is_greater() {
    assert_eq!(condition(&idiom(&[0xf6, 0xc4, 0x41], 0x74)), ["F64Gt"]);
}

#[test]
fn test_ah_44_jp_is_not_equal() {
    assert_eq!(condition(&idiom(&[0xf6, 0xc4, 0x44], 0x7a)), ["F64Ne"]);
}

#[test]
fn sahf_jae_is_greater_or_equal() {
    assert_eq!(condition(&idiom(&[0x9e], 0x73)), ["F64Ge"]);
}

#[test]
fn sahf_ja_is_greater() {
    assert_eq!(condition(&idiom(&[0x9e], 0x77)), ["F64Gt"]);
}

#[test]
fn a_status_word_bit_the_comparison_clears_decides_the_branch() {
    // test ah, 0x02 reads C1, which `fcomp` clears on its own: still decided
    // (never taken), so no branch is left.
    let (f, _) = translate_snippet(&idiom(&[0xf6, 0xc4, 0x02], 0x75), 0x401000, &wwt::Config::default());
    assert!(f.blocks.iter().all(|b| !matches!(b.term, Term::Branch { .. })));
}

#[test]
fn a_branch_that_also_reads_the_stack_top_is_left_alone() {
    // test ah, 0x38 reads TOP, which the comparison does not decide.
    let ops = condition(&idiom(&[0xf6, 0xc4, 0x38], 0x75));
    assert!(ops.len() > 3, "{ops:?}");
}
