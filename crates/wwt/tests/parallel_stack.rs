//! A peer can hold an address in this frame before the block starts.
//! If it publishes X then Y, observing X, Y, X as 0, 1, 0 is forbidden.

use wwt::ir::{Op, Space};
use wwt::translate::translate_snippet;
use wwt::Config;

#[test]
fn the_stack_can_be_either_side_of_a_publication() {
    // Load X, Y, X into three distinct live registers, then read the return PC.
    let via_esp = [0x8b, 0x44, 0x24, 4, 0x8b, 0x19, 0x8b, 0x54, 0x24, 4, 0xc3];
    let via_esi = [0x8b, 0x06, 0x8b, 0x5c, 0x24, 4, 0x8b, 0x16, 0xc3];
    // mov ebp,esp followed by the two probes using [ebp+4].
    let frame_x = [0x89, 0xe5, 0x8b, 0x45, 4, 0x8b, 0x19, 0x8b, 0x55, 4, 0xc3];
    let frame_y = [0x89, 0xe5, 0x8b, 0x06, 0x8b, 0x5d, 4, 0x8b, 0x16, 0xc3];
    for code in [&via_esp[..], &via_esi, &frame_x, &frame_y] {
        for parallel in [false, true] {
            let config = Config::default().with_atomics(parallel);
            let (f, unsupported) = translate_snippet(code, 0x401000, &config);
            assert!(unsupported.is_empty(), "{unsupported:?}");
            let loads = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| matches!(i.op, Op::Load { mem, .. } if mem.space != Space::Native))
                .count();
            assert_eq!(loads, if parallel { 4 } else { 3 }, "{f}");
        }
    }
}
