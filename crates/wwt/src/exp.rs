//! Measurement only, never for a release: work done twice, to see what the
//! first time costs. Every arm is sound: what is added gives the value that
//! was there. The arms of a build are the names in `WWT_EXP` (commas).

/// Integer state goes through memory once more at every write-back.
pub const STATE: u32 = 1 << 0;
/// So do the wider registers (xmm, x87).
pub const WIDE: u32 = 1 << 1;
/// Loads and stores of the guest stack.
pub const STACK: u32 = 1 << 2;
/// The address lookup of calls that go through the table.
pub const LOOKUP: u32 = 1 << 3;
/// The call itself: depth count, return address test, and a call to a
/// function that does nothing.
pub const CALL: u32 = 1 << 4;
/// Code that never runs after every call.
pub const FAT: u32 = 1 << 5;
/// The merge of a scalar SSE result into its register.
pub const MERGE: u32 = 1 << 6;
/// The address arithmetic of a trapping access (adds two operations to one).
pub const TRAP: u32 = 1 << 7;
/// The preemption check of a loop.
pub const POLL: u32 = 1 << 8;

/// Not work done twice, but a cut removed: blocks where the profile saw code
/// resume stay in the function around them however large it is.
pub const JOIN: u32 = 1 << 9;
/// The same for the functions made for such resume addresses.
pub const JOIN_ALL: u32 = 1 << 10;
/// Jumps to another module go through the table instead of unwinding every
/// WebAssembly frame.
pub const EXIT: u32 = 1 << 11;

const NAMES: [(&str, u32); 12] = [
    ("state", STATE),
    ("wide", WIDE),
    ("stack", STACK),
    ("lookup", LOOKUP),
    ("call", CALL),
    ("fat", FAT),
    ("merge", MERGE),
    ("trap", TRAP),
    ("poll", POLL),
    ("join", JOIN),
    ("joinall", JOIN_ALL),
    ("exit", EXIT),
];

pub fn on(arm: u32) -> bool {
    thread_local! {
        static ARMS: u32 = option_env!("WWT_EXP").unwrap_or("").split(',').filter(|n| !n.is_empty()).fold(0, |all, n| {
            all | NAMES.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no arm {n}")).1
        });
    }
    ARMS.with(|a| a & arm != 0)
}