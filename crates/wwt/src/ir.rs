//! Layer 4's output: a small typed intermediate form we own.
//!
//! Functions are control-flow graphs of blocks holding three-address
//! instructions over virtual registers (vregs). The first [`NUM_STATE`]
//! vregs are *state vregs*: guest registers and flag state that have a home
//! in the per-thread CPU struct. Inside a function they live in WebAssembly
//! locals; code generation loads them on entry when live and writes them back
//! at calls, exits and fault points.

use std::fmt;

use crate::abi::cpu;

pub type V = u32;

/// Which x86 the code is: 32-bit (i386) or 64-bit (x86-64). Selects the
/// decoder, the register file and the CPU struct layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize)]
pub enum Mode {
    #[default]
    X86,
    X64,
}

impl Mode {
    pub fn bitness(self) -> u32 {
        match self {
            Mode::X86 => 32,
            Mode::X64 => 64,
        }
    }
    /// Type of guest addresses and general registers.
    pub fn word(self) -> Ty {
        match self {
            Mode::X86 => Ty::I32,
            Mode::X64 => Ty::I64,
        }
    }
}
pub type BlockId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    I32,
    I64,
    F32,
    F64,
    V128,
}

// ---- State vregs ---------------------------------------------------------

pub const EAX: V = 0;
pub const ECX: V = 1;
pub const EDX: V = 2;
pub const EBX: V = 3;
pub const ESP: V = 4;
pub const EBP: V = 5;
pub const ESI: V = 6;
pub const EDI: V = 7;
/// Lazy flag state (see [`crate::abi::flags`]).
pub const FK: V = 8;
pub const FR: V = 9;
pub const FA: V = 10;
pub const FB: V = 11;
pub const FC: V = 12;
/// Direction flag, 0 or 1.
pub const DF: V = 13;
pub const FS_BASE: V = 14;
pub const GS_BASE: V = 15;
/// x87 top-of-stack index.
pub const FPU_TOP: V = 16;
/// x87 control word.
pub const FPU_CW: V = 17;
/// x87 status word (excluding top).
pub const FPU_SW: V = 18;
/// SSE control/status.
pub const MXCSR: V = 19;
/// xmm0..xmm7.
pub const XMM0: V = 20;
/// x87 tag word, one bit per physical register (set: holds a value).
pub const FPU_TAG: V = 28;
/// The physical x87 registers whose exact 64-bit integer (`cpu::FPU_I64`) is
/// current, one bit each.
pub const FPU_I64_VALID: V = 29;
/// Protected mode: the instructions executed (`cpu::RETIRED_INSNS`).
pub const RETIRED: V = 30;
/// The CPU struct pointer (the function's parameter). Never written.
pub const CPU: V = 31;
/// mm0..mm7 (MMX), as i64.
pub const MM0: V = 32;
/// r8..r15 (x86-64 only).
pub const R8: V = 40;
/// xmm8..xmm15 (x86-64 only).
pub const XMM8: V = 48;
pub const NUM_STATE: u32 = 56;

pub const FLAG_STATE: [V; 5] = [FK, FR, FA, FB, FC];
pub const GPRS: [V; 8] = [EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI];
/// The sixteen x86-64 general registers in encoding order.
pub const GPRS64: [V; 16] = [
    EAX,
    ECX,
    EDX,
    EBX,
    ESP,
    EBP,
    ESI,
    EDI,
    R8,
    R8 + 1,
    R8 + 2,
    R8 + 3,
    R8 + 4,
    R8 + 5,
    R8 + 6,
    R8 + 7,
];

/// The vreg of SSE register `n` (0..15).
pub fn xmm(n: u32) -> V {
    if n < 8 {
        XMM0 + n
    } else {
        XMM8 + n - 8
    }
}

/// Home location of a state vreg in the CPU struct for `mode`.
pub fn state_home_in(v: V, mode: Mode) -> Option<(u32, Ty)> {
    if mode == Mode::X86 {
        return state_home(v);
    }
    use crate::abi::cpu64;
    Some(match v {
        0..=7 => (cpu64::gpr(v), Ty::I64),
        R8..=47 => (cpu64::gpr(v - R8 + 8), Ty::I64),
        FR => (cpu64::FR, Ty::I64),
        FA => (cpu64::FA, Ty::I64),
        FB => (cpu64::FB, Ty::I64),
        FC => (cpu64::FC, Ty::I64),
        FS_BASE => (cpu64::FS_BASE, Ty::I64),
        GS_BASE => (cpu64::GS_BASE, Ty::I64),
        XMM8..=55 => (cpu64::XMM8 + (v - XMM8) * 16, Ty::V128),
        _ => return state_home(v),
    })
}

/// Home location of a state vreg in the CPU struct: (offset, type).
pub fn state_home(v: V) -> Option<(u32, Ty)> {
    Some(match v {
        0..=7 => (cpu::gpr(v), Ty::I32),
        FK => (cpu::FK, Ty::I32),
        FR => (cpu::FR, Ty::I32),
        FA => (cpu::FA, Ty::I32),
        FB => (cpu::FB, Ty::I32),
        FC => (cpu::FC, Ty::I32),
        DF => (cpu::DF, Ty::I32),
        FS_BASE => (cpu::FS_BASE, Ty::I32),
        GS_BASE => (cpu::GS_BASE, Ty::I32),
        FPU_TOP => (cpu::FPU_TOP, Ty::I32),
        FPU_CW => (cpu::FPU_CW, Ty::I32),
        FPU_SW => (cpu::FPU_SW, Ty::I32),
        MXCSR => (cpu::MXCSR, Ty::I32),
        FPU_TAG => (cpu::FPU_TAG, Ty::I32),
        FPU_I64_VALID => (cpu::FPU_I64_VALID, Ty::I32),
        RETIRED => (cpu::RETIRED_INSNS, Ty::I32),
        XMM0..=27 => (cpu::XMM + (v - XMM0) * 16, Ty::V128),
        MM0..=39 => (cpu::MMX + (v - MM0) * 8, Ty::I64),
        _ => return None,
    })
}

/// Size in bytes of the home of a state vreg when it is narrower than its
/// type (the x87 control and status words are 16-bit, the tag and exact
/// masks 8-bit).
pub fn state_home_size(v: V, mode: Mode) -> u32 {
    match v {
        FPU_CW | FPU_SW => 2,
        FPU_TAG | FPU_I64_VALID => 1,
        _ => match state_home_in(v, mode) {
            Some((_, Ty::V128)) => 16,
            Some((_, Ty::I64)) => 8,
            _ => 4,
        },
    }
}

pub fn state_name(v: V) -> Option<&'static str> {
    const NAMES: [&str; 32] = [
        "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "fk", "fr", "fa", "fb", "fc", "df",
        "fsbase", "gsbase", "ftop", "fcw", "fsw", "mxcsr", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
        "xmm5", "xmm6", "xmm7", "ftag", "fexact", "retired", "cpu",
    ];
    const NAMES64: [&str; 16] = [
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "xmm8", "xmm9", "xmm10", "xmm11",
        "xmm12", "xmm13", "xmm14", "xmm15",
    ];
    match v {
        R8..=55 => NAMES64.get((v - R8) as usize).copied(),
        _ => NAMES.get(v as usize).copied(),
    }
}

// ---- Conditions ----------------------------------------------------------

/// x86 condition codes in encoding order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Cc {
    O = 0,
    NO,
    B,
    AE,
    E,
    NE,
    BE,
    A,
    S,
    NS,
    P,
    NP,
    L,
    GE,
    LE,
    G,
}

impl Cc {
    pub fn from_u8(v: u8) -> Cc {
        const ALL: [Cc; 16] = [
            Cc::O,
            Cc::NO,
            Cc::B,
            Cc::AE,
            Cc::E,
            Cc::NE,
            Cc::BE,
            Cc::A,
            Cc::S,
            Cc::NS,
            Cc::P,
            Cc::NP,
            Cc::L,
            Cc::GE,
            Cc::LE,
            Cc::G,
        ];
        ALL[(v & 15) as usize]
    }
    pub fn negate(self) -> Cc {
        Cc::from_u8(self as u8 ^ 1)
    }
    /// True for the odd (negated) form of a condition pair.
    pub fn is_negated(self) -> bool {
        self as u8 & 1 != 0
    }
    pub fn name(self) -> &'static str {
        [
            "o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g",
        ][self as usize]
    }
}

// ---- Operations ----------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    I32Add,
    I32Sub,
    I32Mul,
    I32DivS,
    I32DivU,
    I32RemS,
    I32RemU,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,
    I64Add,
    I64Sub,
    I64Mul,
    I64DivS,
    I64DivU,
    I64RemS,
    I64RemU,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,
    I64Rotl,
    I64Rotr,
    F64Add,
    F64Sub,
    F64Mul,
    F64Div,
    F64Min,
    F64Max,
    F64Copysign,
    F64Eq,
    F64Ne,
    F64Lt,
    F64Gt,
    F64Le,
    F64Ge,
    F32Add,
    F32Sub,
    F32Mul,
    F32Div,
    F32Min,
    F32Max,
    F32Eq,
    F32Lt,
    F32Le,
}

impl BinOp {
    pub fn result_ty(self) -> Ty {
        use BinOp::*;
        match self {
            I64Add | I64Sub | I64Mul | I64DivS | I64DivU | I64RemS | I64RemU | I64And | I64Or
            | I64Xor | I64Shl | I64ShrS | I64ShrU | I64Rotl | I64Rotr => Ty::I64,
            F64Add | F64Sub | F64Mul | F64Div | F64Min | F64Max | F64Copysign => Ty::F64,
            F32Add | F32Sub | F32Mul | F32Div | F32Min | F32Max => Ty::F32,
            _ => Ty::I32,
        }
    }
    pub fn commutative(self) -> bool {
        use BinOp::*;
        matches!(
            self,
            I32Add
                | I32Mul
                | I32And
                | I32Or
                | I32Xor
                | I32Eq
                | I32Ne
                | I64Add
                | I64Mul
                | I64And
                | I64Or
                | I64Xor
                | I64Eq
                | I64Ne
        )
    }
    /// Operations that trap in WebAssembly for some inputs.
    pub fn can_trap(self) -> bool {
        use BinOp::*;
        matches!(
            self,
            I32DivS | I32DivU | I32RemS | I32RemU | I64DivS | I64DivU | I64RemS | I64RemU
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    I32Eqz,
    I32Clz,
    I32Ctz,
    I32Popcnt,
    I32Extend8S,
    I32Extend16S,
    I64Eqz,
    I64ExtendI32S,
    I64ExtendI32U,
    I32WrapI64,
    I64Clz,
    I64Ctz,
    I64Popcnt,
    I64Extend8S,
    I64Extend16S,
    I64Extend32S,
    F64ConvertI64U,
    F32ConvertI64S,
    I64TruncSatF32S,
    F64Neg,
    F64Abs,
    F64Sqrt,
    F64Ceil,
    F64Floor,
    F64Trunc,
    F64Nearest,
    F64ConvertI32S,
    F64ConvertI64S,
    F64PromoteF32,
    F32DemoteF64,
    F32ConvertI32S,
    /// Saturating truncations; callers check range first for x86 semantics.
    I32TruncSatF64S,
    I64TruncSatF64S,
    I32TruncSatF32S,
    F64ReinterpretI64,
    I64ReinterpretF64,
    F32ReinterpretI32,
    I32ReinterpretF32,
}

impl UnOp {
    pub fn result_ty(self) -> Ty {
        use UnOp::*;
        match self {
            I64ExtendI32S | I64ExtendI32U | I64TruncSatF64S | I64ReinterpretF64 | I64Clz
            | I64Ctz | I64Popcnt | I64Extend8S | I64Extend16S | I64Extend32S | I64TruncSatF32S => {
                Ty::I64
            }
            F64Neg | F64Abs | F64Sqrt | F64Ceil | F64Floor | F64Trunc | F64Nearest
            | F64ConvertI32S | F64ConvertI64S | F64ConvertI64U | F64PromoteF32
            | F64ReinterpretI64 => Ty::F64,
            F32DemoteF64 | F32ConvertI32S | F32ConvertI64S | F32ReinterpretI32 => Ty::F32,
            _ => Ty::I32,
        }
    }
}

/// Where a memory access goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Space {
    /// The guest (Windows process) region.
    Guest,
    /// Guest memory the translator trusts: the stack and constant addresses
    /// in data sections. No null checks and no code-write checks.
    Trusted,
    /// The native region (CPU struct and runtime tables). Never checked.
    Native,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mem {
    /// Access size in bytes: 1, 2, 4, 8 or 16.
    pub size: u8,
    /// Sign-extend narrow loads.
    pub signed: bool,
    pub space: Space,
    /// Constant offset added to the address (no wrap-around).
    pub offset: u32,
    /// Atomic (sequentially consistent) access, for `lock`/`xchg`.
    pub atomic: bool,
}

impl Mem {
    pub fn guest(size: u8) -> Mem {
        Mem {
            size,
            signed: false,
            space: Space::Guest,
            offset: 0,
            atomic: false,
        }
    }
    pub fn native(size: u8, offset: u32) -> Mem {
        Mem {
            size,
            signed: false,
            space: Space::Native,
            offset,
            atomic: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Xchg,
    /// 0 - old. `val` is not used.
    Neg,
}

/// Functions emitted into every module that uses them (see
/// `codegen::gen_helper`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Helper {
    /// (fk, fr, fa, fb, fc) -> arithmetic eflags
    Eflags,
    /// (cc, fk, fr, fa, fb, fc) -> 0/1
    EvalCond,
    /// (f64) -> low 8 bytes (significand) of the 80-bit encoding
    F64ToF80Lo,
    /// (f64) -> sign and exponent word of the 80-bit encoding
    F64ToF80Hi,
    /// (significand: i64, sign/exponent: i32) -> f64
    F80ToF64,
    /// x86-64 lazy flags: (fk: i32, fr fa fb fc: i64) -> arithmetic eflags
    Eflags64,
    /// x86-64 lazy flags: (cc, fk: i32, fr fa fb fc: i64) -> 0/1
    EvalCond64,
    /// (hi, lo, d) -> quotient of the 128-bit hi:lo by d, for hi < d.
    DivU128,
    /// (`cpu::TSC_LAST`) -> the time stamp counter: the host's millisecond
    /// tick at a nominal 3 GHz, and always past the last value, which it
    /// changes (see `codegen::tsc`).
    Tsc,
    /// (16 packed-BCD digits) -> their value; a nibble above 9 counts at
    /// its own weight.
    BcdToBin,
    /// (value) -> its 16 low decimal digits, packed BCD.
    BinToBcd,
    /// (address, operation | size << 8, value, expected) -> the old value: an
    /// atomic change that WebAssembly has no instruction for, at any address
    /// of a 32-bit memory (see `codegen::locked`).
    Locked,
}

impl Helper {
    pub fn signature(self) -> (&'static [Ty], Ty) {
        use Helper::*;
        use Ty::*;
        match self {
            Eflags => (&[I32, I32, I32, I32, I32], I32),
            EvalCond => (&[I32, I32, I32, I32, I32, I32], I32),
            F64ToF80Lo => (&[F64], I64),
            F64ToF80Hi => (&[F64], I32),
            F80ToF64 => (&[I64, I32], F64),
            Eflags64 => (&[I32, I64, I64, I64, I64], I32),
            EvalCond64 => (&[I32, I32, I64, I64, I64, I64], I32),
            DivU128 => (&[I64, I64, I64], I64),
            Tsc => (&[I64], I64),
            BcdToBin | BinToBcd => (&[I64], I64),
            Locked => (&[I32, I32, I64, I64], I64),
        }
    }
}

/// Floating-point operations with no WebAssembly instruction, provided by
/// the host as `env.math(op, a, b) -> f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MathOp {
    Sin = 0,
    Cos = 1,
    Tan = 2,
    /// atan2(a, b)
    Atan2 = 3,
    Log2 = 4,
    /// 2^a - 1
    Exp2m1 = 5,
    /// Truncating remainder (C fmod).
    Fmod = 6,
    /// IEEE remainder (round-to-nearest quotient).
    Remainder = 7,
    /// a * 2^trunc(b)
    Scale = 8,
    /// log2(1 + a)
    Log2p1 = 9,
}

/// Lane shapes for 128-bit vector operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lane {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

impl Lane {
    /// The scalar type of one lane.
    pub fn scalar_ty(self) -> Ty {
        match self {
            Lane::I8 | Lane::I16 | Lane::I32 => Ty::I32,
            Lane::I64 => Ty::I64,
            Lane::F32 => Ty::F32,
            Lane::F64 => Ty::F64,
        }
    }
}

/// Binary 128-bit vector operations, named after the WebAssembly SIMD
/// instructions they become.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VBin {
    I8x16Add,
    I8x16Sub,
    I8x16AddSatS,
    I8x16AddSatU,
    I8x16SubSatS,
    I8x16SubSatU,
    I8x16Eq,
    I8x16GtS,
    I8x16MinU,
    I8x16MaxU,
    I8x16AvgrU,
    I8x16NarrowI16x8S,
    I8x16NarrowI16x8U,
    I16x8Add,
    I16x8Sub,
    I16x8AddSatS,
    I16x8AddSatU,
    I16x8SubSatS,
    I16x8SubSatU,
    I16x8Mul,
    I16x8Eq,
    I16x8GtS,
    I16x8MinS,
    I16x8MaxS,
    I16x8AvgrU,
    I16x8NarrowI32x4S,
    I16x8NarrowI32x4U,
    I32x4Add,
    I32x4Sub,
    I32x4Mul,
    I32x4Eq,
    I32x4GtS,
    I32x4DotI16x8S,
    I32x4ExtMulLowI16x8S,
    I32x4ExtMulHighI16x8S,
    I32x4ExtMulLowI16x8U,
    I32x4ExtMulHighI16x8U,
    I64x2Add,
    I64x2Sub,
    I64x2Eq,
    I64x2ExtMulLowI32x4U,
    F32x4Add,
    F32x4Sub,
    F32x4Mul,
    F32x4Div,
    F32x4Eq,
    F32x4Ne,
    F32x4Lt,
    F32x4Le,
    F32x4Pmin,
    F32x4Pmax,
    F64x2Add,
    F64x2Sub,
    F64x2Mul,
    F64x2Div,
    F64x2Eq,
    F64x2Ne,
    F64x2Lt,
    F64x2Le,
    F64x2Pmin,
    F64x2Pmax,
    V128And,
    V128Or,
    V128Xor,
    /// a & !b
    V128AndNot,
}

/// Unary 128-bit vector operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VUn {
    V128Not,
    F32x4Sqrt,
    F64x2Sqrt,
    F32x4Nearest,
    F32x4Floor,
    F32x4Ceil,
    F32x4Trunc,
    F64x2Nearest,
    F64x2Floor,
    F64x2Ceil,
    F64x2Trunc,
    F32x4ConvertI32x4S,
    I32x4TruncSatF32x4S,
    F64x2ConvertLowI32x4S,
    I32x4TruncSatF64x2SZero,
    F32x4DemoteF64x2Zero,
    F64x2PromoteLowF32x4,
    I16x8ExtAddPairwiseI8x16U,
    I32x4ExtAddPairwiseI16x8U,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VecOp {
    Bin(VBin),
    Un(VUn),
    /// (v128, i32 count): the count is taken modulo the lane width.
    Shl(Lane),
    ShrS(Lane),
    ShrU(Lane),
    /// Lanes 0-15 pick from the first operand, 16-31 from the second.
    Shuffle([u8; 16]),
    Splat(Lane),
    /// Small integer lanes are zero-extended.
    Extract(Lane, u8),
    Replace(Lane, u8),
    Bitmask(Lane),
    Zero,
}

impl VecOp {
    pub fn result_ty(&self) -> Ty {
        match self {
            VecOp::Extract(l, _) => l.scalar_ty(),
            VecOp::Bitmask(_) => Ty::I32,
            _ => Ty::V128,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// Constant; the bits are interpreted according to the destination type.
    Const(u64),
    Copy(V),
    Bin(BinOp, V, V),
    Un(UnOp, V),
    /// cond != 0 ? t : f
    Select {
        cond: V,
        t: V,
        f: V,
    },
    Load {
        addr: V,
        mem: Mem,
    },
    Store {
        addr: V,
        val: V,
        mem: Mem,
    },
    StoreIf {
        cond: V,
        addr: V,
        val: V,
        mem: Mem,
    },
    /// Atomic read-modify-write; produces the old value.
    AtomicRmw {
        op: RmwOp,
        addr: V,
        val: V,
        mem: Mem,
    },
    /// Atomic compare-exchange; produces the old value.
    AtomicCmpxchg {
        addr: V,
        expected: V,
        new: V,
        mem: Mem,
    },
    /// memmove(dst, src, len) in guest memory.
    MemCopy {
        dst: V,
        src: V,
        len: V,
    },
    /// memset(dst, val, len) in guest memory.
    MemFill {
        dst: V,
        val: V,
        len: V,
    },
    /// Repeats a little-endian word or dword over a range checked by the lifter.
    MemFillPattern {
        dst: V,
        val: V,
        len: V,
        size: u8,
    },
    /// Reads a condition from the current flag state. Lowered away by the
    /// flag pass before optimization.
    Cond(Cc),
    /// Reads the arithmetic flags (CF PF AF ZF SF OF) as an eflags value.
    /// Lowered away by the flag pass.
    Eflags,
    CallHelper(Helper, Vec<V>),
    /// `value` (f64) with its significand rounded to 24 bits when `single` is non-zero
    /// (x87 precision control PC=00), else `value` unchanged.
    RoundPc {
        single: V,
        value: V,
    },
    /// Host math function on f64 values.
    Math {
        op: MathOp,
        a: V,
        b: V,
    },
    /// A 128-bit vector operation.
    Vec(VecOp, Vec<V>),
    /// Leave the compiled stack if the completed instruction changed translated code.
    SmcBarrier(V),
    /// `mfence`: other processors see every store before it before anything
    /// after it is read.
    Fence,
    /// Protected mode: faults unless the page tables let the instruction at
    /// `Inst::eip` be executed, which has `size` bytes.
    CheckFetch {
        size: u8,
    },
    /// Raises a fault when `cond` is non-zero, after writing back registers.
    FaultIf {
        cond: V,
        code: u32,
        info: V,
    },
}

impl Op {
    /// Registers read by the operation.
    /// Registers read by the operation, without a heap allocation for
    /// the fixed-arity operations (the passes call this per instruction).
    pub fn uses(&self) -> Uses {
        match self {
            Op::Const(_) | Op::Cond(_) | Op::Eflags | Op::Fence | Op::CheckFetch { .. } => {
                Uses::new(&[])
            }
            Op::Copy(a) | Op::Un(_, a) | Op::SmcBarrier(a) => Uses::new(&[*a]),
            Op::Bin(_, a, b) => Uses::new(&[*a, *b]),
            Op::Select { cond, t, f } => Uses::new(&[*cond, *t, *f]),
            Op::Load { addr, .. } => Uses::new(&[*addr]),
            Op::Store { addr, val, .. } => Uses::new(&[*addr, *val]),
            Op::StoreIf {
                cond, addr, val, ..
            } => Uses::new(&[*cond, *addr, *val]),
            Op::AtomicRmw { addr, val, .. } => Uses::new(&[*addr, *val]),
            Op::AtomicCmpxchg {
                addr,
                expected,
                new,
                ..
            } => Uses::new(&[*addr, *expected, *new]),
            Op::MemCopy { dst, src, len } => Uses::new(&[*dst, *src, *len]),
            Op::MemFill { dst, val, len } => Uses::new(&[*dst, *val, *len]),
            Op::RoundPc { single, value } => Uses::new(&[*single, *value]),
            Op::Math { a, b, .. } => Uses::new(&[*a, *b]),
            Op::FaultIf { cond, info, .. } => Uses::new(&[*cond, *info]),
            Op::CallHelper(_, args) | Op::Vec(_, args) if args.len() <= 4 => Uses::new(args),
            _ => Uses::heap(self.uses_vec()),
        }
    }

    /// Registers read by the operation.
    pub fn uses_vec(&self) -> Vec<V> {
        match self {
            Op::Const(_) | Op::Cond(_) | Op::Eflags | Op::Fence | Op::CheckFetch { .. } => vec![],
            Op::Copy(a) | Op::Un(_, a) | Op::SmcBarrier(a) => vec![*a],
            Op::Bin(_, a, b) => vec![*a, *b],
            Op::Select { cond, t, f } => vec![*cond, *t, *f],
            Op::Load { addr, .. } => vec![*addr],
            Op::Store { addr, val, .. } => vec![*addr, *val],
            Op::StoreIf {
                cond, addr, val, ..
            } => vec![*cond, *addr, *val],
            Op::AtomicRmw { addr, val, .. } => vec![*addr, *val],
            Op::AtomicCmpxchg {
                addr,
                expected,
                new,
                ..
            } => vec![*addr, *expected, *new],
            Op::MemCopy { dst, src, len } => vec![*dst, *src, *len],
            Op::MemFill { dst, val, len } | Op::MemFillPattern { dst, val, len, .. } => {
                vec![*dst, *val, *len]
            }
            Op::CallHelper(_, args) => args.clone(),
            Op::RoundPc { single, value } => vec![*single, *value],
            Op::Math { a, b, .. } => vec![*a, *b],
            Op::Vec(_, args) => args.clone(),
            Op::FaultIf { cond, info, .. } => vec![*cond, *info],
        }
    }

    pub fn uses_mut(&mut self) -> Vec<&mut V> {
        match self {
            Op::Const(_) | Op::Cond(_) | Op::Eflags | Op::Fence | Op::CheckFetch { .. } => vec![],
            Op::Copy(a) | Op::Un(_, a) | Op::SmcBarrier(a) => vec![a],
            Op::Bin(_, a, b) => vec![a, b],
            Op::Select { cond, t, f } => vec![cond, t, f],
            Op::Load { addr, .. } => vec![addr],
            Op::Store { addr, val, .. } => vec![addr, val],
            Op::StoreIf {
                cond, addr, val, ..
            } => vec![cond, addr, val],
            Op::AtomicRmw { addr, val, .. } => vec![addr, val],
            Op::AtomicCmpxchg {
                addr,
                expected,
                new,
                ..
            } => vec![addr, expected, new],
            Op::MemCopy { dst, src, len } => vec![dst, src, len],
            Op::MemFill { dst, val, len } | Op::MemFillPattern { dst, val, len, .. } => {
                vec![dst, val, len]
            }
            Op::CallHelper(_, args) => args.iter_mut().collect(),
            Op::RoundPc { single, value } => vec![single, value],
            Op::Math { a, b, .. } => vec![a, b],
            Op::Vec(_, args) => args.iter_mut().collect(),
            Op::FaultIf { cond, info, .. } => vec![cond, info],
        }
    }

    /// Operations that must be kept even when their result is unused.
    pub fn has_side_effects(&self) -> bool {
        match self {
            Op::Store { .. }
            | Op::StoreIf { .. }
            | Op::AtomicRmw { .. }
            | Op::AtomicCmpxchg { .. }
            | Op::MemCopy { .. }
            | Op::MemFill { .. }
            | Op::SmcBarrier(_)
            | Op::Fence
            | Op::CheckFetch { .. }
            | Op::MemFillPattern { .. }
            | Op::CallHelper(Helper::Tsc, _)
            | Op::FaultIf { .. } => true,
            // Checked guest loads can fault; atomic loads order memory.
            Op::Load { mem, .. } => mem.atomic || mem.space == Space::Guest,
            Op::Bin(op, _, _) => op.can_trap(),
            _ => false,
        }
    }

    /// Operations that may raise a guest fault.
    pub fn may_fault(&self) -> bool {
        match self {
            Op::FaultIf { .. } | Op::SmcBarrier(_) | Op::CheckFetch { .. } => true,
            Op::Load { mem, .. }
            | Op::Store { mem, .. }
            | Op::StoreIf { mem, .. }
            | Op::AtomicRmw { mem, .. }
            | Op::AtomicCmpxchg { mem, .. } => mem.space == Space::Guest,
            Op::MemCopy { .. } | Op::MemFill { .. } | Op::MemFillPattern { .. } => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inst {
    pub dst: Option<V>,
    pub op: Op,
    /// Address of the x86 instruction this came from.
    pub eip: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CallTarget {
    Direct(u64),
    Indirect(V),
}

/// What is known of the address an indirect jump goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpTo {
    /// It may be in the same function, as with a jump table that was not
    /// recognized, and rely on any state.
    Anywhere,
    /// A function's entry, taken from a field of an object (`jmp [reg + n]`):
    /// a call at the end of a function, which compilers make a jump. It relies
    /// on what a called function may rely on.
    Function,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Term {
    Jump(BlockId),
    Branch {
        cond: V,
        t: BlockId,
        f: BlockId,
    },
    /// Jump table: `index` selects among `targets`; out-of-range indexes
    /// leave the function through the dispatcher with `fallback` as the
    /// next address.
    Switch {
        index: V,
        targets: Vec<BlockId>,
        fallback: V,
    },
    /// x86 `call`: the return address has already been pushed. Continues at
    /// `cont` when the callee returns to `ret`, otherwise leaves the function.
    Call {
        target: CallTarget,
        ret: u64,
        cont: BlockId,
    },
    /// Leave the function, continuing at a known address.
    Exit(u64),
    /// x86 `ret`: leave the function, returning the popped address to the
    /// caller, which continues inline when it matches the expected address.
    Ret(V),
    /// Indirect `jmp`: leave the function, continuing at a computed address.
    JmpInd(V, JumpTo),
    /// Raise a fault at `eip`.
    Fault {
        code: u32,
        eip: u64,
    },
    /// Leave the function through a native implementation: the host's
    /// import of this name, tail-called with the CPU state written back. It
    /// does the whole x86 function (reads the arguments from the stack, sets
    /// the registers, pops the return address) and returns the next address
    /// (see `crate::builtin`).
    Native(&'static str),
    /// Try a native implementation before the translated code: call the
    /// host's import of this name with the CPU state written back, followed
    /// by `args` (constants the translator resolved, such as the addresses
    /// of data the implementation reads). It either does the whole x86
    /// function, like [`Term::Native`], and returns the next address, which
    /// leaves the function; or it declines by returning 0 without changing
    /// any state, and the function continues at `fallback`, its translated
    /// body (see `crate::builtin::NATIVE_TRY`).
    NativeTry {
        name: &'static str,
        args: Vec<u32>,
        fallback: BlockId,
    },
    /// Placeholder during construction.
    None,
}

impl Term {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Term::Jump(b) => vec![*b],
            Term::Branch { t, f, .. } => {
                if t == f {
                    vec![*t]
                } else {
                    vec![*t, *f]
                }
            }
            Term::Switch { targets, .. } => {
                let mut v = targets.clone();
                v.sort_unstable();
                v.dedup();
                v
            }
            Term::Call { cont, .. } => vec![*cont],
            Term::NativeTry { fallback, .. } => vec![*fallback],
            _ => vec![],
        }
    }

    pub fn successors_mut(&mut self) -> Vec<&mut BlockId> {
        match self {
            Term::Jump(b) => vec![b],
            Term::Branch { t, f, .. } => vec![t, f],
            Term::Switch { targets, .. } => targets.iter_mut().collect(),
            Term::Call { cont, .. } => vec![cont],
            Term::NativeTry { fallback, .. } => vec![fallback],
            _ => vec![],
        }
    }

    pub fn uses(&self) -> Uses {
        match self {
            Term::Branch { cond, .. } => Uses::new(&[*cond]),
            Term::Switch {
                index, fallback, ..
            } => Uses::new(&[*index, *fallback]),
            Term::Call {
                target: CallTarget::Indirect(v),
                ..
            } => Uses::new(&[*v]),
            Term::Ret(v) | Term::JmpInd(v, _) => Uses::new(&[*v]),
            _ => Uses::new(&[]),
        }
    }

    pub fn uses_mut(&mut self) -> Vec<&mut V> {
        match self {
            Term::Branch { cond, .. } => vec![cond],
            Term::Switch {
                index, fallback, ..
            } => vec![index, fallback],
            Term::Call {
                target: CallTarget::Indirect(v),
                ..
            } => vec![v],
            Term::Ret(v) | Term::JmpInd(v, _) => vec![v],
            _ => vec![],
        }
    }

    /// Terminators where state vregs are written back to the CPU struct (on
    /// at least one path out of the block).
    pub fn syncs(&self) -> bool {
        matches!(
            self,
            Term::Call { .. }
                | Term::Exit(_)
                | Term::Ret(_)
                | Term::JmpInd(..)
                | Term::Fault { .. }
                | Term::Switch { .. }
                | Term::Native(_)
                | Term::NativeTry { .. }
        )
    }

    /// Terminators after which every state vreg must be reloaded.
    pub fn clobbers_state(&self) -> bool {
        matches!(self, Term::Call { .. })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// x86 address this block starts at (for diagnostics and maps).
    pub addr: u64,
    pub insts: Vec<Inst>,
    pub term: Term,
    pub flag_needs: FlagNeeds,
}

/// Which flags the x86 code from a block's start reads before it sets them,
/// as it is when nothing is known of the flags it finds there: a thread that
/// was preempted resumes there in another function. A bit for each of
/// [`FLAG_STATE`] says what it needs whatever comes after the block; one such
/// set for each flag, what it needs when the code after the block needs that
/// flag. The needs of several flags add up.
///
/// `opt::lower_flags` fills it in. `opt::optimize` adds what comes after the
/// block before anything changes; from then on it holds for the block's start
/// wherever the rest of the block goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlagNeeds(u32);

impl FlagNeeds {
    const COUNT: usize = FLAG_STATE.len();
    pub const ALL: u8 = (1 << Self::COUNT) - 1;
    /// Of code that neither reads nor sets the flags.
    pub const PASS: FlagNeeds = {
        let (mut bits, mut k) = (0, 0);
        while k < Self::COUNT {
            bits |= 1 << (Self::COUNT * (k + 1) + k);
            k += 1;
        }
        FlagNeeds(bits)
    };

    /// By flag: bit 0 when the start needs it whatever comes after the block,
    /// bit k + 1 when it does because the end needs flag k.
    pub fn new(by_flag: [u8; FLAG_STATE.len()]) -> FlagNeeds {
        let bits = by_flag.iter().enumerate().flat_map(|(k, by)| {
            (0..=Self::COUNT).map(move |c| ((by >> c & 1) as u32) << (Self::COUNT * c + k))
        });
        FlagNeeds(bits.sum())
    }

    /// `flags`, whatever comes after the block.
    pub fn always(flags: u8) -> FlagNeeds {
        FlagNeeds(flags as u32)
    }

    /// The flags the block's start needs when its end needs `at_end`.
    pub fn at_start(self, at_end: u8) -> u8 {
        let mut needs = self.0;
        for k in (0..Self::COUNT).filter(|k| at_end >> k & 1 != 0) {
            needs |= self.0 >> (Self::COUNT * (k + 1));
        }
        needs as u8 & Self::ALL
    }

    /// Whether the start may need any flag.
    pub fn any(self) -> bool {
        self.0 != 0
    }
}

#[derive(Debug, Clone)]
pub struct Function {
    /// x86 address of the entry point.
    pub entry: u64,
    pub mode: Mode,
    /// The CPU pointer and native addresses are i64 (64-bit memory).
    pub mem64: bool,
    /// Block 0 is the entry block.
    pub blocks: Vec<Block>,
    /// Type of every vreg, including state vregs.
    pub vtypes: Vec<Ty>,
    /// What the code may assume about state across calls and returns.
    pub abi: CallAbi,
    /// Plain guest accesses fault through the engine's bounds trap
    /// (`CodegenConfig::mem_traps`), which leaves the registers as last
    /// written back: no state has to be current at them.
    pub trapping_mem: bool,
    /// Other processors run guest threads at the same time
    /// (`CodegenConfig::atomics`).
    pub parallel: bool,
    /// Made for protected mode (`CodegenConfig::protected`): a fault shows the
    /// whole state, the flags included.
    pub protected: bool,
    /// `opt::lower_flags` is done: no condition names the flags implicitly,
    /// and the blocks' `flag_needs` are known.
    pub flags_lowered: bool,
}

/// What a function may assume about the machine state across its calls and
/// returns. The default assumes nothing: all state is written back at both.
/// Compiled C never reads the arithmetic flags across a call or return and
/// its callees preserve ebx, esi, edi and ebp; not all hand-written
/// assembly does (Delphi's runtime returns comparison results in the
/// flags, MSVC's `_aulldvrm` returns in ebx:ecx), so these are only assumed
/// for code known or shown to rely on them nowhere.
#[derive(Debug, Clone, Default)]
pub struct CallAbi {
    /// No caller reads the flags after this function returns: they are not
    /// written back at returns.
    pub flags_dead_at_ret: bool,
    /// Which callees do not read the flags on entry: the flags are not
    /// written back before calls to them.
    pub flag_free_callees: FlagFreeCallees,
    /// Callees preserve ebx, esi, edi and ebp, which keep their values in
    /// locals across a call instead of being reloaded. (They are still
    /// written back before it, for code that captures them: setjmp,
    /// exception dispatch.)
    pub callee_saved: bool,
}

#[derive(Debug, Clone, Default)]
pub enum FlagFreeCallees {
    /// None known: always write the flags back.
    #[default]
    None,
    /// Every callee.
    All,
    /// Direct calls to the functions listed, and indirect calls except
    /// through the import slots listed.
    Known(std::sync::Arc<FlagFree>),
}

#[derive(Debug, Default)]
pub struct FlagFree {
    /// The module's function entries.
    pub entries: std::collections::HashSet<u64>,
    /// Those that need the flags on entry.
    pub needing: std::collections::HashSet<u64>,
    /// Import address table slots of functions that read the flags
    /// (`call [slot]`).
    pub reading_slots: std::collections::HashSet<u64>,
}

impl CallAbi {
    /// The C calling convention, for code known to be compiled C.
    pub fn c() -> CallAbi {
        CallAbi {
            flags_dead_at_ret: true,
            flag_free_callees: FlagFreeCallees::All,
            callee_saved: true,
        }
    }

    /// Whether a direct call to `target` may read the flags on entry.
    pub fn direct_callee_reads_flags(&self, target: u64) -> bool {
        match &self.flag_free_callees {
            FlagFreeCallees::None => true,
            FlagFreeCallees::All => false,
            FlagFreeCallees::Known(k) => {
                !k.entries.contains(&target) || k.needing.contains(&target)
            }
        }
    }

    /// Whether an indirect call may read the flags on entry, given the
    /// import slot it calls through when known.
    pub fn indirect_callee_reads_flags(&self, slot: Option<u64>) -> bool {
        match &self.flag_free_callees {
            FlagFreeCallees::None => true,
            FlagFreeCallees::All => false,
            FlagFreeCallees::Known(k) => slot.is_some_and(|s| k.reading_slots.contains(&s)),
        }
    }
}

impl Function {
    pub fn new(entry: u64) -> Function {
        Function::new_in(entry, Mode::X86, false)
    }

    pub fn new_in(entry: u64, mode: Mode, mem64: bool) -> Function {
        let mut vtypes = vec![Ty::I32; NUM_STATE as usize];
        for i in 0..8 {
            vtypes[(XMM0 + i) as usize] = Ty::V128;
            vtypes[(MM0 + i) as usize] = Ty::I64;
        }
        if mode == Mode::X64 {
            for &g in &GPRS64 {
                vtypes[g as usize] = Ty::I64;
            }
            for v in [FR, FA, FB, FC, FS_BASE, GS_BASE] {
                vtypes[v as usize] = Ty::I64;
            }
            for i in 0..8 {
                vtypes[(XMM8 + i) as usize] = Ty::V128;
            }
        }
        if mem64 {
            vtypes[CPU as usize] = Ty::I64;
        }
        Function {
            entry,
            mode,
            mem64,
            blocks: vec![],
            vtypes,
            abi: CallAbi::default(),
            trapping_mem: false,
            parallel: false,
            protected: false,
            flags_lowered: false,
        }
    }

    /// Frees what its lists have to spare.
    pub fn shrink_to_fit(&mut self) {
        for b in &mut self.blocks {
            b.insts.shrink_to_fit();
        }
        self.blocks.shrink_to_fit();
        self.vtypes.shrink_to_fit();
    }

    /// Whether `op` may raise a fault that writes the current state back
    /// (see `trapping_mem`).
    pub fn faults_precisely(&self, op: &Op) -> bool {
        match op {
            Op::Load { addr, mem } | Op::Store { addr, mem, .. }
                if self.trapping_mem
                    && mem.space == Space::Guest
                    && !mem.atomic
                    && self.vtypes[*addr as usize] == Ty::I32 =>
            {
                false
            }
            // They all go through the store map, which can send them to the
            // address check.
            Op::Store { mem, .. }
            | Op::StoreIf { mem, .. }
            | Op::AtomicRmw { mem, .. }
            | Op::AtomicCmpxchg { mem, .. }
                if self.protected =>
            {
                mem.space != Space::Native
            }
            _ => op.may_fault(),
        }
    }

    /// Home location of a state vreg in this function's CPU struct.
    pub fn state_home(&self, v: V) -> Option<(u32, Ty)> {
        state_home_in(v, self.mode)
    }

    pub fn new_vreg(&mut self, ty: Ty) -> V {
        self.vtypes.push(ty);
        self.vtypes.len() as V - 1
    }

    pub fn new_block(&mut self, addr: u64) -> BlockId {
        self.blocks.push(Block {
            addr,
            insts: vec![],
            term: Term::None,
            flag_needs: FlagNeeds::PASS,
        });
        self.blocks.len() as BlockId - 1
    }

    pub fn ty(&self, v: V) -> Ty {
        self.vtypes[v as usize]
    }

    pub fn predecessors(&self) -> Vec<Vec<BlockId>> {
        let mut preds = vec![vec![]; self.blocks.len()];
        for (i, b) in self.blocks.iter().enumerate() {
            for s in b.term.successors() {
                preds[s as usize].push(i as BlockId);
            }
        }
        preds
    }

    /// Blocks reachable from the entry in reverse post-order.
    pub fn rpo(&self) -> Vec<BlockId> {
        let n = self.blocks.len();
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        // Iterative DFS keeping successor order stable.
        // Keep each successor iterator across child visits: rebuilding it
        // would sort the entire switch table once per distinct target.
        let mut stack = vec![(0, self.blocks[0].term.successors().into_iter())];
        visited[0] = true;
        while let Some((b, succs)) = stack.last_mut() {
            if let Some(s) = succs.next() {
                if !visited[s as usize] {
                    visited[s as usize] = true;
                    stack.push((s, self.blocks[s as usize].term.successors().into_iter()));
                }
            } else {
                post.push(*b);
                stack.pop();
            }
        }
        post.reverse();
        post
    }

    /// Removes blocks unreachable from the entry, renumbering the rest.
    pub fn remove_unreachable(&mut self) {
        let order = self.rpo();
        if order.len() == self.blocks.len() {
            return;
        }
        let mut remap = vec![u32::MAX; self.blocks.len()];
        let mut keep: Vec<BlockId> = order.clone();
        keep.sort_unstable();
        for (new, &old) in keep.iter().enumerate() {
            remap[old as usize] = new as u32;
        }
        let old_blocks = std::mem::take(&mut self.blocks);
        for (i, mut b) in old_blocks.into_iter().enumerate() {
            if remap[i] == u32::MAX {
                continue;
            }
            for s in b.term.successors_mut() {
                *s = remap[*s as usize];
            }
            self.blocks.push(b);
        }
    }
}

// ---- Printing ------------------------------------------------------------

pub struct VName(pub V);

impl fmt::Display for VName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match state_name(self.0) {
            Some(n) if self.0 < NUM_STATE => write!(f, "{n}"),
            _ => write!(f, "v{}", self.0),
        }
    }
}

fn fmt_mem(m: &Mem) -> String {
    let space = match m.space {
        Space::Guest => "",
        Space::Trusted => ".trusted",
        Space::Native => ".native",
    };
    let sign = if m.signed { "s" } else { "" };
    let atomic = if m.atomic { ".atomic" } else { "" };
    let off = if m.offset != 0 {
        format!("+{:#x}", m.offset)
    } else {
        String::new()
    };
    format!("{}{sign}{space}{atomic}{off}", m.size)
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Op::Const(c) => write!(f, "const {c:#x}"),
            Op::Copy(a) => write!(f, "{}", VName(*a)),
            Op::Bin(op, a, b) => write!(f, "{op:?} {}, {}", VName(*a), VName(*b)),
            Op::Un(op, a) => write!(f, "{op:?} {}", VName(*a)),
            Op::Select { cond, t, f: fv } => write!(
                f,
                "select {} ? {} : {}",
                VName(*cond),
                VName(*t),
                VName(*fv)
            ),
            Op::Load { addr, mem } => write!(f, "load{} [{}]", fmt_mem(mem), VName(*addr)),
            Op::Store { addr, val, mem } => write!(
                f,
                "store{} [{}], {}",
                fmt_mem(mem),
                VName(*addr),
                VName(*val)
            ),
            Op::AtomicRmw { op, addr, val, mem } => write!(
                f,
                "rmw.{op:?}{} [{}], {}",
                fmt_mem(mem),
                VName(*addr),
                VName(*val)
            ),
            Op::AtomicCmpxchg {
                addr,
                expected,
                new,
                mem,
            } => write!(
                f,
                "cmpxchg{} [{}], {}, {}",
                fmt_mem(mem),
                VName(*addr),
                VName(*expected),
                VName(*new)
            ),
            Op::MemCopy { dst, src, len } => write!(
                f,
                "memcopy {}, {}, {}",
                VName(*dst),
                VName(*src),
                VName(*len)
            ),
            Op::MemFill { dst, val, len } => write!(
                f,
                "memfill {}, {}, {}",
                VName(*dst),
                VName(*val),
                VName(*len)
            ),
            Op::MemFillPattern {
                dst,
                val,
                len,
                size,
            } => write!(
                f,
                "memfill_pattern.{size} {}, {}, {}",
                VName(*dst),
                VName(*val),
                VName(*len)
            ),
            Op::Cond(cc) => write!(f, "cond.{}", cc.name()),
            Op::Eflags => write!(f, "eflags"),
            Op::RoundPc { single, value } => {
                write!(f, "round_pc {}, {}", VName(*single), VName(*value))
            }
            Op::CallHelper(h, args) => {
                write!(f, "helper.{h:?}(")?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", VName(*a))?;
                }
                write!(f, ")")
            }
            Op::Math { op, a, b } => write!(f, "math.{op:?}({}, {})", VName(*a), VName(*b)),
            Op::Vec(op, args) => {
                write!(f, "vec.{op:?}(")?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", VName(*a))?;
                }
                write!(f, ")")
            }
            Op::StoreIf {
                cond,
                addr,
                val,
                mem,
            } => write!(
                f,
                "store_if {} {:?}[{}] = {}",
                VName(*cond),
                mem.space,
                VName(*addr),
                VName(*val),
            ),
            Op::SmcBarrier(next) => write!(f, "smc_barrier v{next}"),
            Op::Fence => write!(f, "fence"),
            Op::CheckFetch { size } => write!(f, "check_fetch {size}"),
            Op::FaultIf { cond, code, info } => {
                write!(
                    f,
                    "fault_if {} code={code:#x} info={}",
                    VName(*cond),
                    VName(*info)
                )
            }
        }
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "function {:#x}:", self.entry)?;
        for (i, b) in self.blocks.iter().enumerate() {
            writeln!(f, "  b{i} @{:#x}:", b.addr)?;
            for inst in &b.insts {
                match inst.dst {
                    Some(d) => writeln!(f, "    {} = {}", VName(d), inst.op)?,
                    None => writeln!(f, "    {}", inst.op)?,
                }
            }
            let t = match &b.term {
                Term::Jump(t) => format!("jump b{t}"),
                Term::Branch { cond, t, f } => format!("br {} ? b{t} : b{f}", VName(*cond)),
                Term::Switch {
                    index,
                    targets,
                    fallback,
                } => format!(
                    "switch {} [{}] else exit {}",
                    VName(*index),
                    targets
                        .iter()
                        .map(|t| format!("b{t}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    VName(*fallback)
                ),
                Term::Call { target, ret, cont } => match target {
                    CallTarget::Direct(a) => format!("call {a:#x} ret={ret:#x} -> b{cont}"),
                    CallTarget::Indirect(v) => {
                        format!("call [{}] ret={ret:#x} -> b{cont}", VName(*v))
                    }
                },
                Term::Exit(a) => format!("exit {a:#x}"),
                Term::Ret(v) => format!("ret {}", VName(*v)),
                Term::JmpInd(v, JumpTo::Anywhere) => format!("jmp {}", VName(*v)),
                Term::JmpInd(v, JumpTo::Function) => format!("jmp function {}", VName(*v)),
                Term::Fault { code, eip } => format!("fault {code:#x} at {eip:#x}"),
                Term::Native(n) => format!("native {n}"),
                Term::NativeTry {
                    name,
                    args,
                    fallback,
                } => format!("native {name}{args:x?} or b{fallback}"),
                Term::None => "<none>".into(),
            };
            writeln!(f, "    {t}")?;
        }
        Ok(())
    }
}

/// The registers an operation or terminator reads: up to four inline.
#[derive(Debug, Clone)]
pub struct Uses {
    inline: [V; 4],
    len: u8,
    heap: Option<Vec<V>>,
}

impl Uses {
    #[inline]
    pub fn new(vs: &[V]) -> Uses {
        let mut inline = [0; 4];
        inline[..vs.len()].copy_from_slice(vs);
        Uses {
            inline,
            len: vs.len() as u8,
            heap: None,
        }
    }

    pub fn heap(vs: Vec<V>) -> Uses {
        Uses {
            inline: [0; 4],
            len: 0,
            heap: Some(vs),
        }
    }
}

pub struct UsesIter {
    uses: Uses,
    at: usize,
}

impl Iterator for UsesIter {
    type Item = V;

    #[inline]
    fn next(&mut self) -> Option<V> {
        let v = match &self.uses.heap {
            Some(vs) => vs.get(self.at).copied(),
            None => (self.at < self.uses.len as usize).then(|| self.uses.inline[self.at]),
        };
        self.at += 1;
        v
    }
}

impl IntoIterator for Uses {
    type Item = V;
    type IntoIter = UsesIter;

    #[inline]
    fn into_iter(self) -> UsesIter {
        UsesIter { uses: self, at: 0 }
    }
}
