//! x87 floating point.
//!
//! Registers are kept as f64 in the CPU struct (physical order) and indexed
//! through the stack top, which lives in a local like the general registers.
//! The control word's rounding mode is honored by integer stores and
//! `frndint`; precision control is not (results are always f64), matching
//! the plan's default. 80-bit loads and stores convert exactly.

use iced_x86::{Instruction, MemorySize, Mnemonic, OpKind, Register};

use super::Lifter;
use crate::abi::{cpu, flags as fl};
use crate::ir::*;

pub fn is_fpu(i: &Instruction) -> bool {
    use iced_x86::CpuidFeature as C;
    let f = i.cpuid_features();
    f.iter()
        .any(|f| matches!(f, C::FPU | C::FPU287 | C::FPU387 | C::FPU287XL_ONLY))
        || matches!(i.mnemonic(), Mnemonic::Wait)
}

// Status word condition bits.
const C0: u32 = 1 << 8;
const C1: u32 = 1 << 9;
const C2: u32 = 1 << 10;
const C3: u32 = 1 << 14;

/// What is known about an x87 register's exact-integer bit (`FPU_I64_VALID`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IntBit {
    Unknown,
    /// Clear if the bits of these registers (a mask of st(i)) were clear when the
    /// block was entered.
    ClearIf(u8),
    /// Set, with this value in the shadow.
    Set(V),
}

const CLEAR: IntBit = IntBit::ClearIf(0);

/// Each register's bit as the block found it.
pub(super) const INTS_AT_ENTRY: [IntBit; 8] = {
    let mut ints = [CLEAR; 8];
    let mut i = 0;
    while i < 8 {
        ints[i] = IntBit::ClearIf(1 << i);
        i += 1;
    }
    ints
};

/// An x87 register's exact integer, as read to copy it.
#[derive(Clone, Copy)]
enum Exact {
    None,
    Known(V),
    /// The shadow, which counts if `valid` is not zero.
    Maybe {
        shadow: V,
        valid: V,
        bit: IntBit,
    },
}

/// An instruction that does nothing if the exact-integer bits of `regs` (a mask of
/// st(i)) were clear when its x86 block was entered.
pub(super) struct IntOnly {
    x86_block: BlockId,
    block: BlockId,
    inst: u32,
    regs: u8,
}

fn sti(r: Register) -> u32 {
    assert!(
        r >= Register::ST0 && r <= Register::ST7,
        "not an x87 register: {r:?}"
    );
    r as u32 - Register::ST0 as u32
}

impl<'a> Lifter<'a> {
    fn f64c(&mut self, v: f64) -> V {
        self.emit(Ty::F64, Op::Const(v.to_bits()))
    }

    fn fbin(&mut self, op: BinOp, a: V, b: V) -> V {
        self.bin(op, a, b)
    }

    /// Address of physical register for st(i) (relative to the CPU struct
    /// base; the load/store adds the FPU_ST offset).
    pub(super) fn st_addr(&mut self, i: u32) -> V {
        let t = if i == 0 {
            self.copy(FPU_TOP)
        } else {
            let a = self.bini(BinOp::I32Add, FPU_TOP, i);
            self.bini(BinOp::I32And, a, 7)
        };
        let off = self.bini(BinOp::I32Shl, t, 3);
        self.aop(BinOp::I32Add, CPU, off)
    }

    pub(super) fn st(&mut self, i: u32) -> V {
        if let Some(v) = self.x87_stack[i as usize] {
            return v;
        }
        let a = self.st_addr(i);
        let value = self.emit(
            Ty::F64,
            Op::Load {
                addr: a,
                mem: Mem::native(8, cpu::FPU_ST),
            },
        );
        self.x87_stack[i as usize] = Some(value);
        value
    }

    pub(super) fn set_st(&mut self, i: u32, v: V) {
        self.store_st(i, v);
        self.clear_i64_valid(i);
    }

    fn store_st(&mut self, i: u32, v: V) {
        self.x87_stack[i as usize] = Some(v);
        let a = self.st_addr(i);
        self.effect(Op::Store {
            addr: a,
            val: v,
            mem: Mem::native(8, cpu::FPU_ST),
        });
    }

    fn tag_update(&mut self, set: bool) {
        let tag = self.copy(FPU_TAG);
        let n = if set {
            let bit = self.phys_bit(0);
            self.bin(BinOp::I32Or, tag, bit)
        } else {
            let keep = self.phys_clear(0);
            self.bin(BinOp::I32And, tag, keep)
        };
        self.emit_to(FPU_TAG, Op::Copy(n));
    }

    /// The physical register number of st(i).
    fn phys_index(&mut self, i: u32) -> V {
        if i == 0 {
            self.copy(FPU_TOP)
        } else {
            let a = self.bini(BinOp::I32Add, FPU_TOP, i);
            self.bini(BinOp::I32And, a, 7)
        }
    }

    fn phys_bit(&mut self, i: u32) -> V {
        let t = self.phys_index(i);
        let one = self.c32(1);
        self.bin(BinOp::I32Shl, one, t)
    }

    /// Every bit but st(i)'s, for clearing it in an 8-bit register mask.
    fn phys_clear(&mut self, i: u32) -> V {
        let t = self.phys_index(i);
        let all_but_bit0 = self.c32(!1);
        self.bin(BinOp::I32Rotl, all_but_bit0, t)
    }

    fn i64_shadow(&mut self, i: u32) -> V {
        let a = self.st_addr(i);
        self.emit(
            Ty::I64,
            Op::Load {
                addr: a,
                mem: Mem::native(8, cpu::FPU_I64),
            },
        )
    }

    fn set_i64_shadow(&mut self, i: u32, v: V) {
        let a = self.st_addr(i);
        self.effect(Op::Store {
            addr: a,
            val: v,
            mem: Mem::native(8, cpu::FPU_I64),
        });
    }

    fn i64_valid_mask(&mut self) -> V {
        self.copy(FPU_I64_VALID)
    }

    /// The instruction just emitted only matters if one of `regs` held an exact
    /// integer when the block was entered.
    fn int_only(&mut self, regs: u8) {
        self.int_only.push(IntOnly {
            x86_block: self.x86_block,
            block: self.cur,
            inst: self.f.blocks[self.cur as usize].insts.len() as u32 - 1,
            regs,
        });
    }

    /// Clears st(i)'s exact-integer bit unless it is known clear.
    fn clear_i64_valid(&mut self, i: u32) {
        let bit = self.x87_int[i as usize];
        if bit != CLEAR {
            let mask = self.i64_valid_mask();
            let keep = self.phys_clear(i);
            let next = self.bin(BinOp::I32And, mask, keep);
            self.emit_to(FPU_I64_VALID, Op::Copy(next));
            if let IntBit::ClearIf(regs) = bit {
                self.int_only(regs);
            }
            self.x87_int[i as usize] = CLEAR;
        }
    }

    /// st(i)'s exact integer, if it holds one.
    fn exact(&mut self, i: u32) -> Exact {
        match self.x87_int[i as usize] {
            CLEAR => Exact::None,
            IntBit::Set(v) => Exact::Known(v),
            bit => {
                let (shadow, valid) = self.read_i64_slot(i);
                Exact::Maybe { shadow, valid, bit }
            }
        }
    }

    /// Gives st(i), which has just been written, its exact integer.
    fn set_exact(&mut self, i: u32, exact: Exact) {
        let (value, valid, state) = match exact {
            Exact::None => return self.clear_i64_valid(i),
            Exact::Known(v) => (v, None, IntBit::Set(v)),
            Exact::Maybe { shadow, valid, bit } => (shadow, Some(valid), bit),
        };
        let old = self.x87_int[i as usize];
        self.set_i64_shadow(i, value);
        if let IntBit::ClearIf(regs) = state {
            self.int_only(regs);
        }
        let mask = self.i64_valid_mask();
        let bit = self.phys_bit(i);
        let set = self.bin(BinOp::I32Or, mask, bit);
        let next = match valid {
            None => set,
            Some(valid) => {
                let keep = self.phys_clear(i);
                let cleared = self.bin(BinOp::I32And, mask, keep);
                self.select(valid, set, cleared)
            }
        };
        self.emit_to(FPU_I64_VALID, Op::Copy(next));
        if let (IntBit::ClearIf(regs), IntBit::ClearIf(old)) = (state, old) {
            self.int_only(regs | old);
        }
        self.x87_int[i as usize] = state;
    }

    fn read_i64_slot(&mut self, i: u32) -> (V, V) {
        let exact = self.i64_shadow(i);
        let mask = self.i64_valid_mask();
        let bit = self.phys_bit(i);
        let valid = self.bin(BinOp::I32And, mask, bit);
        (exact, valid)
    }

    /// Pushes `v`. An empty register's exact-integer bit is clear: whatever
    /// empties one clears it. So values computed and used within a block, which
    /// most are, cost nothing for it.
    fn fpush(&mut self, v: V) {
        let t = self.bini(BinOp::I32Sub, FPU_TOP, 1);
        let t = self.bini(BinOp::I32And, t, 7);
        self.emit_to(FPU_TOP, Op::Copy(t));
        self.x87_stack.rotate_right(1);
        self.x87_int.rotate_right(1);
        self.x87_int[0] = CLEAR;
        self.store_st(0, v);
        self.tag_update(true);
    }

    fn fpop(&mut self) {
        self.clear_i64_valid(0);
        self.x87_stack.rotate_left(1);
        self.x87_int.rotate_left(1);
        self.tag_update(false);
        let t = self.bini(BinOp::I32Add, FPU_TOP, 1);
        let t = self.bini(BinOp::I32And, t, 7);
        self.emit_to(FPU_TOP, Op::Copy(t));
    }

    /// Clears C1 (most instructions do) and sets the given condition bits.
    fn set_cc(&mut self, bits: V, mask: u32) {
        let k = self.bini(BinOp::I32And, FPU_SW, !mask & 0xffff);
        self.emit_to(FPU_SW, Op::Bin(BinOp::I32Or, k, bits));
    }

    /// Reads a memory operand as f64 (float, double, extended or integer).
    fn fload_mem(&mut self, i: &Instruction) -> Option<V> {
        let (a, space) = self.ea(i);
        let m = |l: &Self, size| l.mem(size, space);
        Some(match i.memory_size() {
            MemorySize::Float32 => {
                let f = self.emit(
                    Ty::F32,
                    Op::Load {
                        addr: a,
                        mem: m(self, 4),
                    },
                );
                self.un(UnOp::F64PromoteF32, f)
            }
            MemorySize::Float64 => self.emit(
                Ty::F64,
                Op::Load {
                    addr: a,
                    mem: m(self, 8),
                },
            ),
            MemorySize::Float80 => {
                let lo = self.emit(
                    Ty::I64,
                    Op::Load {
                        addr: a,
                        mem: m(self, 8),
                    },
                );
                let a8 = self.addr_add(a, 8);
                let hi = self.emit(
                    Ty::I32,
                    Op::Load {
                        addr: a8,
                        mem: m(self, 2),
                    },
                );
                self.emit(Ty::F64, Op::CallHelper(Helper::F80ToF64, vec![lo, hi]))
            }
            MemorySize::Int16 => {
                let mut mm = m(self, 2);
                mm.signed = true;
                let v = self.emit(Ty::I32, Op::Load { addr: a, mem: mm });
                self.un(UnOp::F64ConvertI32S, v)
            }
            MemorySize::Int32 => {
                let v = self.emit(
                    Ty::I32,
                    Op::Load {
                        addr: a,
                        mem: m(self, 4),
                    },
                );
                self.un(UnOp::F64ConvertI32S, v)
            }
            _ => return None,
        })
    }

    /// Source operand `n`: a stack register or memory.
    fn fsrc(&mut self, i: &Instruction, n: u32) -> Option<V> {
        match i.op_kind(n) {
            OpKind::Register => Some(self.st(sti(i.op_register(n)))),
            OpKind::Memory => self.fload_mem(i),
            _ => None,
        }
    }

    /// Rounds according to the control word's rounding mode.
    pub(super) fn fround(&mut self, v: V) -> V {
        let rc = self.bini(BinOp::I32ShrU, FPU_CW, 10);
        let rc = self.bini(BinOp::I32And, rc, 3);
        let near = self.un(UnOp::F64Nearest, v);
        let down = self.un(UnOp::F64Floor, v);
        let up = self.un(UnOp::F64Ceil, v);
        let zero = self.un(UnOp::F64Trunc, v);
        let is1 = self.bini(BinOp::I32Eq, rc, 1);
        let is2 = self.bini(BinOp::I32Eq, rc, 2);
        let is3 = self.bini(BinOp::I32Eq, rc, 3);
        let x = self.select(is3, zero, near);
        let x = self.select(is2, up, x);
        self.select(is1, down, x)
    }

    /// Stores an add, subtract, multiply, divide or square root result in st(i), rounded to
    /// the control word's precision as BottleShip's v86 JIT does. PC=00 keeps 24 significand
    /// bits and the register's exponent range; 53 and 64 bits are what binary64 holds.
    /// Direct3D sets PC=00 for the titles it serves, and they compare fresh results with
    /// values they stored as float.
    fn set_st_rounded(&mut self, i: u32, r: V) {
        let pc = self.bini(BinOp::I32And, FPU_CW, 0x300);
        let single = self.is_zero(pc);
        let out = self.emit(Ty::F64, Op::RoundPc { single, value: r });
        self.set_st(i, out);
    }

    /// Raises the invalid-operation flag if `ok` is 0.
    fn invalid_unless(&mut self, ok: V) {
        let invalid = self.bini(BinOp::I32Xor, ok, 1);
        self.emit_to(FPU_SW, Op::Bin(BinOp::I32Or, FPU_SW, invalid));
    }

    /// Stores st(0) to memory as float, double, extended or integer.
    fn fstore_mem(&mut self, i: &Instruction, v: V) -> bool {
        let (a, space) = self.ea(i);
        let mem = |l: &Self, size| l.mem(size, space);
        match i.memory_size() {
            MemorySize::Float32 => {
                let f = self.un(UnOp::F32DemoteF64, v);
                let mm = mem(self, 4);
                self.effect(Op::Store {
                    addr: a,
                    val: f,
                    mem: mm,
                });
            }
            MemorySize::Float64 => {
                let mm = mem(self, 8);
                self.effect(Op::Store {
                    addr: a,
                    val: v,
                    mem: mm,
                });
            }
            MemorySize::Float80 => {
                let lo = self.emit(Ty::I64, Op::CallHelper(Helper::F64ToF80Lo, vec![v]));
                let hi = self.emit(Ty::I32, Op::CallHelper(Helper::F64ToF80Hi, vec![v]));
                let mm = mem(self, 8);
                self.effect(Op::Store {
                    addr: a,
                    val: lo,
                    mem: mm,
                });
                let a8 = self.addr_add(a, 8);
                let mm = mem(self, 2);
                self.effect(Op::Store {
                    addr: a8,
                    val: hi,
                    mem: mm,
                });
            }
            MemorySize::Int16 | MemorySize::Int32 | MemorySize::Int64 => {
                let size = i.memory_size().size() as u32;
                if size == 8 {}
                let r = if i.mnemonic() == Mnemonic::Fisttp {
                    self.un(UnOp::F64Trunc, v)
                } else {
                    self.fround(v)
                };
                // Out-of-range values and NaN store the "integer indefinite".
                let (lo, hi) = match size {
                    2 => (-32768.0, 32767.0),
                    4 => (-2147483648.0, 2147483647.0),
                    _ => (-9223372036854775808.0, 9223372036854775807.0),
                };
                let lo_c = self.f64c(lo);
                let hi_c = self.f64c(hi);
                let ge = self.fbin(BinOp::F64Ge, r, lo_c);
                let le = if size == 8 {
                    // 2^63 is not representable as i64; compare with <.
                    let lim = self.f64c(9223372036854775808.0);
                    self.fbin(BinOp::F64Lt, r, lim)
                } else {
                    self.fbin(BinOp::F64Le, r, hi_c)
                };
                let ok = self.bin(BinOp::I32And, ge, le);
                if size == 8 {
                    let x = self.un(UnOp::I64TruncSatF64S, r);
                    let ind = self.c64(1u64 << 63);
                    let x = self.select(ok, x, ind);
                    let (x, ok) = match self.exact(0) {
                        Exact::None => (x, Some(ok)),
                        Exact::Known(exact) => (exact, None),
                        Exact::Maybe { shadow, valid, .. } => {
                            let valid = self.bini(BinOp::I32Ne, valid, 0);
                            let back = self.un(UnOp::F64ConvertI64S, shadow);
                            let same = self.fbin(BinOp::F64Eq, back, v);
                            let use_shadow = self.bin(BinOp::I32And, valid, same);
                            let ok = self.bin(BinOp::I32Or, ok, use_shadow);
                            (self.select(use_shadow, shadow, x), Some(ok))
                        }
                    };
                    let mm = mem(self, 8);
                    self.effect(Op::Store {
                        addr: a,
                        val: x,
                        mem: mm,
                    });
                    if let Some(ok) = ok {
                        self.invalid_unless(ok);
                    }
                } else {
                    let x = self.un(UnOp::I32TruncSatF64S, r);
                    let ind = self.c32(if size == 2 { 0x8000 } else { 0x8000_0000 });
                    let x = self.select(ok, x, ind);
                    let mm = mem(self, size);
                    self.effect(Op::Store {
                        addr: a,
                        val: x,
                        mem: mm,
                    });
                    self.invalid_unless(ok);
                }
            }
            _ => return false,
        }
        true
    }

    /// Compares a and b, returning (C0, C2, C3) as 0/1 values.
    fn fcompare(&mut self, a: V, b: V) -> (V, V, V) {
        let lt = self.fbin(BinOp::F64Lt, a, b);
        let gt = self.fbin(BinOp::F64Gt, a, b);
        let eq = self.fbin(BinOp::F64Eq, a, b);
        let o1 = self.bin(BinOp::I32Or, lt, gt);
        let ordered = self.bin(BinOp::I32Or, o1, eq);
        let un = self.is_zero(ordered);
        let c0 = self.bin(BinOp::I32Or, lt, un);
        let c3 = self.bin(BinOp::I32Or, eq, un);
        (c0, un, c3)
    }

    /// Unordered operands raise the invalid-operation flag unless `quiet`.
    fn set_fcom_cc(&mut self, a: V, b: V, quiet: bool) {
        let (c0, c2, c3) = self.fcompare(a, b);
        if !quiet {
            self.emit_to(FPU_SW, Op::Bin(BinOp::I32Or, FPU_SW, c2));
        }
        let b0 = self.bini(BinOp::I32Shl, c0, 8);
        let b2 = self.bini(BinOp::I32Shl, c2, 10);
        let b3 = self.bini(BinOp::I32Shl, c3, 14);
        let t = self.bin(BinOp::I32Or, b0, b2);
        let t = self.bin(BinOp::I32Or, t, b3);
        self.set_cc(t, C0 | C1 | C2 | C3);
    }

    pub(super) fn lift_fpu(&mut self, i: &Instruction) -> bool {
        use Mnemonic as M;
        let m = i.mnemonic();
        // These operations change TOP outside the push/pop helpers or replace
        // the register file (FNSAVE reads every register, then reinitializes).
        // Forwarded values are dropped once they complete.
        let resets_stack = matches!(
            m,
            M::Fninit
                | M::Finit
                | M::Frstor
                | M::Fnsave
                | M::Fsave
                | M::Fldenv
                | M::Fincstp
                | M::Fdecstp
        );
        if resets_stack {
            // They set TOP and the exact mask directly, then may write registers.
            self.x87_int = [IntBit::Unknown; 8];
        }
        macro_rules! bail {
            () => {{
                self.unsupported(i, "x87 form not supported");
                return false;
            }};
        }
        match m {
            // The 8087/287 mode controls execute as fnop on the 387 and later.
            M::Wait | M::Fnop | M::Fneni | M::Fndisi | M::Fnsetpm => {}
            M::Fninit => {
                self.emit_to(FPU_CW, Op::Const(0x37f));
                self.emit_to(FPU_SW, Op::Const(0));
                self.emit_to(FPU_TOP, Op::Const(0));
                let z = self.c32(0);
                self.emit_to(FPU_TAG, Op::Copy(z));
                self.emit_to(FPU_I64_VALID, Op::Copy(z));
            }
            M::Fnclex => {
                let k = self.bini(BinOp::I32And, FPU_SW, 0x7f00);
                self.emit_to(FPU_SW, Op::Copy(k));
            }
            M::Fldcw => {
                let (a, sp) = self.ea(i);
                let v = self.load(a, 2, sp);
                self.emit_to(FPU_CW, Op::Copy(v));
            }
            M::Fnstcw => {
                let (a, sp) = self.ea(i);
                let v = self.copy(FPU_CW);
                self.store(a, v, 2, sp);
            }
            M::Fnstsw => {
                let top = self.bini(BinOp::I32Shl, FPU_TOP, 11);
                let sw = self.bini(BinOp::I32And, FPU_SW, !0x3800 & 0xffff);
                let v = self.bin(BinOp::I32Or, sw, top);
                if i.op0_kind() == OpKind::Register {
                    self.write_reg(Register::AX, v);
                } else {
                    let (a, sp) = self.ea(i);
                    self.store(a, v, 2, sp);
                }
            }
            M::Fld => {
                let v = match self.fsrc(i, i.op_count() - 1) {
                    Some(v) => v,
                    None => bail!(),
                };
                let last = i.op_count() - 1;
                let exact = if i.op_kind(last) == OpKind::Register {
                    self.exact(sti(i.op_register(last)))
                } else {
                    Exact::None
                };
                self.fpush(v);
                self.set_exact(0, exact);
            }
            M::Fild => {
                if i.memory_size() == MemorySize::Int64 {
                    let (addr, space) = self.ea(i);
                    let exact = self.emit(
                        Ty::I64,
                        Op::Load {
                            addr,
                            mem: self.mem(8, space),
                        },
                    );
                    let v = self.un(UnOp::F64ConvertI64S, exact);
                    self.fpush(v);
                    self.set_exact(0, Exact::Known(exact));
                } else {
                    let v = match self.fload_mem(i) {
                        Some(v) => v,
                        None => bail!(),
                    };
                    self.fpush(v);
                }
            }
            M::Fld1 | M::Fldz | M::Fldpi | M::Fldl2e | M::Fldl2t | M::Fldlg2 | M::Fldln2 => {
                let c = match m {
                    M::Fld1 => 1.0,
                    M::Fldz => 0.0,
                    M::Fldpi => std::f64::consts::PI,
                    M::Fldl2e => std::f64::consts::LOG2_E,
                    M::Fldl2t => std::f64::consts::LOG2_10,
                    M::Fldlg2 => std::f64::consts::LOG10_2,
                    _ => std::f64::consts::LN_2,
                };
                let v = self.f64c(c);
                self.fpush(v);
            }
            M::Fst | M::Fstp | M::Fstpnce | M::Fist | M::Fistp | M::Fisttp => {
                let v = self.st(0);
                match i.op0_kind() {
                    OpKind::Register => {
                        let d = sti(i.op0_register());
                        if d != 0 {
                            // The exact integer goes along with the binary64 value.
                            let exact = self.exact(0);
                            self.store_st(d, v);
                            self.set_exact(d, exact);
                        }
                        if d != 0 || m != M::Fst {
                            // fst st(i) marks the target valid.
                            let tag = self.copy(FPU_TAG);
                            let t = self.bini(BinOp::I32Add, FPU_TOP, d);
                            let t = self.bini(BinOp::I32And, t, 7);
                            let one = self.c32(1);
                            let bit = self.bin(BinOp::I32Shl, one, t);
                            let n = self.bin(BinOp::I32Or, tag, bit);
                            self.emit_to(FPU_TAG, Op::Copy(n));
                        }
                    }
                    OpKind::Memory => {
                        if !self.fstore_mem(i, v) {
                            bail!();
                        }
                    }
                    _ => bail!(),
                }
                if matches!(m, M::Fstp | M::Fstpnce | M::Fistp | M::Fisttp) {
                    self.fpop();
                }
            }
            M::Fxch => {
                let j = if i.op_count() == 2 {
                    sti(i.op1_register())
                } else {
                    1
                };
                let a = self.st(0);
                let b = self.st(j);
                if j != 0 {
                    let (xa, xb) = (self.exact(0), self.exact(j));
                    self.store_st(0, b);
                    self.store_st(j, a);
                    self.set_exact(0, xb);
                    self.set_exact(j, xa);
                }
                // Both registers become valid (exchanging with an empty
                // register would raise a stack fault).
                let z = self.c32(0);
                self.set_cc(z, C1);
            }
            M::Fadd
            | M::Faddp
            | M::Fsub
            | M::Fsubp
            | M::Fsubr
            | M::Fsubrp
            | M::Fmul
            | M::Fmulp
            | M::Fdiv
            | M::Fdivp
            | M::Fdivr
            | M::Fdivrp
            | M::Fiadd
            | M::Fisub
            | M::Fisubr
            | M::Fimul
            | M::Fidiv
            | M::Fidivr => {
                let (dst, a, b) = if i.op_count() == 0 {
                    // faddp with no operands: st(1) = st(1) op st(0)
                    (1, self.st(1), self.st(0))
                } else if i.op_count() == 1 {
                    // Memory source: st(0) = st(0) op m
                    let a = self.st(0);
                    let b = match self.fsrc(i, 0) {
                        Some(b) => b,
                        None => bail!(),
                    };
                    (0, a, b)
                } else {
                    let d = match i.op0_kind() {
                        OpKind::Register => sti(i.op0_register()),
                        _ => bail!(),
                    };
                    let a = self.st(d);
                    let b = match self.fsrc(i, 1) {
                        Some(b) => b,
                        None => bail!(),
                    };
                    (d, a, b)
                };
                let r = match m {
                    M::Fadd | M::Faddp | M::Fiadd => self.fbin(BinOp::F64Add, a, b),
                    M::Fsub | M::Fsubp | M::Fisub => self.fbin(BinOp::F64Sub, a, b),
                    M::Fsubr | M::Fsubrp | M::Fisubr => self.fbin(BinOp::F64Sub, b, a),
                    M::Fmul | M::Fmulp | M::Fimul => self.fbin(BinOp::F64Mul, a, b),
                    M::Fdiv | M::Fdivp | M::Fidiv => self.fbin(BinOp::F64Div, a, b),
                    _ => self.fbin(BinOp::F64Div, b, a),
                };
                self.set_st_rounded(dst, r);
                if matches!(
                    m,
                    M::Faddp | M::Fsubp | M::Fsubrp | M::Fmulp | M::Fdivp | M::Fdivrp
                ) {
                    self.fpop();
                }
                let z = self.c32(0);
                self.set_cc(z, C1);
            }
            M::Fchs | M::Fabs | M::Fsqrt | M::Frndint => {
                let v = self.st(0);
                let r = match m {
                    M::Fchs => self.un(UnOp::F64Neg, v),
                    M::Fabs => self.un(UnOp::F64Abs, v),
                    M::Fsqrt => self.un(UnOp::F64Sqrt, v),
                    _ => self.fround(v),
                };
                if m == M::Fsqrt {
                    self.set_st_rounded(0, r);
                } else {
                    self.set_st(0, r);
                }
                let z = self.c32(0);
                self.set_cc(z, C1);
            }
            M::Fcom | M::Fcomp | M::Fucom | M::Fucomp | M::Ficom | M::Ficomp => {
                let a = self.st(0);
                let b = if i.op_count() == 0 {
                    self.st(1)
                } else {
                    match self.fsrc(i, i.op_count() - 1) {
                        Some(b) => b,
                        None => bail!(),
                    }
                };
                let quiet = matches!(m, M::Fucom | M::Fucomp);
                self.set_fcom_cc(a, b, quiet);
                if matches!(m, M::Fcomp | M::Fucomp | M::Ficomp) {
                    self.fpop();
                }
            }
            M::Fcompp | M::Fucompp => {
                let a = self.st(0);
                let b = self.st(1);
                self.set_fcom_cc(a, b, m == M::Fucompp);
                self.fpop();
                self.fpop();
            }
            M::Ftst => {
                let a = self.st(0);
                let z = self.f64c(0.0);
                self.set_fcom_cc(a, z, false);
            }
            M::Fcomi | M::Fcomip | M::Fucomi | M::Fucomip => {
                let a = self.st(0);
                let b = self.st(sti(i.op1_register()));
                let (c0, c2, c3) = self.fcompare(a, b);
                if matches!(m, M::Fcomi | M::Fcomip) {
                    self.emit_to(FPU_SW, Op::Bin(BinOp::I32Or, FPU_SW, c2));
                }
                let p = self.bini(BinOp::I32Shl, c2, 2);
                let z = self.bini(BinOp::I32Shl, c3, 6);
                let e = self.bin(BinOp::I32Or, c0, p);
                let e = self.bin(BinOp::I32Or, e, z);
                self.set_flags_explicit(e);
                let zero = self.c32(0);
                self.set_cc(zero, C1);
                if matches!(m, M::Fcomip | M::Fucomip) {
                    self.fpop();
                }
            }
            M::Fcmovb
            | M::Fcmove
            | M::Fcmovbe
            | M::Fcmovu
            | M::Fcmovnb
            | M::Fcmovne
            | M::Fcmovnbe
            | M::Fcmovnu => {
                let cc = match m {
                    M::Fcmovb => Cc::B,
                    M::Fcmove => Cc::E,
                    M::Fcmovbe => Cc::BE,
                    M::Fcmovu => Cc::P,
                    M::Fcmovnb => Cc::AE,
                    M::Fcmovne => Cc::NE,
                    M::Fcmovnbe => Cc::A,
                    _ => Cc::NP,
                };
                let c = self.cond(cc);
                let a = self.st(0);
                let b = self.st(sti(i.op1_register()));
                let v = self.select(c, b, a);
                let src = sti(i.op_register(i.op_count() - 1));
                let bit = match (self.x87_int[0], self.x87_int[src as usize]) {
                    (IntBit::ClearIf(a), IntBit::ClearIf(b)) => IntBit::ClearIf(a | b),
                    _ => IntBit::Unknown,
                };
                let exact = if bit == CLEAR {
                    Exact::None
                } else {
                    let (dst_exact, dst_valid) = self.read_i64_slot(0);
                    let (src_exact, src_valid) = self.read_i64_slot(src);
                    let shadow = self.select(c, src_exact, dst_exact);
                    let valid = self.select(c, src_valid, dst_valid);
                    Exact::Maybe { shadow, valid, bit }
                };
                self.store_st(0, v);
                self.set_exact(0, exact);
            }
            M::Fxam => {
                let v = self.st(0);
                let bits = self.un(UnOp::I64ReinterpretF64, v);
                let k63 = self.c64(63);
                let sign = self.bin(BinOp::I64ShrU, bits, k63);
                let sign = self.un(UnOp::I32WrapI64, sign);
                let abs = self.un(UnOp::F64Abs, v);
                let inf = self.f64c(f64::INFINITY);
                let is_inf = self.fbin(BinOp::F64Eq, abs, inf);
                let is_nan = self.fbin(BinOp::F64Ne, v, v);
                let zero = self.f64c(0.0);
                let is_zero = self.fbin(BinOp::F64Eq, v, zero);
                // Empty register?
                let tag = self.copy(FPU_TAG);
                let tb = self.bin(BinOp::I32ShrU, tag, FPU_TOP);
                let tb = self.bini(BinOp::I32And, tb, 1);
                let empty = self.is_zero(tb);
                // class: normal C2; inf C2|C0; nan C0; zero C3; empty C3|C0
                let normal = self.c32(C2);
                let infc = self.c32(C2 | C0);
                let nanc = self.c32(C0);
                let zc = self.c32(C3);
                let ec = self.c32(C3 | C0);
                let x = self.select(is_zero, zc, normal);
                let x = self.select(is_inf, infc, x);
                let x = self.select(is_nan, nanc, x);
                let x = self.select(empty, ec, x);
                let s = self.bini(BinOp::I32Shl, sign, 9);
                let x = self.bin(BinOp::I32Or, x, s);
                self.set_cc(x, C0 | C1 | C2 | C3);
            }
            M::Ffree | M::Ffreep => {
                let j = sti(i.op0_register());
                self.clear_i64_valid(j);
                let tag = self.copy(FPU_TAG);
                let keep = self.phys_clear(j);
                let n = self.bin(BinOp::I32And, tag, keep);
                self.emit_to(FPU_TAG, Op::Copy(n));
                if m == M::Ffreep {
                    self.fpop();
                }
            }
            M::Fincstp | M::Fdecstp => {
                let t = if m == M::Fincstp {
                    self.bini(BinOp::I32Add, FPU_TOP, 1)
                } else {
                    self.bini(BinOp::I32Sub, FPU_TOP, 1)
                };
                let t = self.bini(BinOp::I32And, t, 7);
                self.emit_to(FPU_TOP, Op::Copy(t));
                let z = self.c32(0);
                self.set_cc(z, C1);
            }
            M::Fsin | M::Fcos | M::Fptan | M::Fsincos | M::F2xm1 => {
                let v = self.st(0);
                let zero = self.f64c(0.0);
                let op = match m {
                    M::Fsin => MathOp::Sin,
                    M::Fcos => MathOp::Cos,
                    M::Fptan => MathOp::Tan,
                    M::Fsincos => MathOp::Sin,
                    _ => MathOp::Exp2m1,
                };
                let r = self.emit(Ty::F64, Op::Math { op, a: v, b: zero });
                match m {
                    M::Fptan => {
                        self.set_st(0, r);
                        let one = self.f64c(1.0);
                        self.fpush(one);
                    }
                    M::Fsincos => {
                        let c = self.emit(
                            Ty::F64,
                            Op::Math {
                                op: MathOp::Cos,
                                a: v,
                                b: zero,
                            },
                        );
                        self.set_st(0, r);
                        self.fpush(c);
                    }
                    _ => self.set_st(0, r),
                }
                // C2 = 0: the operand was in range.
                let z = self.c32(0);
                self.set_cc(z, C1 | C2);
            }
            M::Fpatan | M::Fyl2x | M::Fyl2xp1 | M::Fscale | M::Fprem | M::Fprem1 => {
                let a = self.st(0);
                let b = self.st(1);
                let zero = self.f64c(0.0);
                match m {
                    M::Fpatan => {
                        let r = self.emit(
                            Ty::F64,
                            Op::Math {
                                op: MathOp::Atan2,
                                a: b,
                                b: a,
                            },
                        );
                        self.set_st(1, r);
                        self.fpop();
                    }
                    M::Fyl2x | M::Fyl2xp1 => {
                        let op = if m == M::Fyl2x {
                            MathOp::Log2
                        } else {
                            MathOp::Log2p1
                        };
                        let l = self.emit(Ty::F64, Op::Math { op, a, b: zero });
                        let r = self.fbin(BinOp::F64Mul, b, l);
                        self.set_st(1, r);
                        self.fpop();
                    }
                    M::Fscale => {
                        let r = self.emit(
                            Ty::F64,
                            Op::Math {
                                op: MathOp::Scale,
                                a,
                                b,
                            },
                        );
                        self.set_st(0, r);
                    }
                    _ => {
                        let op = if m == M::Fprem {
                            MathOp::Fmod
                        } else {
                            MathOp::Remainder
                        };
                        let r = self.emit(Ty::F64, Op::Math { op, a, b });
                        self.set_st(0, r);
                        // Quotient bits: C0 = q2, C3 = q1, C1 = q0; C2 = 0
                        // (reduction complete).
                        // The quotient is exactly (a - r) / b, an integer.
                        let d = self.fbin(BinOp::F64Sub, a, r);
                        let q = self.fbin(BinOp::F64Div, d, b);
                        let q = self.un(UnOp::F64Nearest, q);
                        let q = self.un(UnOp::F64Abs, q);
                        let qi = self.un(UnOp::I64TruncSatF64S, q);
                        let qi = self.un(UnOp::I32WrapI64, qi);
                        let q0 = self.bini(BinOp::I32And, qi, 1);
                        let q1 = self.bini(BinOp::I32ShrU, qi, 1);
                        let q1 = self.bini(BinOp::I32And, q1, 1);
                        let q2 = self.bini(BinOp::I32ShrU, qi, 2);
                        let q2 = self.bini(BinOp::I32And, q2, 1);
                        let b1 = self.bini(BinOp::I32Shl, q0, 9);
                        let b3 = self.bini(BinOp::I32Shl, q1, 14);
                        let b0 = self.bini(BinOp::I32Shl, q2, 8);
                        let t = self.bin(BinOp::I32Or, b1, b3);
                        let t = self.bin(BinOp::I32Or, t, b0);
                        self.set_cc(t, C0 | C1 | C2 | C3);
                    }
                }
            }
            M::Fxtract => {
                let v = self.st(0);
                // exponent = floor(log2|v|) for normal values; significand =
                // v / 2^exponent. Uses the f64 bit pattern.
                let bits = self.un(UnOp::I64ReinterpretF64, v);
                let k52 = self.c64(52);
                let e = self.bin(BinOp::I64ShrU, bits, k52);
                let e = self.un(UnOp::I32WrapI64, e);
                let e = self.bini(BinOp::I32And, e, 0x7ff);
                let e = self.bini(BinOp::I32Sub, e, 1023);
                let ef = self.un(UnOp::F64ConvertI32S, e);
                let mask = self.c64(!(0x7ffu64 << 52));
                let m_ = self.bin(BinOp::I64And, bits, mask);
                let one_exp = self.c64(1023u64 << 52);
                let m_ = self.bin(BinOp::I64Or, m_, one_exp);
                let sig = self.un(UnOp::F64ReinterpretI64, m_);
                self.set_st(0, ef);
                self.fpush(sig);
            }
            M::Fbld => {
                let (a, sp) = self.ea(i);
                let lo = self.emit(
                    Ty::I64,
                    Op::Load {
                        addr: a,
                        mem: self.mem(8, sp),
                    },
                );
                let a8 = self.addr_add(a, 8);
                let hi = self.load(a8, 2, sp);
                let v = self.bcd_value(lo, hi);
                let f = self.un(UnOp::F64ConvertI64S, v);
                self.fpush(f);
                self.set_exact(0, Exact::Known(v));
            }
            M::Fbstp => {
                let v = self.st(0);
                let (exact, valid) = self.read_i64_slot(0);
                let (float_ok, float_neg, float_mag) = self.bcd_parts(v);
                let (exact_ok, exact_neg, exact_mag) = self.bcd_parts_exact(exact);
                let parts = (
                    self.select(valid, exact_ok, float_ok),
                    self.select(valid, exact_neg, float_neg),
                    self.select(valid, exact_mag, float_mag),
                );
                self.store_bcd(i, parts);
                self.fpop();
            }
            M::Fnstenv | M::Fldenv | M::Fnsave | M::Frstor => {
                self.lift_fpu_env(i);
            }
            _ => bail!(),
        }
        if resets_stack {
            self.x87_stack = [None; 8];
            self.x87_int = [IntBit::Unknown; 8];
        }
        let _ = fl::ARITH;
        true
    }

    /// The value of an 80-bit packed-BCD integer. As in BottleShip's v86,
    /// each nibble weighs its decimal place (so a digit above 9 loads as
    /// that weight) and a negative zero loads as zero.
    fn bcd_value(&mut self, lo: V, hi: V) -> V {
        let low = self.emit(Ty::I64, Op::CallHelper(Helper::BcdToBin, vec![lo]));
        let top = self.bini(BinOp::I32And, hi, 0xff);
        let top = self.un(UnOp::I64ExtendI32U, top);
        let top = self.emit(Ty::I64, Op::CallHelper(Helper::BcdToBin, vec![top]));
        let k = self.c64(10_000_000_000_000_000);
        let t = self.bin(BinOp::I64Mul, top, k);
        let mag = self.bin(BinOp::I64Add, t, low);
        let z = self.c64(0);
        let neg = self.bin(BinOp::I64Sub, z, mag);
        let sign = self.bini(BinOp::I32And, hi, 0x8000);
        self.select(sign, neg, mag)
    }

    /// st(0) rounded by the control word, as (in range, negative, magnitude)
    /// for a packed-BCD store. 18 digits stay below 10^18; NaN, infinities
    /// and larger values are out of range. The sign is st(0)'s, so a
    /// negative value that rounds to zero stores negative zero.
    fn bcd_parts(&mut self, v: V) -> (V, V, V) {
        let r = self.fround(v);
        let abs = self.un(UnOp::F64Abs, r);
        let lim = self.f64c(1e18);
        let ok = self.fbin(BinOp::F64Lt, abs, lim);
        let mag = self.un(UnOp::I64TruncSatF64S, abs);
        let bits = self.un(UnOp::I64ReinterpretF64, v);
        let k63 = self.c64(63);
        let s = self.bin(BinOp::I64ShrU, bits, k63);
        let neg = self.un(UnOp::I32WrapI64, s);
        (ok, neg, mag)
    }

    /// `bcd_parts` of an integer the stack holds exactly.
    fn bcd_parts_exact(&mut self, x: V) -> (V, V, V) {
        let k63 = self.c64(63);
        let s = self.bin(BinOp::I64ShrS, x, k63);
        let flip = self.bin(BinOp::I64Xor, x, s);
        let mag = self.bin(BinOp::I64Sub, flip, s);
        let lim = self.c64(1_000_000_000_000_000_000);
        let ok = self.bin(BinOp::I64LtU, mag, lim);
        let sign = self.bin(BinOp::I64ShrU, x, k63);
        let neg = self.un(UnOp::I32WrapI64, sign);
        (ok, neg, mag)
    }

    /// fbstp's store: 18 packed digits and the sign byte, or the packed-BCD
    /// indefinite with the invalid-operation flag when out of range.
    fn store_bcd(&mut self, i: &Instruction, (ok, neg, mag): (V, V, V)) {
        let (a, sp) = self.ea(i);
        let k = self.c64(10_000_000_000_000_000);
        let low = self.bin(BinOp::I64RemU, mag, k);
        let low = self.emit(Ty::I64, Op::CallHelper(Helper::BinToBcd, vec![low]));
        let top = self.bin(BinOp::I64DivU, mag, k);
        let top = self.emit(Ty::I64, Op::CallHelper(Helper::BinToBcd, vec![top]));
        let top = self.un(UnOp::I32WrapI64, top);
        let sign = self.bini(BinOp::I32Shl, neg, 15);
        let hi = self.bin(BinOp::I32Or, top, sign);
        let ind_lo = self.c64(0xc000_0000_0000_0000);
        let ind_hi = self.c32(0xffff);
        let lo = self.select(ok, low, ind_lo);
        let hi = self.select(ok, hi, ind_hi);
        self.effect(Op::Store {
            addr: a,
            val: lo,
            mem: self.mem(8, sp),
        });
        let a8 = self.addr_add(a, 8);
        self.store(a8, hi, 2, sp);
        let invalid = self.is_zero(ok);
        self.emit_to(FPU_SW, Op::Bin(BinOp::I32Or, FPU_SW, invalid));
    }

    /// fnstenv/fldenv (and the register-less parts of fnsave/frstor) using
    /// the 32-bit protected-mode layout.
    fn lift_fpu_env(&mut self, i: &Instruction) {
        use Mnemonic as M;
        let (a, sp) = self.ea(i);
        let store = matches!(i.mnemonic(), M::Fnstenv | M::Fnsave);
        let at = |l: &mut Self, off: u32| l.addr_add(a, off);
        if store {
            let cw = self.bini(BinOp::I32Or, FPU_CW, 0xffff_0000);
            self.store(a, cw, 4, sp);
            let top = self.bini(BinOp::I32Shl, FPU_TOP, 11);
            let sw = self.bini(BinOp::I32And, FPU_SW, !0x3800 & 0xffff);
            let sw = self.bin(BinOp::I32Or, sw, top);
            let sw = self.bini(BinOp::I32Or, sw, 0xffff_0000);
            let p = at(self, 4);
            self.store(p, sw, 4, sp);
            // Full tag word: 11 (empty) or 00 (valid) per physical register.
            let tag = self.copy(FPU_TAG);
            let mut full = self.c32(0xffff_ffff);
            for r in 0..8u32 {
                let b = self.bini(BinOp::I32ShrU, tag, r);
                let b = self.bini(BinOp::I32And, b, 1);
                let m = self.bini(BinOp::I32Mul, b, 3 << (2 * r));
                let inv = self.bini(BinOp::I32Xor, m, u32::MAX);
                full = self.bin(BinOp::I32And, full, inv);
            }
            let p = at(self, 8);
            self.store(p, full, 4, sp);
            let z = self.c32(0);
            for off in [12, 16, 20, 24] {
                let p = at(self, off);
                self.store(p, z, 4, sp);
            }
            if i.mnemonic() == M::Fnsave {
                for r in 0..8u32 {
                    let v = self.st(r);
                    let lo = self.emit(Ty::I64, Op::CallHelper(Helper::F64ToF80Lo, vec![v]));
                    let hi = self.emit(Ty::I32, Op::CallHelper(Helper::F64ToF80Hi, vec![v]));
                    let p = at(self, 28 + r * 10);
                    let mm = self.mem(8, sp);
                    self.effect(Op::Store {
                        addr: p,
                        val: lo,
                        mem: mm,
                    });
                    let p = at(self, 36 + r * 10);
                    self.store(p, hi, 2, sp);
                }
                // fnsave reinitializes the FPU.
                self.emit_to(FPU_CW, Op::Const(0x37f));
                self.emit_to(FPU_SW, Op::Const(0));
                self.emit_to(FPU_TOP, Op::Const(0));
                let z = self.c32(0);
                self.emit_to(FPU_TAG, Op::Copy(z));
                self.emit_to(FPU_I64_VALID, Op::Copy(z));
            }
        } else {
            let cw = self.load(a, 2, sp);
            self.emit_to(FPU_CW, Op::Copy(cw));
            let p = at(self, 4);
            let sw = self.load(p, 2, sp);
            let top = self.bini(BinOp::I32ShrU, sw, 11);
            let top = self.bini(BinOp::I32And, top, 7);
            let sw = self.bini(BinOp::I32And, sw, !0x3800 & 0xffff);
            self.emit_to(FPU_SW, Op::Copy(sw));
            self.emit_to(FPU_TOP, Op::Copy(top));
            let p = at(self, 8);
            let full = self.load(p, 2, sp);
            let mut tag = self.c32(0);
            for r in 0..8u32 {
                let b = self.bini(BinOp::I32ShrU, full, 2 * r);
                let b = self.bini(BinOp::I32And, b, 3);
                let valid = self.bini(BinOp::I32Ne, b, 3);
                let s = self.bini(BinOp::I32Shl, valid, r);
                tag = self.bin(BinOp::I32Or, tag, s);
            }
            self.emit_to(FPU_TAG, Op::Copy(tag));
            let valid = self.i64_valid_mask();
            let valid = self.bin(BinOp::I32And, valid, tag);
            self.emit_to(FPU_I64_VALID, Op::Copy(valid));
            if i.mnemonic() == M::Frstor {
                for r in 0..8u32 {
                    let p = at(self, 28 + r * 10);
                    let mm = self.mem(8, sp);
                    let lo = self.emit(Ty::I64, Op::Load { addr: p, mem: mm });
                    let p = at(self, 36 + r * 10);
                    let hi = self.load(p, 2, sp);
                    let v = self.emit(Ty::F64, Op::CallHelper(Helper::F80ToF64, vec![lo, hi]));
                    self.set_st(r, v);
                }
            }
        }
    }
}

/// Drops the exact-integer work of registers that never hold one when their block is
/// entered. A loop's blocks are lifted before what comes back to them is known, so
/// they are lifted for any state and this follows the states around the loop. `ends`
/// has the state at the end of each x86 block that passes one on.
pub(super) fn drop_int_only(
    f: &mut Function,
    int_only: &[IntOnly],
    ends: impl Fn(usize) -> Option<[IntBit; 8]>,
) {
    if int_only.is_empty() {
        return;
    }
    // The registers known clear at each block's entry; at the function's, none.
    let mut clear = vec![0xffu8; f.blocks.len()];
    clear[0] = 0;
    let mut work: Vec<usize> = (0..f.blocks.len()).rev().collect();
    let mut queued = vec![true; f.blocks.len()];
    while let Some(b) = work.pop() {
        queued[b] = false;
        let known = |bit: &IntBit| matches!(bit, IntBit::ClearIf(regs) if regs & !clear[b] == 0);
        let end = ends(b).map_or(0, |ints| {
            (0..8).fold(0, |mask, i| mask | (known(&ints[i]) as u8) << i)
        });
        for s in f.blocks[b].term.successors() {
            let s = s as usize;
            if clear[s] & !end != 0 {
                clear[s] &= end;
                if !std::mem::replace(&mut queued[s], true) {
                    work.push(s);
                }
            }
        }
    }
    let mut dead: Vec<(BlockId, u32)> = int_only
        .iter()
        .filter(|o| o.regs & !clear[o.x86_block as usize] == 0)
        .map(|o| (o.block, o.inst))
        .collect();
    dead.sort_unstable();
    for of_block in dead.chunk_by(|a, b| a.0 == b.0) {
        let mut dead = of_block.iter().map(|d| d.1).peekable();
        let mut i = 0;
        f.blocks[of_block[0].0 as usize].insts.retain(|_| {
            i += 1;
            dead.next_if_eq(&(i - 1)).is_none()
        });
    }
}
