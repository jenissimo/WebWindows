//! Decimal adjustments and the remaining 8086/286 instructions that 32-bit
//! user code can execute: `daa`, `das`, `aaa`, `aas`, `aam`, `aad`, `salc`,
//! `arpl`, `bound` and `enter` with a nesting level. Flags follow the
//! BottleShip v86 reference: the adjustments define CF and AF, set SF, ZF
//! and PF from AL, and leave OF as it was.

use iced_x86::{Code, Instruction, Mnemonic, OpKind, Register};

use super::Lifter;
use crate::abi::{fault, flags as fl};
use crate::ir::*;

impl<'a> Lifter<'a> {
    /// SF, ZF and PF of an 8-bit result.
    fn szp8(&mut self, v: V) -> V {
        let z = self.is_zero(v);
        let zf = self.bini(BinOp::I32Shl, z, 6);
        let sf = self.bini(BinOp::I32And, v, fl::SF);
        let pop = self.un(UnOp::I32Popcnt, v);
        let even = self.bini(BinOp::I32And, pop, 1);
        let even = self.bini(BinOp::I32Xor, even, 1);
        let pf = self.bini(BinOp::I32Shl, even, 2);
        let t = self.bin(BinOp::I32Or, zf, sf);
        self.bin(BinOp::I32Or, t, pf)
    }

    /// Low-nibble test shared by the decimal adjustments: AL & 15 > 9 or AF.
    fn low_digit_carry(&mut self, al: V, e: V) -> V {
        let lo = self.bini(BinOp::I32And, al, 15);
        let big = self.bini(BinOp::I32GtU, lo, 9);
        let af = self.bini(BinOp::I32ShrU, e, 4);
        let af = self.bini(BinOp::I32And, af, 1);
        self.bin(BinOp::I32Or, big, af)
    }

    pub(super) fn lift_legacy(&mut self, i: &Instruction) -> bool {
        use Mnemonic as M;
        match i.mnemonic() {
            M::Daa | M::Das => {
                let sub = i.mnemonic() == M::Das;
                let al = self.read_reg(Register::AL);
                let e = self.eflags();
                let cf = self.bini(BinOp::I32And, e, 1);
                let c1 = self.low_digit_carry(al, e);
                let op = if sub { BinOp::I32Sub } else { BinOp::I32Add };
                let adj = self.bini(op, al, 6);
                let al1 = self.select(c1, adj, al);
                // das: the low adjustment borrows when AL < 6.
                let cf1 = if sub {
                    let borrow = self.bini(BinOp::I32LtU, al, 6);
                    let b = self.bin(BinOp::I32Or, cf, borrow);
                    let z = self.c32(0);
                    self.select(c1, b, z)
                } else {
                    self.c32(0)
                };
                let big = self.bini(BinOp::I32GtU, al, 0x99);
                let c2 = self.bin(BinOp::I32Or, big, cf);
                let adj = self.bini(op, al1, 0x60);
                let al2 = self.select(c2, adj, al1);
                let al2 = self.bini(BinOp::I32And, al2, 0xff);
                self.write_reg(Register::AL, al2);
                let cf = self.bin(BinOp::I32Or, cf1, c2);
                let af = self.bini(BinOp::I32Shl, c1, 4);
                let of = self.bini(BinOp::I32And, e, fl::OF);
                let szp = self.szp8(al2);
                let t = self.bin(BinOp::I32Or, cf, af);
                let t = self.bin(BinOp::I32Or, t, of);
                let t = self.bin(BinOp::I32Or, t, szp);
                self.set_flags_explicit(t);
            }
            M::Aaa | M::Aas => {
                let op = if i.mnemonic() == M::Aas {
                    BinOp::I32Sub
                } else {
                    BinOp::I32Add
                };
                let al = self.read_reg(Register::AL);
                let e = self.eflags();
                let c = self.low_digit_carry(al, e);
                // AX ± 6, then AH ± 1 (a carry out of AL reaches AH too).
                let ax = self.read_reg(Register::AX);
                let a = self.bini(op, ax, 6);
                let a = self.bini(op, a, 0x100);
                let ax = self.select(c, a, ax);
                let hi = self.bini(BinOp::I32And, ax, 0xff00);
                let lo = self.bini(BinOp::I32And, ax, 0x0f);
                let ax = self.bin(BinOp::I32Or, hi, lo);
                self.write_reg(Register::AX, ax);
                let keep = self.bini(BinOp::I32And, e, !(fl::CF | fl::AF) & fl::ARITH);
                let af = self.bini(BinOp::I32Shl, c, 4);
                let t = self.bin(BinOp::I32Or, keep, c);
                let t = self.bin(BinOp::I32Or, t, af);
                self.set_flags_explicit(t);
            }
            M::Aam => {
                let base = i.immediate8() as u32;
                if base == 0 {
                    self.terminate(Term::Fault {
                        code: fault::INTEGER_DIVIDE_BY_ZERO,
                        eip: self.eip,
                    });
                    return false;
                }
                let al = self.read_reg(Register::AL);
                let q = self.bini(BinOp::I32DivU, al, base);
                let r = self.bini(BinOp::I32RemU, al, base);
                let hi = self.bini(BinOp::I32Shl, q, 8);
                let ax = self.bin(BinOp::I32Or, hi, r);
                self.write_reg(Register::AX, ax);
                let t = self.szp8(r);
                self.set_flags_explicit(t);
            }
            M::Aad => {
                let base = i.immediate8() as u32;
                let al = self.read_reg(Register::AL);
                let ah = self.read_reg(Register::AH);
                let m = self.bini(BinOp::I32Mul, ah, base);
                let s = self.bin(BinOp::I32Add, al, m);
                let s = self.bini(BinOp::I32And, s, 0xff);
                self.write_reg(Register::AX, s);
                let t = self.szp8(s);
                self.set_flags_explicit(t);
            }
            M::Salc => {
                let e = self.eflags();
                let cf = self.bini(BinOp::I32And, e, 1);
                let z = self.c32(0);
                let v = self.bin(BinOp::I32Sub, z, cf);
                self.write_reg(Register::AL, v);
            }
            M::Arpl => {
                // A register destination is the low word of the register iced names.
                let reg =
                    (i.op0_kind() == OpKind::Register).then(|| i.op0_register().full_register32());
                let dst = match reg {
                    Some(r) => {
                        let full = self.read_reg(r);
                        self.bini(BinOp::I32And, full, 0xffff)
                    }
                    None => {
                        let d = self.loc(i, 0);
                        self.read(d, 16)
                    }
                };
                let src = self.read_reg(i.op1_register());
                let drpl = self.bini(BinOp::I32And, dst, 3);
                let srpl = self.bini(BinOp::I32And, src, 3);
                let raise = self.bin(BinOp::I32LtU, drpl, srpl);
                let sel = self.bini(BinOp::I32And, dst, 0xfffc);
                let up = self.bin(BinOp::I32Or, sel, srpl);
                let v = self.select(raise, up, dst);
                match reg {
                    Some(r) => {
                        let full = self.read_reg(r);
                        let hi = self.bini(BinOp::I32And, full, 0xffff_0000);
                        let n = self.bin(BinOp::I32Or, hi, v);
                        self.write_reg(r, n);
                    }
                    None => {
                        let d = self.loc(i, 0);
                        self.write(d, v, 16);
                    }
                }
                let e = self.eflags();
                let keep = self.bini(BinOp::I32And, e, !fl::ZF & fl::ARITH);
                let zf = self.bini(BinOp::I32Shl, raise, 6);
                let t = self.bin(BinOp::I32Or, keep, zf);
                self.set_flags_explicit(t);
            }
            M::Bound => {
                if i.op1_kind() != OpKind::Memory {
                    self.terminate(Term::Fault {
                        code: fault::ILLEGAL_INSTRUCTION,
                        eip: self.eip,
                    });
                    return false;
                }
                let r = i.op0_register();
                let w = r.size() as u32 * 8;
                let idx = self.read_reg(r);
                let idx = self.sext(idx, w);
                let (a, sp) = self.ea(i);
                let mut m = self.mem(w / 8, sp);
                m.signed = true;
                let lo = self.emit(Ty::I32, Op::Load { addr: a, mem: m });
                let a2 = self.addr_add(a, w / 8);
                let hi = self.emit(Ty::I32, Op::Load { addr: a2, mem: m });
                let below = self.bin(BinOp::I32LtS, idx, lo);
                let above = self.bin(BinOp::I32GtS, idx, hi);
                let out = self.bin(BinOp::I32Or, below, above);
                self.fault_if(out, fault::ARRAY_BOUNDS_EXCEEDED, idx);
            }
            M::Enter => {
                let size = i.immediate16() as u64;
                let level = i.immediate8_2nd() as u32 & 31;
                let sz = if i.code() == Code::Enterw_imm16_imm8 {
                    2
                } else {
                    4
                };
                let ebp = self.copy(EBP);
                self.push_val(ebp, sz);
                let frame = self.copy(ESP);
                let mut bp = ebp;
                for _ in 1..level {
                    bp = self.aopi(BinOp::I32Sub, bp, sz as u64);
                    let v = self.load(bp, sz, Space::Trusted);
                    self.push_val(v, sz);
                }
                self.push_val(frame, sz);
                if sz == 2 {
                    self.write_reg(Register::BP, frame);
                } else {
                    self.set_gpr(EBP, frame);
                }
                let s = self.aopi(BinOp::I32Sub, ESP, size);
                self.set_gpr(ESP, s);
            }
            _ => unreachable!("not a legacy instruction"),
        }
        true
    }
}
