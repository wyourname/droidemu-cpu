//! Native baseline-SSE2 lowering for AArch64 scalar FP conversions/compares/FMA
//! and high-frequency NEON SIMD operations.
//!
//! Uses only baseline x86-64 / SSE2 instructions (guaranteed on every x86-64
//! host without CPUID gating) and scratch registers (`RAX`, `RCX`, `RDX`,
//! `XMM0..XMM2`), keeping the intra-block GP register cache (`R15`, `R8..R11`)
//! live across every instruction.

use crate::decoder::A64Inst;
use crate::ir::Width;
use crate::jit::abi::offsets;
use crate::jit::x64_asm::{Cond, Reg, Xmm};

use super::A64Lowerer;

const SSE2_PUNPCKLBW: u8 = 0x60;
const SSE2_PUNPCKLWD: u8 = 0x61;
const SSE2_PUNPCKLDQ: u8 = 0x62;
const SSE2_PCMPGTB: u8 = 0x64;
const SSE2_PCMPGTW: u8 = 0x65;
const SSE2_PCMPGTD: u8 = 0x66;
const SSE2_PACKUSWB: u8 = 0x67;
const SSE2_PUNPCKHBW: u8 = 0x68;
const SSE2_PUNPCKHWD: u8 = 0x69;
const SSE2_PUNPCKHDQ: u8 = 0x6A;
const SSE2_PACKSSDW: u8 = 0x6B;
const SSE2_PUNPCKLQDQ: u8 = 0x6C;
const SSE2_PUNPCKHQDQ: u8 = 0x6D;
const SSE2_PSLL_W: u8 = 0x71;
const SSE2_PSLL_D: u8 = 0x72;
const SSE2_PSLL_Q: u8 = 0x73;
const SSE2_PCMPEQB: u8 = 0x74;
const SSE2_PCMPEQW: u8 = 0x75;
const SSE2_PCMPEQD: u8 = 0x76;
const SSE2_PADDQ: u8 = 0xD4;
const SSE2_PAND: u8 = 0xDB;
const SSE2_PANDN: u8 = 0xDF;
const SSE2_POR: u8 = 0xEB;
const SSE2_PXOR: u8 = 0xEF;
const SSE2_PSUBB: u8 = 0xF8;
const SSE2_PSUBW: u8 = 0xF9;
const SSE2_PSUBD: u8 = 0xFA;
const SSE2_PSUBQ: u8 = 0xFB;
const SSE2_PADDB: u8 = 0xFC;
const SSE2_PADDW: u8 = 0xFD;
const SSE2_PADDD: u8 = 0xFE;

fn expand_fp_imm_f64(imm8: u8) -> f64 {
    let sign = if imm8 >> 7 != 0 { -1.0 } else { 1.0 };
    let exponent = (((!(imm8 >> 6) & 1) << 2) | ((imm8 >> 4) & 0x3)) as i32 - 3;
    let mantissa = (imm8 & 0xF) as f64;
    sign * 2.0f64.powi(exponent) * (1.0 + mantissa / 16.0)
}

fn expand_simd_movi_imm64(op: u8, cmode: u8, imm8: u8) -> u64 {
    match (op, cmode) {
        (0..=1, 0..=7) => {
            let lane = u32::from(imm8) << ((cmode >> 1) * 8);
            u64::from(lane) | (u64::from(lane) << 32)
        }
        (0..=1, 8..=11) => {
            let lane = u16::from(imm8) << (((cmode >> 1) - 4) * 8);
            u64::from(lane) * 0x0001_0001_0001_0001
        }
        (0..=1, 12) => {
            let lane = (u32::from(imm8) << 8) | 0xFF;
            u64::from(lane) | (u64::from(lane) << 32)
        }
        (0..=1, 13) => {
            let lane = (u32::from(imm8) << 16) | 0xFFFF;
            u64::from(lane) | (u64::from(lane) << 32)
        }
        (0, 14) => u64::from(imm8) * 0x0101_0101_0101_0101,
        (1, 14) => {
            let mut mask = 0u64;
            for bit in 0..8 {
                if (imm8 >> bit) & 1 != 0 {
                    mask |= 0xFFu64 << (bit * 8);
                }
            }
            mask
        }
        _ => unreachable!("decoder only produces valid AdvSIMD modified immediate cmode"),
    }
}

impl A64Lowerer {
    #[inline(always)]
    fn load_vreg_q(&mut self, dst: Xmm, reg: u8, q: u8) {
        let off = Self::vreg_offset(reg);
        if q == 1 {
            self.a.movdqu_xmm_rm(dst, Reg::Rbx, off);
        } else {
            self.a.movq_xmm_rm(dst, Reg::Rbx, off);
        }
    }

    #[inline(always)]
    fn store_vreg_q(&mut self, rd: u8, q: u8, src: Xmm) {
        let off = Self::vreg_offset(rd);
        if q == 1 {
            self.a.movdqu_mr_xmm(Reg::Rbx, off, src);
        } else {
            self.a.movq_mr_xmm(Reg::Rbx, off, src);
            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
        }
    }

    fn broadcast_u64_to_xmm(&mut self, dst: Xmm, val: u64) {
        self.a.mov_ri64(Reg::Rax, val);
        self.a.movq_xmm_r64(dst, Reg::Rax);
        self.a.sse2_rr(SSE2_PUNPCKLQDQ, dst, dst);
    }

    /// Lower scalar FP and NEON SIMD instructions. Returns `true` if handled
    /// natively, `false` to fall back to `emit_fallback_op`.
    pub(super) fn try_lower_fp_simd(&mut self, inst: &A64Inst) -> bool {
        match inst {
            // ===== Scalar FP =====
            A64Inst::FmovImm { rd, imm8, is_64 } => {
                let val = expand_fp_imm_f64(*imm8);
                let off = Self::vreg_offset(*rd);
                if *is_64 {
                    self.a.mov_ri64(Reg::Rax, val.to_bits());
                    self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
                } else {
                    self.a.mov_ri32(Reg::Rax, (val as f32).to_bits());
                    self.a.mov32_mr(Reg::Rbx, off, Reg::Rax);
                }
                true
            }
            A64Inst::Fmadd {
                rd,
                rn,
                rm,
                ra,
                is_64,
            } => {
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                self.a.scalar_fp_rr(*is_64, 0x59, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*ra));
                self.a.scalar_fp_rr(*is_64, 0x58, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .mov_scalar_mr_xmm(*is_64, Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                true
            }
            A64Inst::Fmsub {
                rd,
                rn,
                rm,
                ra,
                is_64,
            } => {
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                self.a.scalar_fp_rr(*is_64, 0x59, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*ra));
                self.a.scalar_fp_rr(*is_64, 0x5C, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .mov_scalar_mr_xmm(*is_64, Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                true
            }
            A64Inst::Fcmp { rn, rm, is_64 } => {
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                self.emit_fcmp_flags(*is_64, false);
                true
            }
            A64Inst::Fcmpe { rn, rm, is_64 } => {
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                self.emit_fcmp_flags(*is_64, true);
                true
            }
            A64Inst::FcmpImm {
                rn,
                is_64,
                signaling,
            } => {
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.a.sse2_rr(SSE2_PXOR, Xmm::Xmm1, Xmm::Xmm1);
                self.emit_fcmp_flags(*is_64, *signaling);
                true
            }
            A64Inst::Fcsel {
                rd,
                rn,
                rm,
                cond,
                is_64,
            } => {
                let take_rn = self.a.new_label();
                let done = self.a.new_label();
                self.a.emit_jcc_arm(*cond, take_rn);
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rm));
                self.a.jmp(done);
                self.a.bind(take_rn);
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.a.bind(done);
                self.a
                    .mov_scalar_mr_xmm(*is_64, Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                true
            }
            A64Inst::Fcvt {
                rd,
                rn,
                src_is_64,
                dst_is_64,
            } => {
                self.a
                    .mov_scalar_xmm_rm(*src_is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                if *src_is_64 != *dst_is_64 {
                    self.a.cvt_scalar_fp_rr(*src_is_64, Xmm::Xmm0, Xmm::Xmm0);
                }
                self.a
                    .mov_scalar_mr_xmm(*dst_is_64, Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                true
            }
            A64Inst::Scvtf {
                rd,
                rn,
                int_width,
                fp_is_64,
            } => {
                let int_is_64 = matches!(int_width, Width::W64);
                if int_is_64 {
                    self.load_gp(Reg::Rax, *rn);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                }
                self.a.cvtsi2fp_r(*fp_is_64, int_is_64, Xmm::Xmm0, Reg::Rax);
                self.a
                    .mov_scalar_mr_xmm(*fp_is_64, Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                true
            }
            A64Inst::Ucvtf {
                rd,
                rn,
                int_width,
                fp_is_64,
            } => {
                match int_width {
                    Width::W32 => {
                        // Zero-extended u32 fits exactly in signed i64.
                        self.load_gp32(Reg::Rax, *rn);
                        self.a.cvtsi2fp_r(*fp_is_64, true, Xmm::Xmm0, Reg::Rax);
                    }
                    Width::W64 => {
                        self.load_gp(Reg::Rax, *rn);
                        let high = self.a.new_label();
                        let done = self.a.new_label();
                        self.a.test_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cond::S, high);
                        self.a.cvtsi2fp_r(*fp_is_64, true, Xmm::Xmm0, Reg::Rax);
                        self.a.jmp(done);
                        self.a.bind(high);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rax, 1);
                        self.a.and32_ri32(Reg::Rcx, 1);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.cvtsi2fp_r(*fp_is_64, true, Xmm::Xmm0, Reg::Rax);
                        self.a.scalar_fp_rr(*fp_is_64, 0x58, Xmm::Xmm0, Xmm::Xmm0);
                        self.a.bind(done);
                    }
                }
                self.a
                    .mov_scalar_mr_xmm(*fp_is_64, Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                true
            }
            A64Inst::Fcvtzs {
                rd,
                rn,
                int_width,
                fp_is_64,
            } => {
                self.emit_fcvtzs(*rd, *rn, *int_width, *fp_is_64);
                true
            }
            A64Inst::Fcvtzu {
                rd,
                rn,
                int_width,
                fp_is_64,
            } => {
                self.emit_fcvtzu(*rd, *rn, *int_width, *fp_is_64);
                true
            }

            // ===== NEON Immediate Moves & Bitwise =====
            A64Inst::SimdMovi {
                rd,
                q,
                op,
                cmode,
                imm8,
            } => {
                let imm64 = expand_simd_movi_imm64(*op, *cmode, *imm8);
                let off = Self::vreg_offset(*rd);
                match (*op, *cmode) {
                    (0, 0..=11) if cmode & 1 == 1 => {
                        self.a.mov_ri64(Reg::Rcx, imm64);
                        self.a.mov_rm(Reg::Rax, Reg::Rbx, off);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
                        if *q == 1 {
                            self.a.mov_rm(Reg::Rax, Reg::Rbx, off + 8);
                            self.a.or_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr(Reg::Rbx, off + 8, Reg::Rax);
                        } else {
                            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
                        }
                    }
                    (1, 0..=11) if cmode & 1 == 1 => {
                        self.a.mov_ri64(Reg::Rcx, !imm64);
                        self.a.mov_rm(Reg::Rax, Reg::Rbx, off);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
                        if *q == 1 {
                            self.a.mov_rm(Reg::Rax, Reg::Rbx, off + 8);
                            self.a.and_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr(Reg::Rbx, off + 8, Reg::Rax);
                        } else {
                            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
                        }
                    }
                    (1, 0..=13) => {
                        self.a.mov_ri64(Reg::Rax, !imm64);
                        self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
                        if *q == 1 {
                            self.a.mov_mr(Reg::Rbx, off + 8, Reg::Rax);
                        } else {
                            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
                        }
                    }
                    _ => {
                        self.a.mov_ri64(Reg::Rax, imm64);
                        self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
                        if *q == 1 {
                            self.a.mov_mr(Reg::Rbx, off + 8, Reg::Rax);
                        } else {
                            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
                        }
                    }
                }
                true
            }
            A64Inst::SimdFmovImm { rd, q, imm8, is_64 } => {
                let bits = if *is_64 {
                    expand_fp_imm_f64(*imm8).to_bits()
                } else {
                    let lane = u64::from((expand_fp_imm_f64(*imm8) as f32).to_bits());
                    lane | (lane << 32)
                };
                let off = Self::vreg_offset(*rd);
                self.a.mov_ri64(Reg::Rax, bits);
                self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
                if *q == 1 {
                    self.a.mov_mr(Reg::Rbx, off + 8, Reg::Rax);
                } else {
                    self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
                }
                true
            }
            A64Inst::SimdOrr { rd, rn, rm, q } => {
                if *rn == *rm {
                    if *q == 1 {
                        self.a
                            .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                        self.a
                            .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                    } else {
                        self.a.mov_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(*rn));
                        self.a.mov_mr(Reg::Rbx, Self::vreg_offset(*rd), Reg::Rax);
                        self.a.mov64_mi32(Reg::Rbx, Self::vreg_offset(*rd) + 8, 0);
                    }
                } else if *q == 1 {
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                    self.a.sse2_rr(SSE2_POR, Xmm::Xmm0, Xmm::Xmm1);
                    self.a
                        .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                } else {
                    self.a.mov_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a.mov_rm(Reg::Rcx, Reg::Rbx, Self::vreg_offset(*rm));
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_mr(Reg::Rbx, Self::vreg_offset(*rd), Reg::Rax);
                    self.a.mov64_mi32(Reg::Rbx, Self::vreg_offset(*rd) + 8, 0);
                }
                true
            }
            A64Inst::SimdEor { rd, rn, rm, q } => {
                if *rn == *rm {
                    let off = Self::vreg_offset(*rd);
                    self.a.mov64_mi32(Reg::Rbx, off, 0);
                    self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
                } else if *q == 1 {
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                    self.a.sse2_rr(SSE2_PXOR, Xmm::Xmm0, Xmm::Xmm1);
                    self.a
                        .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                } else {
                    self.a.mov_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a.mov_rm(Reg::Rcx, Reg::Rbx, Self::vreg_offset(*rm));
                    self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_mr(Reg::Rbx, Self::vreg_offset(*rd), Reg::Rax);
                    self.a.mov64_mi32(Reg::Rbx, Self::vreg_offset(*rd) + 8, 0);
                }
                true
            }
            A64Inst::SimdAnd { rd, rn, rm, q } => {
                if *q == 1 {
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                    self.a.sse2_rr(SSE2_PAND, Xmm::Xmm0, Xmm::Xmm1);
                    self.a
                        .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                } else {
                    self.a.mov_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a.mov_rm(Reg::Rcx, Reg::Rbx, Self::vreg_offset(*rm));
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_mr(Reg::Rbx, Self::vreg_offset(*rd), Reg::Rax);
                    self.a.mov64_mi32(Reg::Rbx, Self::vreg_offset(*rd) + 8, 0);
                }
                true
            }
            A64Inst::SimdBic { rd, rn, rm, q } => {
                // Rd = Rn & !Rm -> pandn(Rm, Rn) = (!Rm) & Rn
                self.load_vreg_q(Xmm::Xmm0, *rm, *q);
                self.load_vreg_q(Xmm::Xmm1, *rn, *q);
                self.a.sse2_rr(SSE2_PANDN, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }
            A64Inst::SimdOrn { rd, rn, rm, q } => {
                // Rd = Rn | !Rm
                self.load_vreg_q(Xmm::Xmm0, *rm, *q);
                self.a.sse2_rr(SSE2_PCMPEQD, Xmm::Xmm1, Xmm::Xmm1);
                self.a.sse2_rr(SSE2_PXOR, Xmm::Xmm0, Xmm::Xmm1);
                self.load_vreg_q(Xmm::Xmm1, *rn, *q);
                self.a.sse2_rr(SSE2_POR, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }
            A64Inst::SimdNot { rd, rn, q } => {
                self.load_vreg_q(Xmm::Xmm0, *rn, *q);
                self.a.sse2_rr(SSE2_PCMPEQD, Xmm::Xmm1, Xmm::Xmm1);
                self.a.sse2_rr(SSE2_PXOR, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }
            A64Inst::SimdBsl { rd, rn, rm, q } => {
                // Rd = (Rn & Rd) | (Rm & !Rd)
                self.emit_bitwise_select(*rd, *rd, *rn, *rm, *q);
                true
            }
            A64Inst::SimdBit { rd, rn, rm, q } => {
                // Rd = (Rn & Rm) | (Rd & !Rm)
                self.emit_bitwise_select(*rd, *rm, *rn, *rd, *q);
                true
            }
            A64Inst::SimdBif { rd, rn, rm, q } => {
                // Rd = (Rd & Rm) | (Rn & !Rm)
                self.emit_bitwise_select(*rd, *rm, *rd, *rn, *q);
                true
            }

            // ===== NEON Integer Add/Sub & Compare =====
            A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            } if *size <= 3 => {
                let opcode = match size {
                    0 => SSE2_PADDB,
                    1 => SSE2_PADDW,
                    2 => SSE2_PADDD,
                    _ => SSE2_PADDQ,
                };
                self.load_vreg_q(Xmm::Xmm0, *rn, *q);
                self.load_vreg_q(Xmm::Xmm1, *rm, *q);
                self.a.sse2_rr(opcode, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }
            A64Inst::SimdSub {
                rd,
                rn,
                rm,
                q,
                size,
            } if *size <= 3 => {
                let opcode = match size {
                    0 => SSE2_PSUBB,
                    1 => SSE2_PSUBW,
                    2 => SSE2_PSUBD,
                    _ => SSE2_PSUBQ,
                };
                self.load_vreg_q(Xmm::Xmm0, *rn, *q);
                self.load_vreg_q(Xmm::Xmm1, *rm, *q);
                self.a.sse2_rr(opcode, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }
            A64Inst::SimdCmeq {
                rd,
                rn,
                rm,
                q,
                size,
            } if *size <= 2 => {
                let opcode = match size {
                    0 => SSE2_PCMPEQB,
                    1 => SSE2_PCMPEQW,
                    _ => SSE2_PCMPEQD,
                };
                self.load_vreg_q(Xmm::Xmm0, *rn, *q);
                self.load_vreg_q(Xmm::Xmm1, *rm, *q);
                self.a.sse2_rr(opcode, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }
            A64Inst::SimdCmgt {
                rd,
                rn,
                rm,
                q,
                size,
            } if *size <= 2 => {
                let opcode = match size {
                    0 => SSE2_PCMPGTB,
                    1 => SSE2_PCMPGTW,
                    _ => SSE2_PCMPGTD,
                };
                self.load_vreg_q(Xmm::Xmm0, *rn, *q);
                self.load_vreg_q(Xmm::Xmm1, *rm, *q);
                self.a.sse2_rr(opcode, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(*rd, *q, Xmm::Xmm0);
                true
            }

            // ===== NEON Vector FP =====
            A64Inst::SimdFadd {
                rd,
                rn,
                rm,
                q,
                size,
            } => self.emit_simd_fp(*rd, *rn, *rm, *q, *size, 0x58),
            A64Inst::SimdFsub {
                rd,
                rn,
                rm,
                q,
                size,
            } => self.emit_simd_fp(*rd, *rn, *rm, *q, *size, 0x5C),
            A64Inst::SimdFmul {
                rd,
                rn,
                rm,
                q,
                size,
            } => self.emit_simd_fp(*rd, *rn, *rm, *q, *size, 0x59),
            A64Inst::SimdFdiv {
                rd,
                rn,
                rm,
                q,
                size,
            } => self.emit_simd_fp(*rd, *rn, *rm, *q, *size, 0x5E),

            // ===== NEON Element Moves / Insert / Duplicate =====
            A64Inst::SimdUmov {
                rd, rn, size, idx, ..
            } if *size <= 3 && (usize::from(*idx) + 1) * (1usize << size) <= 16 => {
                let off = Self::vreg_offset(*rn) + (i32::from(*idx) << size);
                match size {
                    0 => self.a.movzx8_rm(Reg::Rax, Reg::Rbx, off),
                    1 => self.a.movzx16_rm(Reg::Rax, Reg::Rbx, off),
                    2 => self.a.mov32_rm(Reg::Rax, Reg::Rbx, off),
                    _ => self.a.mov_rm(Reg::Rax, Reg::Rbx, off),
                }
                self.store_gp(*rd, Reg::Rax);
                true
            }
            A64Inst::SimdSmov {
                rd,
                rn,
                q,
                size,
                idx,
            } if *size <= 2 && (usize::from(*idx) + 1) * (1usize << size) <= 16 => {
                let off = Self::vreg_offset(*rn) + (i32::from(*idx) << size);
                match size {
                    0 => self.a.movsx8_rm(Reg::Rax, Reg::Rbx, off),
                    1 => self.a.movsx16_rm(Reg::Rax, Reg::Rbx, off),
                    _ => self.a.movsx32_rm(Reg::Rax, Reg::Rbx, off),
                }
                if *q == 1 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                true
            }
            A64Inst::SimdIns {
                rd, rn, size, idx, ..
            } if *size <= 3 && (usize::from(*idx) + 1) * (1usize << size) <= 16 => {
                self.load_gp(Reg::Rax, *rn);
                let off = Self::vreg_offset(*rd) + (i32::from(*idx) << size);
                match size {
                    0 => self.a.mov8_mr(Reg::Rbx, off, Reg::Rax),
                    1 => self.a.mov16_mr(Reg::Rbx, off, Reg::Rax),
                    2 => self.a.mov32_mr(Reg::Rbx, off, Reg::Rax),
                    _ => self.a.mov_mr(Reg::Rbx, off, Reg::Rax),
                }
                true
            }
            A64Inst::SimdInsElem {
                rd,
                rn,
                size,
                dst_idx,
                src_idx,
            } if *size <= 3
                && (usize::from(*dst_idx) + 1) * (1usize << size) <= 16
                && (usize::from(*src_idx) + 1) * (1usize << size) <= 16 =>
            {
                let src_off = Self::vreg_offset(*rn) + (i32::from(*src_idx) << size);
                let dst_off = Self::vreg_offset(*rd) + (i32::from(*dst_idx) << size);
                match size {
                    0 => {
                        self.a.movzx8_rm(Reg::Rax, Reg::Rbx, src_off);
                        self.a.mov8_mr(Reg::Rbx, dst_off, Reg::Rax);
                    }
                    1 => {
                        self.a.movzx16_rm(Reg::Rax, Reg::Rbx, src_off);
                        self.a.mov16_mr(Reg::Rbx, dst_off, Reg::Rax);
                    }
                    2 => {
                        self.a.mov32_rm(Reg::Rax, Reg::Rbx, src_off);
                        self.a.mov32_mr(Reg::Rbx, dst_off, Reg::Rax);
                    }
                    _ => {
                        self.a.mov_rm(Reg::Rax, Reg::Rbx, src_off);
                        self.a.mov_mr(Reg::Rbx, dst_off, Reg::Rax);
                    }
                }
                true
            }
            A64Inst::SimdDup { rd, rn, q, size } if *size <= 3 => {
                self.load_gp(Reg::Rax, *rn);
                self.emit_dup_from_rax(*rd, *q, *size);
                true
            }
            A64Inst::SimdDupElem {
                rd,
                rn,
                q,
                size,
                idx,
                scalar,
            } if *size <= 3 && (usize::from(*idx) + 1) * (1usize << size) <= 16 => {
                let src_off = Self::vreg_offset(*rn) + (i32::from(*idx) << size);
                match size {
                    0 => self.a.movzx8_rm(Reg::Rax, Reg::Rbx, src_off),
                    1 => self.a.movzx16_rm(Reg::Rax, Reg::Rbx, src_off),
                    2 => self.a.mov32_rm(Reg::Rax, Reg::Rbx, src_off),
                    _ => self.a.mov_rm(Reg::Rax, Reg::Rbx, src_off),
                }
                if *scalar {
                    let dst_off = Self::vreg_offset(*rd);
                    self.a.mov_mr(Reg::Rbx, dst_off, Reg::Rax);
                    self.a.mov64_mi32(Reg::Rbx, dst_off + 8, 0);
                } else {
                    self.emit_dup_from_rax(*rd, *q, *size);
                }
                true
            }

            // ===== NEON Permute: EXT, ZIP, UZP, REV =====
            A64Inst::SimdExt {
                rd,
                rn,
                rm,
                q,
                imm4,
            } if *imm4 < if *q == 1 { 16 } else { 8 } => {
                if *q == 1 {
                    if *imm4 == 0 {
                        self.a
                            .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                    } else {
                        self.a
                            .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                        self.a.sse2_shift_ri(SSE2_PSLL_Q, 3, Xmm::Xmm0, *imm4);
                        self.a
                            .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                        self.a.sse2_shift_ri(SSE2_PSLL_Q, 7, Xmm::Xmm1, 16 - *imm4);
                        self.a.sse2_rr(SSE2_POR, Xmm::Xmm0, Xmm::Xmm1);
                    }
                    self.a
                        .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                } else {
                    self.a.mov_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(*rn));
                    if *imm4 != 0 {
                        self.a.shr_ri(Reg::Rax, *imm4 * 8);
                        self.a.mov_rm(Reg::Rcx, Reg::Rbx, Self::vreg_offset(*rm));
                        self.a.shl_ri(Reg::Rcx, (8 - *imm4) * 8);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                    }
                    let dst_off = Self::vreg_offset(*rd);
                    self.a.mov_mr(Reg::Rbx, dst_off, Reg::Rax);
                    self.a.mov64_mi32(Reg::Rbx, dst_off + 8, 0);
                }
                true
            }
            A64Inst::SimdZip {
                rd,
                rn,
                rm,
                q,
                size,
                part,
            } if (*part == 1 || *part == 2)
                && ((*q == 1 && *size <= 3) || (*q == 0 && *size <= 2)) =>
            {
                if *q == 1 {
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a
                        .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                    let opcode = match (*part, *size) {
                        (1, 0) => SSE2_PUNPCKLBW,
                        (1, 1) => SSE2_PUNPCKLWD,
                        (1, 2) => SSE2_PUNPCKLDQ,
                        (1, _) => SSE2_PUNPCKLQDQ,
                        (_, 0) => SSE2_PUNPCKHBW,
                        (_, 1) => SSE2_PUNPCKHWD,
                        (_, 2) => SSE2_PUNPCKHDQ,
                        (_, _) => SSE2_PUNPCKHQDQ,
                    };
                    self.a.sse2_rr(opcode, Xmm::Xmm0, Xmm::Xmm1);
                    self.a
                        .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(*rd), Xmm::Xmm0);
                } else {
                    self.a
                        .movq_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                    self.a
                        .movq_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(*rm));
                    let opcode = match *size {
                        0 => SSE2_PUNPCKLBW,
                        1 => SSE2_PUNPCKLWD,
                        _ => SSE2_PUNPCKLDQ,
                    };
                    self.a.sse2_rr(opcode, Xmm::Xmm0, Xmm::Xmm1);
                    if *part == 2 {
                        self.a.sse2_shift_ri(SSE2_PSLL_Q, 3, Xmm::Xmm0, 8);
                    }
                    self.store_vreg_q(*rd, 0, Xmm::Xmm0);
                }
                true
            }
            A64Inst::SimdUzp {
                rd,
                rn,
                rm,
                q,
                size,
                part,
            } if (*part == 1 || *part == 2)
                && ((*q == 1 && *size <= 3) || (*q == 0 && *size <= 2)) =>
            {
                self.emit_simd_uzp(*rd, *rn, *rm, *q, *size, *part);
                true
            }
            A64Inst::SimdRev {
                rd,
                rn,
                q,
                size,
                opc,
            } if *size < *opc && *opc <= 3 => {
                self.emit_simd_rev(*rd, *rn, *q, *size, *opc);
                true
            }

            // ===== NEON Shifts by Immediate & Widening Shifts =====
            A64Inst::SimdShlImm {
                rd,
                rn,
                q,
                size,
                imm,
            } if *size <= 3 => {
                self.emit_simd_shl_imm(*rd, *rn, *q, *size, *imm);
                true
            }
            A64Inst::SimdUshrImm {
                rd,
                rn,
                q,
                size,
                imm,
                rounding: false,
            } if *size <= 3 => {
                self.emit_simd_ushr_imm(*rd, *rn, *q, *size, *imm);
                true
            }
            A64Inst::SimdSshrImm {
                rd,
                rn,
                q,
                size,
                imm,
                rounding: false,
            } if matches!(*size, 1..=3) => {
                self.emit_simd_sshr_imm(*rd, *rn, *q, *size, *imm);
                true
            }
            A64Inst::SimdUshll {
                rd,
                rn,
                q,
                size,
                imm,
            } if *size <= 2 => {
                self.emit_simd_widen_shift(*rd, *rn, *q, *size, *imm, false);
                true
            }
            A64Inst::SimdSshll {
                rd,
                rn,
                q,
                size,
                imm,
            } if *size <= 2 => {
                self.emit_simd_widen_shift(*rd, *rn, *q, *size, *imm, true);
                true
            }

            _ => false,
        }
    }

    /// Compare `Xmm0` against `Xmm1` and write ARM NZCV (plus `FPSR.IOC` if
    /// `signaling` and unordered).
    fn emit_fcmp_flags(&mut self, is_64: bool, signaling: bool) {
        self.a.ucomi_scalar_rr(is_64, Xmm::Xmm0, Xmm::Xmm1);
        self.a.mov_ri32(Reg::Rax, 0x2000_0000); // GT: C
        self.a.mov_ri32(Reg::Rcx, 0x8000_0000); // LT: N
        self.a.cmovcc(Cond::B, Reg::Rax, Reg::Rcx);
        self.a.mov_ri32(Reg::Rcx, 0x6000_0000); // EQ: Z|C
        self.a.cmovcc(Cond::E, Reg::Rax, Reg::Rcx);
        self.a.mov_ri32(Reg::Rcx, 0x3000_0000); // Unordered: C|V
        self.a.cmovcc(Cond::P, Reg::Rax, Reg::Rcx);
        self.a.mov32_mr(Reg::Rbx, offsets::STATE_NZCV, Reg::Rax);
        if signaling {
            let ordered = self.a.new_label();
            self.a.jcc(Cond::Np, ordered);
            self.a.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_FPSR);
            self.a.or32_ri32(Reg::Rax, 1);
            self.a.mov32_mr(Reg::Rbx, offsets::STATE_FPSR, Reg::Rax);
            self.a.bind(ordered);
        }
    }

    fn emit_fcvtzs(&mut self, rd: u8, rn: u8, int_width: Width, fp_is_64: bool) {
        let int_is_64 = matches!(int_width, Width::W64);
        self.a
            .mov_scalar_xmm_rm(fp_is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
        self.a.cvttfp2si_r(fp_is_64, int_is_64, Reg::Rax, Xmm::Xmm0);

        let done = self.a.new_label();
        let ret_zero = self.a.new_label();
        if int_is_64 {
            self.a.mov_ri64(Reg::Rcx, i64::MIN as u64);
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
        } else {
            self.a.cmp32_ri32(Reg::Rax, i32::MIN);
        }
        self.a.jcc(Cond::Ne, done);

        // Cold path: NaN -> 0, negative overflow/exact MIN -> INT_MIN, positive overflow -> INT_MAX.
        self.a.ucomi_scalar_rr(fp_is_64, Xmm::Xmm0, Xmm::Xmm0);
        self.a.jcc(Cond::P, ret_zero);
        if fp_is_64 {
            self.a.movq_r64_xmm(Reg::Rcx, Xmm::Xmm0);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
        } else {
            self.a.movd_r32_xmm(Reg::Rcx, Xmm::Xmm0);
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
        }
        self.a.jcc(Cond::S, done);
        if int_is_64 {
            self.a.mov_ri64(Reg::Rax, i64::MAX as u64);
        } else {
            self.a.mov_ri32(Reg::Rax, i32::MAX as u32);
        }
        self.a.jmp(done);

        self.a.bind(ret_zero);
        self.a.xor32_rr(Reg::Rax, Reg::Rax);

        self.a.bind(done);
        if int_is_64 {
            self.store_gp(rd, Reg::Rax);
        } else {
            self.store_gp32(rd, Reg::Rax);
        }
    }

    fn emit_fcvtzu(&mut self, rd: u8, rn: u8, int_width: Width, fp_is_64: bool) {
        self.a
            .mov_scalar_xmm_rm(fp_is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
        let done = self.a.new_label();
        let ret_zero = self.a.new_label();

        match int_width {
            Width::W32 => {
                // u32 fits cleanly in signed i64.
                self.a.cvttfp2si_r(fp_is_64, true, Reg::Rax, Xmm::Xmm0);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 32);
                self.a.test_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cond::E, done);

                self.a.ucomi_scalar_rr(fp_is_64, Xmm::Xmm0, Xmm::Xmm0);
                self.a.jcc(Cond::P, ret_zero);
                if fp_is_64 {
                    self.a.movq_r64_xmm(Reg::Rcx, Xmm::Xmm0);
                    self.a.test_rr(Reg::Rcx, Reg::Rcx);
                } else {
                    self.a.movd_r32_xmm(Reg::Rcx, Xmm::Xmm0);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                }
                self.a.jcc(Cond::S, ret_zero);
                self.a.mov_ri32(Reg::Rax, u32::MAX);
                self.a.jmp(done);

                self.a.bind(ret_zero);
                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                self.a.bind(done);
                self.store_gp32(rd, Reg::Rax);
            }
            Width::W64 => {
                self.a.cvttfp2si_r(fp_is_64, true, Reg::Rax, Xmm::Xmm0);
                self.a.test_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cond::Ns, done);

                // Cold path: NaN, negative, or >= 2^63.
                let ret_max = self.a.new_label();
                self.a.ucomi_scalar_rr(fp_is_64, Xmm::Xmm0, Xmm::Xmm0);
                self.a.jcc(Cond::P, ret_zero);
                if fp_is_64 {
                    self.a.movq_r64_xmm(Reg::Rcx, Xmm::Xmm0);
                    self.a.test_rr(Reg::Rcx, Reg::Rcx);
                } else {
                    self.a.movd_r32_xmm(Reg::Rcx, Xmm::Xmm0);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                }
                self.a.jcc(Cond::S, ret_zero);

                // Value >= 2^63: subtract 2^63, convert, restore bit 63 (or saturate to u64::MAX).
                if fp_is_64 {
                    self.a
                        .mov_ri64(Reg::Rcx, (9223372036854775808.0f64).to_bits());
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                } else {
                    self.a
                        .mov_ri32(Reg::Rcx, (9223372036854775808.0f32).to_bits());
                    self.a.movd_xmm_r32(Xmm::Xmm1, Reg::Rcx);
                }
                self.a.scalar_fp_rr(fp_is_64, 0x5C, Xmm::Xmm0, Xmm::Xmm1);
                self.a.cvttfp2si_r(fp_is_64, true, Reg::Rax, Xmm::Xmm0);
                self.a.test_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cond::S, ret_max);
                self.a.mov_ri64(Reg::Rcx, 1u64 << 63);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);

                self.a.bind(ret_max);
                self.a.mov_ri64(Reg::Rax, u64::MAX);
                self.a.jmp(done);

                self.a.bind(ret_zero);
                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                self.a.bind(done);
                self.store_gp(rd, Reg::Rax);
            }
        }
    }

    /// Compute `Rd = (true_src & mask) | (false_src & !mask)`.
    fn emit_bitwise_select(&mut self, rd: u8, mask: u8, true_src: u8, false_src: u8, q: u8) {
        self.load_vreg_q(Xmm::Xmm0, mask, q);
        self.load_vreg_q(Xmm::Xmm1, true_src, q);
        self.load_vreg_q(Xmm::Xmm2, false_src, q);
        self.a.sse2_rr(SSE2_PAND, Xmm::Xmm1, Xmm::Xmm0);
        self.a.sse2_rr(SSE2_PANDN, Xmm::Xmm0, Xmm::Xmm2);
        self.a.sse2_rr(SSE2_POR, Xmm::Xmm0, Xmm::Xmm1);
        self.store_vreg_q(rd, q, Xmm::Xmm0);
    }

    fn emit_simd_fp(&mut self, rd: u8, rn: u8, rm: u8, q: u8, size: u8, opcode: u8) -> bool {
        let is_64 = match size {
            0 => false,
            1 if q == 1 => true,
            _ => return false,
        };
        self.load_vreg_q(Xmm::Xmm0, rn, q);
        self.load_vreg_q(Xmm::Xmm1, rm, q);
        self.a.packed_fp_rr(is_64, opcode, Xmm::Xmm0, Xmm::Xmm1);
        self.store_vreg_q(rd, q, Xmm::Xmm0);
        true
    }

    fn emit_dup_from_rax(&mut self, rd: u8, q: u8, size: u8) {
        match size {
            0 => {
                self.a.movzx8_rr(Reg::Rax, Reg::Rax);
                self.a.mov_ri64(Reg::Rcx, 0x0101_0101_0101_0101);
                self.a.imul_rr(Reg::Rax, Reg::Rcx);
            }
            1 => {
                self.a.movzx16_rr(Reg::Rax, Reg::Rax);
                self.a.mov_ri64(Reg::Rcx, 0x0001_0001_0001_0001);
                self.a.imul_rr(Reg::Rax, Reg::Rcx);
            }
            2 => {
                self.a.mov32_rr(Reg::Rax, Reg::Rax);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shl_ri(Reg::Rcx, 32);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
            }
            _ => {}
        }
        let off = Self::vreg_offset(rd);
        self.a.mov_mr(Reg::Rbx, off, Reg::Rax);
        if q == 1 {
            self.a.mov_mr(Reg::Rbx, off + 8, Reg::Rax);
        } else {
            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
        }
    }

    fn emit_simd_uzp(&mut self, rd: u8, rn: u8, rm: u8, q: u8, size: u8, part: u8) {
        match (q, size) {
            (1, 3) => {
                let delta = if part == 2 { 8 } else { 0 };
                self.a
                    .movq_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn) + delta);
                self.a
                    .movq_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm) + delta);
                self.a.sse2_rr(SSE2_PUNPCKLQDQ, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(rd), Xmm::Xmm0);
            }
            (1, 2) => {
                self.a
                    .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
                self.a
                    .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm));
                self.a
                    .shufps_rri(Xmm::Xmm0, Xmm::Xmm1, if part == 1 { 0x88 } else { 0xDD });
                self.a
                    .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(rd), Xmm::Xmm0);
            }
            (0, 2) => {
                let delta = if part == 2 { 4 } else { 0 };
                self.a
                    .mov32_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(rn) + delta);
                self.a
                    .mov32_rm(Reg::Rcx, Reg::Rbx, Self::vreg_offset(rm) + delta);
                let dst = Self::vreg_offset(rd);
                self.a.mov32_mr(Reg::Rbx, dst, Reg::Rax);
                self.a.mov32_mr(Reg::Rbx, dst + 4, Reg::Rcx);
                self.a.mov64_mi32(Reg::Rbx, dst + 8, 0);
            }
            (1, 1) => {
                self.a
                    .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
                self.a
                    .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm));
                if part == 1 {
                    self.a.sse2_shift_ri(SSE2_PSLL_D, 6, Xmm::Xmm0, 16);
                    self.a.sse2_shift_ri(SSE2_PSLL_D, 6, Xmm::Xmm1, 16);
                }
                self.a.sse2_shift_ri(SSE2_PSLL_D, 4, Xmm::Xmm0, 16);
                self.a.sse2_shift_ri(SSE2_PSLL_D, 4, Xmm::Xmm1, 16);
                self.a.sse2_rr(SSE2_PACKSSDW, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(rd), Xmm::Xmm0);
            }
            (0, 1) => {
                self.a
                    .movq_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
                self.a
                    .movq_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm));
                self.a.sse2_rr(SSE2_PUNPCKLQDQ, Xmm::Xmm0, Xmm::Xmm1);
                if part == 1 {
                    self.a.sse2_shift_ri(SSE2_PSLL_D, 6, Xmm::Xmm0, 16);
                }
                self.a.sse2_shift_ri(SSE2_PSLL_D, 4, Xmm::Xmm0, 16);
                self.a.sse2_rr(SSE2_PACKSSDW, Xmm::Xmm0, Xmm::Xmm0);
                self.store_vreg_q(rd, 0, Xmm::Xmm0);
            }
            (1, 0) => {
                self.a
                    .movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
                self.a
                    .movdqu_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm));
                if part == 1 {
                    self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm0, 8);
                    self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm1, 8);
                }
                self.a.sse2_shift_ri(SSE2_PSLL_W, 2, Xmm::Xmm0, 8);
                self.a.sse2_shift_ri(SSE2_PSLL_W, 2, Xmm::Xmm1, 8);
                self.a.sse2_rr(SSE2_PACKUSWB, Xmm::Xmm0, Xmm::Xmm1);
                self.a
                    .movdqu_mr_xmm(Reg::Rbx, Self::vreg_offset(rd), Xmm::Xmm0);
            }
            (0, 0) => {
                self.a
                    .movq_xmm_rm(Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
                self.a
                    .movq_xmm_rm(Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm));
                self.a.sse2_rr(SSE2_PUNPCKLQDQ, Xmm::Xmm0, Xmm::Xmm1);
                if part == 1 {
                    self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm0, 8);
                }
                self.a.sse2_shift_ri(SSE2_PSLL_W, 2, Xmm::Xmm0, 8);
                self.a.sse2_rr(SSE2_PACKUSWB, Xmm::Xmm0, Xmm::Xmm0);
                self.store_vreg_q(rd, 0, Xmm::Xmm0);
            }
            _ => unreachable!(),
        }
    }

    fn emit_simd_rev(&mut self, rd: u8, rn: u8, q: u8, size: u8, opc: u8) {
        let src_off = Self::vreg_offset(rn);
        let dst_off = Self::vreg_offset(rd);
        match (opc, size) {
            // REV64.8B / 16B: bswap64 each 64-bit lane
            (3, 0) => {
                self.a.mov_rm(Reg::Rax, Reg::Rbx, src_off);
                self.a.bswap64(Reg::Rax);
                self.a.mov_mr(Reg::Rbx, dst_off, Reg::Rax);
                if q == 1 {
                    self.a.mov_rm(Reg::Rax, Reg::Rbx, src_off + 8);
                    self.a.bswap64(Reg::Rax);
                    self.a.mov_mr(Reg::Rbx, dst_off + 8, Reg::Rax);
                } else {
                    self.a.mov64_mi32(Reg::Rbx, dst_off + 8, 0);
                }
            }
            // REV64.4H / 8H: reverse four 16-bit halfwords inside each 64-bit lane
            (3, 1) => {
                self.load_vreg_q(Xmm::Xmm0, rn, q);
                self.a.pshuf_rri(0xF2, Xmm::Xmm0, Xmm::Xmm0, 0x1B);
                if q == 1 {
                    self.a.pshuf_rri(0xF3, Xmm::Xmm0, Xmm::Xmm0, 0x1B);
                }
                self.store_vreg_q(rd, q, Xmm::Xmm0);
            }
            // REV64.2S / 4S: swap pairs of 32-bit words inside each 64-bit lane
            (3, 2) => {
                self.load_vreg_q(Xmm::Xmm0, rn, q);
                self.a.pshuf_rri(0x66, Xmm::Xmm0, Xmm::Xmm0, 0xB1);
                self.store_vreg_q(rd, q, Xmm::Xmm0);
            }
            // REV32.8B / 16B: bswap32 each 32-bit lane
            (2, 0) => {
                let dwords = if q == 1 { 4 } else { 2 };
                for i in 0..dwords {
                    let delta = i * 4;
                    self.a.mov32_rm(Reg::Rax, Reg::Rbx, src_off + delta);
                    self.a.bswap32(Reg::Rax);
                    self.a.mov32_mr(Reg::Rbx, dst_off + delta, Reg::Rax);
                }
                if q == 0 {
                    self.a.mov64_mi32(Reg::Rbx, dst_off + 8, 0);
                }
            }
            // REV32.4H / 8H: swap pairs of 16-bit halfwords inside each 32-bit lane
            (2, 1) => {
                self.load_vreg_q(Xmm::Xmm0, rn, q);
                self.a.pshuf_rri(0xF2, Xmm::Xmm0, Xmm::Xmm0, 0xB1);
                if q == 1 {
                    self.a.pshuf_rri(0xF3, Xmm::Xmm0, Xmm::Xmm0, 0xB1);
                }
                self.store_vreg_q(rd, q, Xmm::Xmm0);
            }
            // REV16.8B / 16B: swap bytes inside each 16-bit lane
            (1, 0) => {
                self.load_vreg_q(Xmm::Xmm0, rn, q);
                self.load_vreg_q(Xmm::Xmm1, rn, q);
                self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm0, 8);
                self.a.sse2_shift_ri(SSE2_PSLL_W, 2, Xmm::Xmm1, 8);
                self.a.sse2_rr(SSE2_POR, Xmm::Xmm0, Xmm::Xmm1);
                self.store_vreg_q(rd, q, Xmm::Xmm0);
            }
            _ => unreachable!(),
        }
    }

    fn emit_simd_shl_imm(&mut self, rd: u8, rn: u8, q: u8, size: u8, imm: u8) {
        self.load_vreg_q(Xmm::Xmm0, rn, q);
        if imm > 0 {
            match size {
                0 => {
                    self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm0, imm);
                    let byte_mask = u64::from(0xFFu8.wrapping_shl(u32::from(imm)));
                    self.broadcast_u64_to_xmm(Xmm::Xmm1, byte_mask * 0x0101_0101_0101_0101);
                    self.a.sse2_rr(SSE2_PAND, Xmm::Xmm0, Xmm::Xmm1);
                }
                1 => self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm0, imm),
                2 => self.a.sse2_shift_ri(SSE2_PSLL_D, 6, Xmm::Xmm0, imm),
                _ => self.a.sse2_shift_ri(SSE2_PSLL_Q, 6, Xmm::Xmm0, imm),
            }
        }
        self.store_vreg_q(rd, q, Xmm::Xmm0);
    }

    fn emit_simd_ushr_imm(&mut self, rd: u8, rn: u8, q: u8, size: u8, imm: u8) {
        if size == 0 && imm >= 8 {
            let off = Self::vreg_offset(rd);
            self.a.mov64_mi32(Reg::Rbx, off, 0);
            self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
            return;
        }
        self.load_vreg_q(Xmm::Xmm0, rn, q);
        match size {
            0 => {
                self.a.sse2_shift_ri(SSE2_PSLL_W, 2, Xmm::Xmm0, imm);
                let byte_mask = u64::from(0xFFu8 >> imm);
                self.broadcast_u64_to_xmm(Xmm::Xmm1, byte_mask * 0x0101_0101_0101_0101);
                self.a.sse2_rr(SSE2_PAND, Xmm::Xmm0, Xmm::Xmm1);
            }
            1 => self.a.sse2_shift_ri(SSE2_PSLL_W, 2, Xmm::Xmm0, imm),
            2 => self.a.sse2_shift_ri(SSE2_PSLL_D, 2, Xmm::Xmm0, imm),
            _ => self.a.sse2_shift_ri(SSE2_PSLL_Q, 2, Xmm::Xmm0, imm),
        }
        self.store_vreg_q(rd, q, Xmm::Xmm0);
    }

    fn emit_simd_sshr_imm(&mut self, rd: u8, rn: u8, q: u8, size: u8, imm: u8) {
        match size {
            1 => {
                self.load_vreg_q(Xmm::Xmm0, rn, q);
                self.a.sse2_shift_ri(SSE2_PSLL_W, 4, Xmm::Xmm0, imm);
                self.store_vreg_q(rd, q, Xmm::Xmm0);
            }
            2 => {
                self.load_vreg_q(Xmm::Xmm0, rn, q);
                self.a.sse2_shift_ri(SSE2_PSLL_D, 4, Xmm::Xmm0, imm);
                self.store_vreg_q(rd, q, Xmm::Xmm0);
            }
            _ => {
                let src_off = Self::vreg_offset(rn);
                let dst_off = Self::vreg_offset(rd);
                let shift = imm.min(63);
                self.a.mov_rm(Reg::Rax, Reg::Rbx, src_off);
                self.a.sar_ri(Reg::Rax, shift);
                self.a.mov_mr(Reg::Rbx, dst_off, Reg::Rax);
                if q == 1 {
                    self.a.mov_rm(Reg::Rax, Reg::Rbx, src_off + 8);
                    self.a.sar_ri(Reg::Rax, shift);
                    self.a.mov_mr(Reg::Rbx, dst_off + 8, Reg::Rax);
                } else {
                    self.a.mov64_mi32(Reg::Rbx, dst_off + 8, 0);
                }
            }
        }
    }

    fn emit_simd_widen_shift(&mut self, rd: u8, rn: u8, q: u8, size: u8, imm: u8, signed: bool) {
        let src_off = Self::vreg_offset(rn) + if q == 1 { 8 } else { 0 };
        let dst_off = Self::vreg_offset(rd);
        if signed && size == 2 {
            self.a.movsx32_rm(Reg::Rax, Reg::Rbx, src_off);
            self.a.movsx32_rm(Reg::Rcx, Reg::Rbx, src_off + 4);
            if imm > 0 {
                self.a.shl_ri(Reg::Rax, imm);
                self.a.shl_ri(Reg::Rcx, imm);
            }
            self.a.mov_mr(Reg::Rbx, dst_off, Reg::Rax);
            self.a.mov_mr(Reg::Rbx, dst_off + 8, Reg::Rcx);
            return;
        }
        self.a.movq_xmm_rm(Xmm::Xmm0, Reg::Rbx, src_off);
        if signed {
            match size {
                0 => {
                    self.a.sse2_rr(SSE2_PUNPCKLBW, Xmm::Xmm0, Xmm::Xmm0);
                    self.a.sse2_shift_ri(SSE2_PSLL_W, 4, Xmm::Xmm0, 8);
                    if imm > 0 {
                        self.a.sse2_shift_ri(SSE2_PSLL_W, 6, Xmm::Xmm0, imm);
                    }
                }
                _ => {
                    self.a.sse2_rr(SSE2_PUNPCKLWD, Xmm::Xmm0, Xmm::Xmm0);
                    self.a.sse2_shift_ri(SSE2_PSLL_D, 4, Xmm::Xmm0, 16);
                    if imm > 0 {
                        self.a.sse2_shift_ri(SSE2_PSLL_D, 6, Xmm::Xmm0, imm);
                    }
                }
            }
        } else {
            self.a.sse2_rr(SSE2_PXOR, Xmm::Xmm1, Xmm::Xmm1);
            let (unpack, shift_op) = match size {
                0 => (SSE2_PUNPCKLBW, SSE2_PSLL_W),
                1 => (SSE2_PUNPCKLWD, SSE2_PSLL_D),
                _ => (SSE2_PUNPCKLDQ, SSE2_PSLL_Q),
            };
            self.a.sse2_rr(unpack, Xmm::Xmm0, Xmm::Xmm1);
            if imm > 0 {
                self.a.sse2_shift_ri(shift_op, 6, Xmm::Xmm0, imm);
            }
        }
        self.a.movdqu_mr_xmm(Reg::Rbx, dst_off, Xmm::Xmm0);
    }
}
