use crate::callback::MemoryCallbacks;
use crate::decoder::{A64Inst, A64NarrowMode, A64NarrowOp};
use crate::error::Result;
use crate::interp::ExecResult;
use crate::interp::crypto::{
    Sha1HashFunction, aes_mix_columns, aes_round, bytes_from_u64x2, bytes_to_u64x2,
    sha1_fixed_rotate, sha1_hash, sha1_schedule0, sha1_schedule1, sha256_hash, sha256_schedule0,
    sha256_schedule1, words_from_u64x2, words_to_u64x2,
};
use crate::ir::Width;
use crate::state::{C_FLAG, CpuState, N_FLAG, V_FLAG, Z_FLAG};

use super::helpers::{read_gp, write_gp};

const FPSR_QC: u32 = 1 << 27;

pub fn execute(
    state: &mut CpuState,
    inst: &A64Inst,
    _mem: &dyn MemoryCallbacks,
) -> Result<Option<ExecResult>> {
    match inst {
        // ===== Floating-point move immediate =====
        A64Inst::FmovImm { rd, imm8, is_64 } => {
            let val = fp_imm_to_f64(*imm8);
            if *is_64 {
                state.write_dreg(*rd, val);
            } else {
                state.write_sreg(*rd, val as f32);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Floating-point move register =====
        A64Inst::FmovReg { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn));
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn));
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== GP <-> FP move =====
        A64Inst::FmovFromGp { rd, rn, is_64 } => {
            let val = read_gp(state, *rn);
            if *is_64 {
                state.write_vreg128(*rd, val, 0);
            } else {
                state.write_vreg128(*rd, val as u32 as u64, 0);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::FmovToGp { rd, rn, is_64 } => {
            if *is_64 {
                write_gp(state, *rd, state.read_vreg(*rn));
            } else {
                write_gp(state, *rd, state.read_vreg(*rn) as u32 as u64);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Arithmetic =====
        A64Inst::Fadd { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = state.read_dreg(*rn) + state.read_dreg(*rm);
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*rn) + state.read_sreg(*rm);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fsub { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = state.read_dreg(*rn) - state.read_dreg(*rm);
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*rn) - state.read_sreg(*rm);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fmul { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = state.read_dreg(*rn) * state.read_dreg(*rm);
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*rn) * state.read_sreg(*rm);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fdiv { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = state.read_dreg(*rn) / state.read_dreg(*rm);
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*rn) / state.read_sreg(*rm);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fnmul { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = -(state.read_dreg(*rn) * state.read_dreg(*rm));
                state.write_dreg(*rd, result);
            } else {
                let result = -(state.read_sreg(*rn) * state.read_sreg(*rm));
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fmax { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = state.read_dreg(*rn).max(state.read_dreg(*rm));
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*rn).max(state.read_sreg(*rm));
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fmin { rd, rn, rm, is_64 } => {
            if *is_64 {
                let result = state.read_dreg(*rn).min(state.read_dreg(*rm));
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*rn).min(state.read_sreg(*rm));
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Unary =====
        A64Inst::Fabs { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).abs());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).abs());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fneg { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, -state.read_dreg(*rn));
            } else {
                state.write_sreg(*rd, -state.read_sreg(*rn));
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fsqrt { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).sqrt());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).sqrt());
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Fused multiply-add/sub =====
        A64Inst::Fmadd {
            rd,
            rn,
            rm,
            ra,
            is_64,
        } => {
            if *is_64 {
                let result = state.read_dreg(*ra) + (state.read_dreg(*rn) * state.read_dreg(*rm));
                state.write_dreg(*rd, result);
            } else {
                let result = state.read_sreg(*ra) + (state.read_sreg(*rn) * state.read_sreg(*rm));
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fmsub {
            rd,
            rn,
            rm,
            ra,
            is_64,
        } => {
            if *is_64 {
                let result = (state.read_dreg(*rn) * state.read_dreg(*rm)) - state.read_dreg(*ra);
                state.write_dreg(*rd, result);
            } else {
                let result = (state.read_sreg(*rn) * state.read_sreg(*rm)) - state.read_sreg(*ra);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Compare =====
        A64Inst::Fcmp { rn, rm, is_64 } => {
            let (a, b) = if *is_64 {
                (state.read_dreg(*rn), state.read_dreg(*rm))
            } else {
                (state.read_sreg(*rn) as f64, state.read_sreg(*rm) as f64)
            };
            fp_set_flags(state, a, b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fcmpe { rn, rm, is_64 } => {
            let (a, b) = if *is_64 {
                (state.read_dreg(*rn), state.read_dreg(*rm))
            } else {
                (state.read_sreg(*rn) as f64, state.read_sreg(*rm) as f64)
            };
            // FCMPE signals NaN and records Invalid Operation.
            if a.is_nan() || b.is_nan() {
                fp_set_unordered_flags(state, true);
            } else {
                fp_set_flags(state, a, b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::FcmpImm {
            rn,
            is_64,
            signaling,
        } => {
            let a = if *is_64 {
                state.read_dreg(*rn)
            } else {
                state.read_sreg(*rn) as f64
            };
            if *signaling && a.is_nan() {
                fp_set_unordered_flags(state, true);
            } else {
                fp_set_flags(state, a, 0.0);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Conditional select =====
        A64Inst::Fcsel {
            rd,
            rn,
            rm,
            cond,
            is_64,
        } => {
            let cond_enum = crate::state::Condition::from_bits(*cond);
            if state.eval_cond(cond_enum) {
                if *is_64 {
                    state.write_dreg(*rd, state.read_dreg(*rn));
                } else {
                    state.write_sreg(*rd, state.read_sreg(*rn));
                }
            } else {
                if *is_64 {
                    state.write_dreg(*rd, state.read_dreg(*rm));
                } else {
                    state.write_sreg(*rd, state.read_sreg(*rm));
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Floating-point convert =====
        A64Inst::Fcvt {
            rd,
            rn,
            src_is_64,
            dst_is_64,
        } => {
            if *src_is_64 {
                let value = state.read_dreg(*rn);
                if *dst_is_64 {
                    state.write_dreg(*rd, value);
                } else {
                    state.write_sreg(*rd, value as f32);
                }
            } else {
                let value = state.read_sreg(*rn);
                if *dst_is_64 {
                    state.write_dreg(*rd, value as f64);
                } else {
                    state.write_sreg(*rd, value);
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Floating-point round to integer =====
        A64Inst::Frintn { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).round_ties_even());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).round_ties_even());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Frintp { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).ceil());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).ceil());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Frintm { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).floor());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).floor());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Frintz { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).trunc());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).trunc());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Frinta { rd, rn, is_64 } => {
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).round());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).round());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Frintx { rd, rn, is_64 } => {
            // Frintx: round using current rounding mode, signal inexact
            // For now, same as Frintn (ties to even)
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).round_ties_even());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).round_ties_even());
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Frinti { rd, rn, is_64 } => {
            // Frinti: round using current rounding mode
            // For now, same as Frintn (ties to even)
            if *is_64 {
                state.write_dreg(*rd, state.read_dreg(*rn).round_ties_even());
            } else {
                state.write_sreg(*rd, state.read_sreg(*rn).round_ties_even());
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Conversions =====
        A64Inst::Scvtf {
            rd,
            rn,
            int_width,
            fp_is_64,
        } => {
            let raw = read_gp(state, *rn);
            let int_value = match int_width {
                Width::W32 => raw as u32 as i32 as i64,
                Width::W64 => raw as i64,
            };
            if *fp_is_64 {
                state.write_dreg(*rd, int_value as f64);
            } else {
                state.write_sreg(*rd, int_value as f32);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Ucvtf {
            rd,
            rn,
            int_width,
            fp_is_64,
        } => {
            let int_value = match int_width {
                Width::W32 => read_gp(state, *rn) as u32 as u64,
                Width::W64 => read_gp(state, *rn),
            };
            if *fp_is_64 {
                state.write_dreg(*rd, int_value as f64);
            } else {
                state.write_sreg(*rd, int_value as f32);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fcvtzs {
            rd,
            rn,
            int_width,
            fp_is_64,
        } => {
            let value = if *fp_is_64 {
                state.read_dreg(*rn)
            } else {
                state.read_sreg(*rn) as f64
            };
            let result = match int_width {
                Width::W32 => (value.trunc() as i32) as u32 as u64,
                Width::W64 => value.trunc() as i64 as u64,
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fcvtzu {
            rd,
            rn,
            int_width,
            fp_is_64,
        } => {
            let value = if *fp_is_64 {
                state.read_dreg(*rn)
            } else {
                state.read_sreg(*rn) as f64
            };
            let result = match int_width {
                Width::W32 => (value.trunc() as u32) as u64,
                Width::W64 => value.trunc() as u64,
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD FP vector operations =====
        A64Inst::SimdFadd {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a + b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFsub {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a - b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmul {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a * b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFdiv {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a / b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmax {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.max(b));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmin {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.min(b));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmla {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            // Fused multiply-add: Rd += Rn * Rm
            let (rd_lo, rd_hi) = state.read_vreg128(*rd);
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            if *size == 1 {
                let lanes = if *q == 1 { 2 } else { 1 };
                let mut result = [0u64; 2];
                for i in 0..lanes {
                    let a_val = f64::from_bits(if i == 0 { rn_lo } else { rn_hi });
                    let b_val = f64::from_bits(if i == 0 { rm_lo } else { rm_hi });
                    let c_val = f64::from_bits(if i == 0 { rd_lo } else { rd_hi });
                    result[i] = (c_val + a_val * b_val).to_bits();
                }
                if *q == 1 {
                    state.write_vreg128(*rd, result[0], result[1]);
                } else {
                    state.write_vreg(*rd, result[0]);
                }
            } else {
                let lanes = if *q == 1 { 4 } else { 2 };
                let mut result_lo = 0u64;
                let mut result_hi = 0u64;
                for i in 0..lanes {
                    let shift = i * 32;
                    let a_bits = ((if shift < 64 {
                        rn_lo >> shift
                    } else {
                        rn_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let b_bits = ((if shift < 64 {
                        rm_lo >> shift
                    } else {
                        rm_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let c_bits = ((if shift < 64 {
                        rd_lo >> shift
                    } else {
                        rd_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let res = (f32::from_bits(c_bits)
                        + f32::from_bits(a_bits) * f32::from_bits(b_bits))
                    .to_bits() as u64;
                    if shift < 64 {
                        result_lo |= res << shift;
                    } else {
                        result_hi |= res << (shift - 64);
                    }
                }
                if *q == 1 {
                    state.write_vreg128(*rd, result_lo, result_hi);
                } else {
                    state.write_vreg(*rd, result_lo);
                }
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmls {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            // Fused multiply-subtract: Rd -= Rn * Rm
            let (rd_lo, rd_hi) = state.read_vreg128(*rd);
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            if *size == 1 {
                let lanes = if *q == 1 { 2 } else { 1 };
                let mut result = [0u64; 2];
                for i in 0..lanes {
                    let a_val = f64::from_bits(if i == 0 { rn_lo } else { rn_hi });
                    let b_val = f64::from_bits(if i == 0 { rm_lo } else { rm_hi });
                    let c_val = f64::from_bits(if i == 0 { rd_lo } else { rd_hi });
                    result[i] = (c_val - a_val * b_val).to_bits();
                }
                if *q == 1 {
                    state.write_vreg128(*rd, result[0], result[1]);
                } else {
                    state.write_vreg(*rd, result[0]);
                }
            } else {
                let lanes = if *q == 1 { 4 } else { 2 };
                let mut result_lo = 0u64;
                let mut result_hi = 0u64;
                for i in 0..lanes {
                    let shift = i * 32;
                    let a_bits = ((if shift < 64 {
                        rn_lo >> shift
                    } else {
                        rn_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let b_bits = ((if shift < 64 {
                        rm_lo >> shift
                    } else {
                        rm_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let c_bits = ((if shift < 64 {
                        rd_lo >> shift
                    } else {
                        rd_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let res = (f32::from_bits(c_bits)
                        - f32::from_bits(a_bits) * f32::from_bits(b_bits))
                    .to_bits() as u64;
                    if shift < 64 {
                        result_lo |= res << shift;
                    } else {
                        result_hi |= res << (shift - 64);
                    }
                }
                if *q == 1 {
                    state.write_vreg128(*rd, result_lo, result_hi);
                } else {
                    state.write_vreg(*rd, result_lo);
                }
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFneg { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| -a);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFabs { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| a.abs());
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFsqrt { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| a.sqrt());
            Ok(Some(ExecResult::Continue))
        }

        // FMAXNM/FMINNM — NaN-quieting max/min
        A64Inst::SimdFmaxnm {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.max(b)
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFminnm {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.min(b)
                }
            });
            Ok(Some(ExecResult::Continue))
        }

        // FABD — FP absolute difference
        A64Inst::SimdFabd {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| (a - b).abs());
            Ok(Some(ExecResult::Continue))
        }

        // FP comparisons (register form)
        A64Inst::SimdFcmgtReg {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a > b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmgeReg {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a >= b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmeqReg {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a == b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmleReg {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a <= b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmltReg {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a < b);
            Ok(Some(ExecResult::Continue))
        }
        // FMULX: floating-point multiply extended: Vd[i] = 2.0 * Vn[i] * Vm[i]
        A64Inst::SimdFmulx {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| 2.0 * a * b);
            Ok(Some(ExecResult::Continue))
        }
        // FACGE: floating-point absolute compare greater or equal: Vd[i] = |Vn[i]| >= |Vm[i]| ? all_ones : 0
        A64Inst::SimdFacge {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a.abs() >= b.abs());
            Ok(Some(ExecResult::Continue))
        }
        // FACGT: floating-point absolute compare greater than: Vd[i] = |Vn[i]| > |Vm[i]| ? all_ones : 0
        A64Inst::SimdFacgt {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_cmp_reg(state, *rd, *rn, *rm, *q, *size, |a, b| a.abs() > b.abs());
            Ok(Some(ExecResult::Continue))
        }

        // FP pairwise operations
        A64Inst::SimdFaddp {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_pairwise(state, *rd, *rn, *rm, *q, *size, |a, b| a + b);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmaxp {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_pairwise(state, *rd, *rn, *rm, *q, *size, |a, b| a.max(b));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFminp {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_pairwise(state, *rd, *rn, *rm, *q, *size, |a, b| a.min(b));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFmaxnmp {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_pairwise(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.max(b)
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFminnmp {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_pairwise(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.min(b)
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmp {
            rd,
            rn,
            rm,
            q,
            size,
            eq,
        } => {
            // Vector FP compare: result is all-ones or all-zeros per lane
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            if *size == 1 {
                let lanes = if *q == 1 { 2 } else { 1 };
                let mut result = [0u64; 2];
                for i in 0..lanes {
                    let a = f64::from_bits(if i == 0 { rn_lo } else { rn_hi });
                    let b = f64::from_bits(if i == 0 { rm_lo } else { rm_hi });
                    let cmp = if *eq { a == b } else { a > b };
                    result[i] = if cmp { 0xFFFFFFFFFFFFFFFF } else { 0 };
                }
                if *q == 1 {
                    state.write_vreg128(*rd, result[0], result[1]);
                } else {
                    state.write_vreg(*rd, result[0]);
                }
            } else {
                let lanes = if *q == 1 { 4 } else { 2 };
                let mut result_lo = 0u64;
                let mut result_hi = 0u64;
                for i in 0..lanes {
                    let shift = i * 32;
                    let a_bits = ((if shift < 64 {
                        rn_lo >> shift
                    } else {
                        rn_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let b_bits = ((if shift < 64 {
                        rm_lo >> shift
                    } else {
                        rm_hi >> (shift - 64)
                    }) & 0xFFFFFFFF) as u32;
                    let a = f32::from_bits(a_bits);
                    let b = f32::from_bits(b_bits);
                    let cmp = if *eq { a == b } else { a > b };
                    let mask = if cmp { 0xFFFFFFFFu64 } else { 0 };
                    if shift < 64 {
                        result_lo |= mask << shift;
                    } else {
                        result_hi |= mask << (shift - 64);
                    }
                }
                if *q == 1 {
                    state.write_vreg128(*rd, result_lo, result_hi);
                } else {
                    state.write_vreg(*rd, result_lo);
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD integer vector operations =====

        // Element-wise ADD
        A64Inst::SimdAdd {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.wrapping_add(b));
            Ok(Some(ExecResult::Continue))
        }
        // Element-wise SUB
        A64Inst::SimdSub {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.wrapping_sub(b));
            Ok(Some(ExecResult::Continue))
        }
        // Element-wise MUL
        A64Inst::SimdMul {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.wrapping_mul(b));
            Ok(Some(ExecResult::Continue))
        }
        // Bitwise AND
        A64Inst::SimdAnd { rd, rn, rm, q } => {
            let (a_lo, a_hi) = state.read_vreg128(*rn);
            let (b_lo, b_hi) = state.read_vreg128(*rm);
            write_simd_result(state, *rd, *q, a_lo & b_lo, a_hi & b_hi);
            Ok(Some(ExecResult::Continue))
        }
        // Bitwise ORR (register)
        A64Inst::SimdOrr { rd, rn, rm, q } => {
            let (a_lo, a_hi) = state.read_vreg128(*rn);
            let (b_lo, b_hi) = state.read_vreg128(*rm);
            write_simd_result(state, *rd, *q, a_lo | b_lo, a_hi | b_hi);
            Ok(Some(ExecResult::Continue))
        }
        // Bitwise ORN (register)
        A64Inst::SimdOrn { rd, rn, rm, q } => {
            let (a_lo, a_hi) = state.read_vreg128(*rn);
            let (b_lo, b_hi) = state.read_vreg128(*rm);
            write_simd_result(state, *rd, *q, a_lo | !b_lo, a_hi | !b_hi);
            Ok(Some(ExecResult::Continue))
        }
        // Bitwise EOR
        A64Inst::SimdEor { rd, rn, rm, q } => {
            let (a_lo, a_hi) = state.read_vreg128(*rn);
            let (b_lo, b_hi) = state.read_vreg128(*rm);
            write_simd_result(state, *rd, *q, a_lo ^ b_lo, a_hi ^ b_hi);
            Ok(Some(ExecResult::Continue))
        }
        // Bitwise BIC (register)
        A64Inst::SimdBic { rd, rn, rm, q } => {
            let (a_lo, a_hi) = state.read_vreg128(*rn);
            let (b_lo, b_hi) = state.read_vreg128(*rm);
            write_simd_result(state, *rd, *q, a_lo & !b_lo, a_hi & !b_hi);
            Ok(Some(ExecResult::Continue))
        }
        // Bitwise NOT
        A64Inst::SimdNot { rd, rn, q } => {
            let (lo, hi) = state.read_vreg128(*rn);
            write_simd_result(state, *rd, *q, !lo, !hi);
            Ok(Some(ExecResult::Continue))
        }
        // Element-wise NEG
        A64Inst::SimdNeg { rd, rn, q, size } => {
            simd_unop(state, *rd, *rn, *q, *size, |a| a.wrapping_neg());
            Ok(Some(ExecResult::Continue))
        }
        // SMAX
        A64Inst::SimdSmax {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let s_a = to_signed(a, *size);
                let s_b = to_signed(b, *size);
                from_signed(s_a.max(s_b), *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SMIN
        A64Inst::SimdSmin {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let s_a = to_signed(a, *size);
                let s_b = to_signed(b, *size);
                from_signed(s_a.min(s_b), *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // UMAX
        A64Inst::SimdUmax {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.max(b));
            Ok(Some(ExecResult::Continue))
        }
        // UMIN
        A64Inst::SimdUmin {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| a.min(b));
            Ok(Some(ExecResult::Continue))
        }
        // SSHL/USHL (variable shift)
        A64Inst::SimdSshl {
            rd,
            rn,
            rm,
            q,
            size,
        }
        | A64Inst::SimdUshl {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let shift = to_signed(b, *size) as i8;
                if shift >= 0 {
                    a << (shift as u32)
                } else {
                    a >> ((-shift) as u32)
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        // CMEQ (compare equal, register)
        A64Inst::SimdCmeq {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a == b { element_mask(*size) } else { 0 }
            });
            Ok(Some(ExecResult::Continue))
        }
        // CMGT (compare signed greater-than, register)
        A64Inst::SimdCmgt {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if to_signed(a, *size) > to_signed(b, *size) {
                    element_mask(*size)
                } else {
                    0
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        // CMGE (compare signed greater-or-equal, register)
        A64Inst::SimdCmge {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if to_signed(a, *size) >= to_signed(b, *size) {
                    element_mask(*size)
                } else {
                    0
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        // CMHI (compare unsigned greater-than, register)
        A64Inst::SimdCmhi {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a > b { element_mask(*size) } else { 0 }
            });
            Ok(Some(ExecResult::Continue))
        }
        // CMHS (compare unsigned greater-or-equal, register)
        A64Inst::SimdCmhs {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a >= b { element_mask(*size) } else { 0 }
            });
            Ok(Some(ExecResult::Continue))
        }
        // CMTST (compare bitwise test bits nonzero, register)
        A64Inst::SimdCmtst {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if (a & b) != 0 { element_mask(*size) } else { 0 }
            });
            Ok(Some(ExecResult::Continue))
        }
        // Integer compare with zero (CMGT/CMGE/CMEQ/CMLE/CMLT #0)
        A64Inst::SimdCmZero {
            rd,
            rn,
            q,
            size,
            op,
        } => {
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let matched = match *op {
                    0 => to_signed(a, *size) > 0,
                    1 => to_signed(a, *size) >= 0,
                    2 => a == 0,
                    3 => to_signed(a, *size) <= 0,
                    4 => to_signed(a, *size) < 0,
                    _ => unreachable!("invalid SimdCmZero op"),
                };
                if matched { element_mask(*size) } else { 0 }
            });
            Ok(Some(ExecResult::Continue))
        }
        // Advanced SIMD scalar SCVTF/UCVTF (Sd/Dd <- Sd/Dd)
        A64Inst::ScalarSimdCvtf {
            rd,
            rn,
            is_64,
            unsigned,
        } => {
            let raw = state.read_vreg(*rn);
            if *is_64 {
                let f = if *unsigned {
                    raw as f64
                } else {
                    raw as i64 as f64
                };
                state.write_vreg128(*rd, f.to_bits(), 0);
            } else {
                let raw32 = raw as u32;
                let f = if *unsigned {
                    raw32 as f32
                } else {
                    raw32 as i32 as f32
                };
                state.write_vreg128(*rd, f.to_bits() as u64, 0);
            }
            Ok(Some(ExecResult::Continue))
        }
        // Advanced SIMD scalar FABD (Sd/Dd <- |Sn/Dn - Sm/Dm|)
        A64Inst::ScalarSimdFabd { rd, rn, rm, is_64 } => {
            if *is_64 {
                let a = f64::from_bits(state.read_vreg(*rn));
                let b = f64::from_bits(state.read_vreg(*rm));
                state.write_vreg128(*rd, (a - b).abs().to_bits(), 0);
            } else {
                let a = f32::from_bits(state.read_vreg(*rn) as u32);
                let b = f32::from_bits(state.read_vreg(*rm) as u32);
                state.write_vreg128(*rd, (a - b).abs().to_bits() as u64, 0);
            }
            Ok(Some(ExecResult::Continue))
        }
        // Advanced SIMD modified immediate: MOVI, ORR, MVNI, BIC
        A64Inst::SimdMovi {
            rd,
            q,
            op,
            cmode,
            imm8,
        } => {
            let imm64 = match (*op, *cmode) {
                (0..=1, 0..=7) => {
                    let lane = (*imm8 as u32) << ((*cmode >> 1) * 8);
                    (lane as u64) | ((lane as u64) << 32)
                }
                (0..=1, 8..=11) => {
                    let lane = (*imm8 as u16) << (((*cmode >> 1) - 4) * 8);
                    (lane as u64) * 0x0001_0001_0001_0001
                }
                (0..=1, 12) => {
                    let lane = ((*imm8 as u32) << 8) | 0xFF;
                    (lane as u64) | ((lane as u64) << 32)
                }
                (0..=1, 13) => {
                    let lane = ((*imm8 as u32) << 16) | 0xFFFF;
                    (lane as u64) | ((lane as u64) << 32)
                }
                (0, 14) => (*imm8 as u64) * 0x0101_0101_0101_0101,
                (1, 14) => {
                    let mut mask = 0u64;
                    for bit in 0..8 {
                        if (*imm8 >> bit) & 1 != 0 {
                            mask |= 0xFFu64 << (bit * 8);
                        }
                    }
                    mask
                }
                _ => unreachable!("decoder only produces valid AdvSIMD modified immediate cmode"),
            };
            let (old_lo, old_hi) = state.read_vreg128(*rd);
            let (lo, hi) = match (*op, *cmode) {
                // ORR (vector, immediate)
                (0, 0..=11) if *cmode & 1 == 1 => (old_lo | imm64, old_hi | imm64),
                // BIC (vector, immediate)
                (1, 0..=11) if *cmode & 1 == 1 => (old_lo & !imm64, old_hi & !imm64),
                // MVNI (vector, immediate)
                (1, 0..=13) => (!imm64, !imm64),
                // MOVI (vector / scalar 64-bit)
                _ => (imm64, imm64),
            };
            state.write_vreg128(*rd, lo, if *q == 1 { hi } else { 0 });
            Ok(Some(ExecResult::Continue))
        }
        // FMOV immediate to vector (2S/4S when is_64=false, 2D when is_64=true)
        A64Inst::SimdFmovImm { rd, q, imm8, is_64 } => {
            let bits = if *is_64 {
                fp_imm_to_f64(*imm8).to_bits()
            } else {
                let lane = (fp_imm_to_f64(*imm8) as f32).to_bits() as u64;
                lane | (lane << 32)
            };
            state.write_vreg128(*rd, bits, if *q == 1 { bits } else { 0 });
            Ok(Some(ExecResult::Continue))
        }
        // DUP (general): duplicate GP register element to all vector lanes
        A64Inst::SimdDup { rd, rn, q, size } => {
            let val = read_gp(state, *rn);
            let elem = val & element_mask(*size);
            let eb = 1usize << size;
            let total_bytes = if *q == 0 { 8 } else { 16 };
            let count = total_bytes / eb;
            let mut lo = 0u64;
            let mut hi = 0u64;
            for i in 0..count {
                simd_set_elem(&mut lo, &mut hi, i, eb, elem);
            }
            state.write_vreg128(*rd, lo, if *q == 1 { hi } else { 0 });
            Ok(Some(ExecResult::Continue))
        }
        // DUP (element / scalar): duplicate vector element to vector or scalar register
        A64Inst::SimdDupElem {
            rd,
            rn,
            q,
            size,
            idx,
            scalar,
        } => {
            let (src_lo, src_hi) = state.read_vreg128(*rn);
            let eb = 1usize << size;
            let elem = simd_get_elem(src_lo, src_hi, *idx as usize, eb);
            if *scalar {
                state.write_vreg128(*rd, elem, 0);
            } else {
                let total_bytes = if *q == 0 { 8 } else { 16 };
                let count = total_bytes / eb;
                let mut lo = 0u64;
                let mut hi = 0u64;
                for i in 0..count {
                    simd_set_elem(&mut lo, &mut hi, i, eb, elem);
                }
                state.write_vreg128(*rd, lo, if *q == 1 { hi } else { 0 });
            }
            Ok(Some(ExecResult::Continue))
        }
        // INS (general): insert GP register into vector element
        A64Inst::SimdIns {
            rd,
            rn,
            q: _,
            size,
            idx,
        } => {
            let val = read_gp(state, *rn);
            let eb = 1usize << size;
            let (mut lo, mut hi) = state.read_vreg128(*rd);
            simd_set_elem(&mut lo, &mut hi, *idx as usize, eb, val);
            state.write_vreg128(*rd, lo, hi);
            Ok(Some(ExecResult::Continue))
        }
        // INS (element): copy vector element into vector element
        A64Inst::SimdInsElem {
            rd,
            rn,
            size,
            dst_idx,
            src_idx,
        } => {
            let (src_lo, src_hi) = state.read_vreg128(*rn);
            let eb = 1usize << size;
            let val = simd_get_elem(src_lo, src_hi, *src_idx as usize, eb);
            let (mut lo, mut hi) = state.read_vreg128(*rd);
            simd_set_elem(&mut lo, &mut hi, *dst_idx as usize, eb, val);
            state.write_vreg128(*rd, lo, hi);
            Ok(Some(ExecResult::Continue))
        }
        // UMOV: move unsigned vector element to GP register
        A64Inst::SimdUmov {
            rd,
            rn,
            q: _,
            size,
            idx,
        } => {
            let (lo, hi) = state.read_vreg128(*rn);
            let eb = 1usize << size;
            let val = simd_get_elem(lo, hi, *idx as usize, eb);
            write_gp(state, *rd, val);
            Ok(Some(ExecResult::Continue))
        }
        // SMOV: move signed vector element to GP register
        A64Inst::SimdSmov {
            rd,
            rn,
            q,
            size,
            idx,
        } => {
            let (lo, hi) = state.read_vreg128(*rn);
            let eb = 1usize << size;
            let signed = to_signed(simd_get_elem(lo, hi, *idx as usize, eb), *size);
            let val = if *q == 1 {
                signed as u64
            } else {
                (signed as i32 as u32) as u64
            };
            write_gp(state, *rd, val);
            Ok(Some(ExecResult::Continue))
        }
        // Shift left by immediate
        A64Inst::SimdShlImm {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            simd_unop(state, *rd, *rn, *q, *size, |a| a.wrapping_shl(*imm as u32));
            Ok(Some(ExecResult::Continue))
        }
        // SLI: shift left and insert — shifted bits from Rn into Rd, other bits preserved
        A64Inst::SimdSli {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            let shift = *imm as u32;
            let mask = element_mask(*size) << shift;
            simd_binop_acc(state, *rd, *rn, 0, *q, *size, |acc, a, _| {
                (acc & !mask) | ((a << shift) & mask)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SRI: shift right and insert — shifted bits from Rn into Rd, other bits preserved
        A64Inst::SimdSri {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            let shift = *imm as u32;
            let mask = if shift >= 64 {
                0
            } else {
                element_mask(*size) >> shift
            };
            simd_binop_acc(state, *rd, *rn, 0, *q, *size, |acc, a, _| {
                let shifted = if shift >= 64 { 0 } else { a >> shift };
                (acc & !mask) | (shifted & mask)
            });
            Ok(Some(ExecResult::Continue))
        }
        // Unsigned shift right by immediate (USHR / URSHR)
        A64Inst::SimdUshrImm {
            rd,
            rn,
            q,
            size,
            imm,
            rounding,
        } => {
            let shift = *imm as u32;
            let round = if *rounding { 1u128 << (shift - 1) } else { 0 };
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                ((a as u128 + round) >> shift) as u64
            });
            Ok(Some(ExecResult::Continue))
        }
        // Signed shift right by immediate (SSHR / SRSHR)
        A64Inst::SimdSshrImm {
            rd,
            rn,
            q,
            size,
            imm,
            rounding,
        } => {
            let shift = *imm as u32;
            let round = if *rounding { 1i128 << (shift - 1) } else { 0 };
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let signed = to_signed(a, *size) as i128;
                from_signed(((signed + round) >> shift) as i64, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // USRA / URSRA: unsigned shift right and accumulate: Rd = Rd + ((Rn + round) >> imm)
        A64Inst::SimdUsra {
            rd,
            rn,
            q,
            size,
            imm,
            rounding,
        } => {
            let shift = *imm as u32;
            let round = if *rounding { 1u128 << (shift - 1) } else { 0 };
            simd_binop_acc(state, *rd, *rn, 0, *q, *size, |acc, a, _| {
                acc.wrapping_add(((a as u128 + round) >> shift) as u64)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SSRA / SRSRA: signed shift right and accumulate: Rd = Rd + ((Rn + round) >> imm)
        A64Inst::SimdSsra {
            rd,
            rn,
            q,
            size,
            imm,
            rounding,
        } => {
            let shift = *imm as u32;
            let round = if *rounding { 1i128 << (shift - 1) } else { 0 };
            simd_binop_acc(state, *rd, *rn, 0, *q, *size, |acc, a, _| {
                let shifted = ((to_signed(a, *size) as i128 + round) >> shift) as i64;
                from_signed(to_signed(acc, *size).wrapping_add(shifted), *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SRSHL: signed rounding shift left by register
        A64Inst::SimdSrshl {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let shift = to_signed(b, *size) as i32;
                if shift >= 0 {
                    a.wrapping_shl(shift as u32)
                } else {
                    let s = (-shift) as u32;
                    let signed = to_signed(a, *size);
                    let rounding = 1i64 << (s - 1);
                    from_signed((signed + rounding) >> s, *size)
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        // URSHL: unsigned rounding shift left by register
        A64Inst::SimdUrshl {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let shift = to_signed(b, *size) as i32;
                if shift >= 0 {
                    a.wrapping_shl(shift as u32)
                } else {
                    let s = (-shift) as u32;
                    let rounding = 1u64 << (s - 1);
                    (a + rounding) >> s
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        // SQSHL: signed saturating shift left by immediate
        A64Inst::SimdSqshl {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            let shift = *imm as u32;
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let signed = to_signed(a, *size);
                let result = signed.wrapping_shl(shift);
                let max = (1i64 << (elem_bytes(*size) * 8 - 1)) - 1;
                let min = -(1i64 << (elem_bytes(*size) * 8 - 1));
                from_signed(result.clamp(min, max), *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // UQSHL: unsigned saturating shift left by immediate
        A64Inst::SimdUqshl {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            let shift = *imm as u32;
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let result = a.wrapping_shl(shift);
                let max = element_mask(*size);
                result.min(max)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SQSHLU: signed saturating shift left unsigned by immediate
        A64Inst::SimdSqshlu {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            let shift = *imm as u32;
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let signed = to_signed(a, *size);
                if signed < 0 {
                    0
                } else {
                    let result = (signed as u64).wrapping_shl(shift);
                    result.min(element_mask(*size))
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdNarrow {
            rd,
            rn,
            q,
            source_bits,
            op,
            mode,
        } => {
            simd_narrow(state, *rd, *rn, *q, *source_bits, *op, *mode);
            Ok(Some(ExecResult::Continue))
        }
        // SSHLL: signed shift left long (widening)
        A64Inst::SimdSshll {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            simd_widen_shift(state, *rd, *rn, *q, *size, *imm as u32, true);
            Ok(Some(ExecResult::Continue))
        }
        // USHLL: unsigned shift left long (widening)
        A64Inst::SimdUshll {
            rd,
            rn,
            q,
            size,
            imm,
        } => {
            simd_widen_shift(state, *rd, *rn, *q, *size, *imm as u32, false);
            Ok(Some(ExecResult::Continue))
        }
        // Population count per byte
        A64Inst::SimdCnt { rd, rn, q } => {
            let (lo, hi) = state.read_vreg128(*rn);
            write_simd_result(state, *rd, *q, count_bytes(lo), count_bytes(hi));
            Ok(Some(ExecResult::Continue))
        }

        // ===== Bitwise select/insert =====
        // BSL: Rd = (Rn & Rd) | (Rm & ~Rd) — bitwise select using mask in Rd
        A64Inst::SimdBsl { rd, rn, rm, q } => {
            let (rd_lo, rd_hi) = state.read_vreg128(*rd);
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            write_simd_result(
                state,
                *rd,
                *q,
                (rn_lo & rd_lo) | (rm_lo & !rd_lo),
                (rn_hi & rd_hi) | (rm_hi & !rd_hi),
            );
            Ok(Some(ExecResult::Continue))
        }
        // BIT: Rd = (Rd & ~Rm) | (Rn & Rm) — insert if true
        A64Inst::SimdBit { rd, rn, rm, q } => {
            let (rd_lo, rd_hi) = state.read_vreg128(*rd);
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            write_simd_result(
                state,
                *rd,
                *q,
                (rd_lo & !rm_lo) | (rn_lo & rm_lo),
                (rd_hi & !rm_hi) | (rn_hi & rm_hi),
            );
            Ok(Some(ExecResult::Continue))
        }
        // BIF: Rd = (Rd & Rm) | (Rn & ~Rm) — insert if false
        A64Inst::SimdBif { rd, rn, rm, q } => {
            let (rd_lo, rd_hi) = state.read_vreg128(*rd);
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            write_simd_result(
                state,
                *rd,
                *q,
                (rd_lo & rm_lo) | (rn_lo & !rm_lo),
                (rd_hi & rm_hi) | (rn_hi & !rm_hi),
            );
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD multiply-accumulate/subtract =====
        // MLA: Rd = Rd + Rn * Rm (element-wise)
        A64Inst::SimdMla {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop_acc(state, *rd, *rn, *rm, *q, *size, |acc, a, b| {
                acc.wrapping_add(a.wrapping_mul(b))
            });
            Ok(Some(ExecResult::Continue))
        }
        // MLS: Rd = Rd - Rn * Rm (element-wise)
        A64Inst::SimdMls {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop_acc(state, *rd, *rn, *rm, *q, *size, |acc, a, b| {
                acc.wrapping_sub(a.wrapping_mul(b))
            });
            Ok(Some(ExecResult::Continue))
        }
        // PMUL: polynomial multiply (byte-wise)
        A64Inst::SimdPmul { rd, rn, rm, q } => {
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            let mut r_lo = 0u64;
            for i in 0..8 {
                let a = ((rn_lo >> (i * 8)) & 0xFF) as u8;
                let b = ((rm_lo >> (i * 8)) & 0xFF) as u8;
                r_lo |= (gf8_mul(a, b) as u64) << (i * 8);
            }
            if *q == 1 {
                let mut r_hi = 0u64;
                for i in 0..8 {
                    let a = ((rn_hi >> (i * 8)) & 0xFF) as u8;
                    let b = ((rm_hi >> (i * 8)) & 0xFF) as u8;
                    r_hi |= (gf8_mul(a, b) as u64) << (i * 8);
                }
                state.write_vreg128(*rd, r_lo, r_hi);
            } else {
                state.write_vreg(*rd, r_lo);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Saturating arithmetic =====
        // SQADD: signed saturating add
        A64Inst::SimdSqadd {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let sa = to_signed(a, *size) as i64;
                let sb = to_signed(b, *size) as i64;
                let sum = sa.wrapping_add(sb);
                saturate_signed(sum, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // UQADD: unsigned saturating add
        A64Inst::SimdUqadd {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let sum = a.wrapping_add(b);
                saturate_unsigned(sum, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SQSUB: signed saturating subtract
        A64Inst::SimdSqsub {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let sa = to_signed(a, *size) as i64;
                let sb = to_signed(b, *size) as i64;
                let diff = sa.wrapping_sub(sb);
                saturate_signed(diff, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // UQSUB: unsigned saturating subtract
        A64Inst::SimdUqsub {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                if a >= b { a - b } else { 0 }
            });
            Ok(Some(ExecResult::Continue))
        }
        // SHSUB: signed halving subtract
        A64Inst::SimdShsub {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let sa = to_signed(a, *size) as i64;
                let sb = to_signed(b, *size) as i64;
                ((sa - sb) / 2) as u64
            });
            Ok(Some(ExecResult::Continue))
        }
        // UHSUB: unsigned halving subtract
        A64Inst::SimdUhsub {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                (a / 2).wrapping_add(b / 2)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SQDMULH: saturating doubling multiply high
        A64Inst::SimdSqdmulh {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let sa = to_signed(a, *size) as i64;
                let sb = to_signed(b, *size) as i64;
                let product = sa.wrapping_mul(sb).wrapping_mul(2);
                // High part: shift right by element size
                let shift = 8 << *size; // 8, 16, 32, 64
                let result = product >> shift;
                saturate_signed(result, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // SQRDMULH: saturating doubling multiply high with rounding
        A64Inst::SimdSqrdmulh {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_binop(state, *rd, *rn, *rm, *q, *size, |a, b| {
                let sa = to_signed(a, *size) as i64;
                let sb = to_signed(b, *size) as i64;
                let product = sa.wrapping_mul(sb).wrapping_mul(2);
                let shift = 8 << *size;
                let rounding = 1i64 << (shift - 1);
                let result = (product.wrapping_add(rounding)) >> shift;
                saturate_signed(result, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // ADDP: integer pairwise add
        A64Inst::SimdAddp {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            let eb = 1u32 << *size; // 1, 2, 4, 8 bytes
            let eb_bits = eb * 8;
            if *q == 1 {
                // Q=1: combine Rn and Rm, pairwise add
                let mut result_lo = 0u64;
                let mut result_hi = 0u64;
                let total_lanes = 128 / eb_bits;
                // Read all elements from Rn (lo) and Rm (hi)
                let mut elems = Vec::with_capacity(total_lanes as usize);
                for i in 0..(total_lanes / 2) {
                    let shift = i * eb_bits;
                    let val = if shift < 64 {
                        (rn_lo >> shift) & ((1u64 << eb_bits) - 1)
                    } else {
                        (rn_hi >> (shift - 64)) & ((1u64 << eb_bits) - 1)
                    };
                    elems.push(val);
                }
                for i in 0..(total_lanes / 2) {
                    let shift = i * eb_bits;
                    let val = if shift < 64 {
                        (rm_lo >> shift) & ((1u64 << eb_bits) - 1)
                    } else {
                        (rm_hi >> (shift - 64)) & ((1u64 << eb_bits) - 1)
                    };
                    elems.push(val);
                }
                // Pairwise add
                for pair in 0..(total_lanes / 2) {
                    let sum =
                        elems[(pair * 2) as usize].wrapping_add(elems[(pair * 2 + 1) as usize]);
                    let out_shift = pair * eb_bits;
                    if out_shift < 64 {
                        result_lo |= sum << out_shift;
                    } else {
                        result_hi |= sum << (out_shift - 64);
                    }
                }
                state.write_vreg128(*rd, result_lo, result_hi);
            } else {
                // Q=0: pairwise add Rn only
                let lanes = 64 / eb_bits;
                let mut result = 0u64;
                for pair in 0..(lanes / 2) {
                    let a = (rn_lo >> (pair * 2 * eb_bits)) & ((1u64 << eb_bits) - 1);
                    let b = (rn_lo >> ((pair * 2 + 1) * eb_bits)) & ((1u64 << eb_bits) - 1);
                    result |= a.wrapping_add(b) << (pair * eb_bits);
                }
                state.write_vreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== SHA crypto =====
        // SHA1C: SHA1 hash update (choose)
        A64Inst::Sha1C { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let result = sha1_hash(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi)[0],
                words_from_u64x2(vm_lo, vm_hi),
                Sha1HashFunction::Choose,
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA1P: SHA1 hash update (parity)
        A64Inst::Sha1P { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let result = sha1_hash(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi)[0],
                words_from_u64x2(vm_lo, vm_hi),
                Sha1HashFunction::Parity,
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA1M: SHA1 hash update (majority)
        A64Inst::Sha1M { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let result = sha1_hash(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi)[0],
                words_from_u64x2(vm_lo, vm_hi),
                Sha1HashFunction::Majority,
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA1SU0: SHA1 schedule update 0
        A64Inst::Sha1Su0 { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let result = sha1_schedule0(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi),
                words_from_u64x2(vm_lo, vm_hi),
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA1SU1: SHA1 schedule update 1
        A64Inst::Sha1Su1 { rd, rn } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let result = sha1_schedule1(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi),
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Sha1H { rd, rn } => {
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let result = sha1_fixed_rotate(words_from_u64x2(vn_lo, vn_hi));
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA256H: SHA256 hash update
        A64Inst::Sha256H { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let (result, _) = sha256_hash(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi),
                words_from_u64x2(vm_lo, vm_hi),
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA256H2: SHA256 hash update (half)
        A64Inst::Sha256H2 { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let (_, result) = sha256_hash(
                words_from_u64x2(vn_lo, vn_hi),
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vm_lo, vm_hi),
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA256SU0: SHA256 schedule update 0
        A64Inst::Sha256Su0 { rd, rn } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let result = sha256_schedule0(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi),
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }
        // SHA256SU1: SHA256 schedule update 1
        A64Inst::Sha256Su1 { rd, rn, rm } => {
            let (vd_lo, vd_hi) = state.read_vreg128(*rd);
            let (vn_lo, vn_hi) = state.read_vreg128(*rn);
            let (vm_lo, vm_hi) = state.read_vreg128(*rm);
            let result = sha256_schedule1(
                words_from_u64x2(vd_lo, vd_hi),
                words_from_u64x2(vn_lo, vn_hi),
                words_from_u64x2(vm_lo, vm_hi),
            );
            let (r_lo, r_hi) = words_to_u64x2(result);
            state.write_vreg128(*rd, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::AesEncrypt { rd, rn } => {
            let (dst_lo, dst_hi) = state.read_vreg128(*rd);
            let (src_lo, src_hi) = state.read_vreg128(*rn);
            let result = aes_round(
                bytes_from_u64x2(dst_lo, dst_hi),
                bytes_from_u64x2(src_lo, src_hi),
                false,
            );
            let (lo, hi) = bytes_to_u64x2(result);
            state.write_vreg128(*rd, lo, hi);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::AesDecrypt { rd, rn } => {
            let (dst_lo, dst_hi) = state.read_vreg128(*rd);
            let (src_lo, src_hi) = state.read_vreg128(*rn);
            let result = aes_round(
                bytes_from_u64x2(dst_lo, dst_hi),
                bytes_from_u64x2(src_lo, src_hi),
                true,
            );
            let (lo, hi) = bytes_to_u64x2(result);
            state.write_vreg128(*rd, lo, hi);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::AesMixColumns { rd, rn } => {
            let (src_lo, src_hi) = state.read_vreg128(*rn);
            let result = aes_mix_columns(bytes_from_u64x2(src_lo, src_hi), false);
            let (lo, hi) = bytes_to_u64x2(result);
            state.write_vreg128(*rd, lo, hi);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::AesInverseMixColumns { rd, rn } => {
            let (src_lo, src_hi) = state.read_vreg128(*rn);
            let result = aes_mix_columns(bytes_from_u64x2(src_lo, src_hi), true);
            let (lo, hi) = bytes_to_u64x2(result);
            state.write_vreg128(*rd, lo, hi);
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD unary integer =====
        // ABS: absolute value per element
        A64Inst::SimdAbs { rd, rn, q, size } => {
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let s = to_signed(a, *size);
                from_signed(s.unsigned_abs() as i64, *size)
            });
            Ok(Some(ExecResult::Continue))
        }
        // CLS: count leading sign bits per element (consecutive bits matching sign, minus 1)
        A64Inst::SimdCls { rd, rn, q, size } => {
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let bits = 8u32 << *size;
                let mask = element_mask(*size);
                let val = a & mask;
                // count leading bits that match the sign bit
                let leading = if (val >> (bits - 1)) & 1 == 0 {
                    val.leading_zeros() - (64 - bits)
                } else {
                    (!val & mask).leading_zeros() - (64 - bits)
                };
                (leading - 1) as u64
            });
            Ok(Some(ExecResult::Continue))
        }
        // CLZ: count leading zeros per element
        A64Inst::SimdClz { rd, rn, q, size } => {
            simd_unop(state, *rd, *rn, *q, *size, |a| {
                let mask = element_mask(*size);
                (a & mask).leading_zeros() as u64
            });
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD FP compare with zero =====
        A64Inst::SimdFcmgtZero { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a > 0.0 {
                    f64::from_bits(0xFFFFFFFFFFFFFFFF)
                } else {
                    0.0
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmgeZero { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a >= 0.0 {
                    f64::from_bits(0xFFFFFFFFFFFFFFFF)
                } else {
                    0.0
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmeqZero { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a == 0.0 {
                    f64::from_bits(0xFFFFFFFFFFFFFFFF)
                } else {
                    0.0
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmleZero { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a <= 0.0 {
                    f64::from_bits(0xFFFFFFFFFFFFFFFF)
                } else {
                    0.0
                }
            });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SimdFcmltZero { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a < 0.0 {
                    f64::from_bits(0xFFFFFFFFFFFFFFFF)
                } else {
                    0.0
                }
            });
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD FP estimate =====
        // FRECPE: reciprocal estimate (1.0 / x, approximated)
        A64Inst::SimdFrecpe { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a == 0.0 { f64::INFINITY } else { 1.0 / a }
            });
            Ok(Some(ExecResult::Continue))
        }
        // FRSQRTE: reciprocal square root estimate (1.0 / sqrt(x), approximated)
        A64Inst::SimdFrsqrte { rd, rn, q, size } => {
            simd_fp_unop(state, *rd, *rn, *q, *size, |a| {
                if a == 0.0 {
                    f64::INFINITY
                } else {
                    1.0 / a.sqrt()
                }
            });
            Ok(Some(ExecResult::Continue))
        }

        // ===== Scalar FP fused negate-multiply-add/sub =====
        // FNMADD: Rd = -(Rn * Rm) - Ra
        A64Inst::Fnmadd {
            rd,
            rn,
            rm,
            ra,
            is_64,
        } => {
            if *is_64 {
                let result = -(state.read_dreg(*rn) * state.read_dreg(*rm)) - state.read_dreg(*ra);
                state.write_dreg(*rd, result);
            } else {
                let result = -(state.read_sreg(*rn) * state.read_sreg(*rm)) - state.read_sreg(*ra);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        // FNMSUB: Rd = -(Rn * Rm) + Ra
        A64Inst::Fnmsub {
            rd,
            rn,
            rm,
            ra,
            is_64,
        } => {
            if *is_64 {
                let result = -(state.read_dreg(*rn) * state.read_dreg(*rm)) + state.read_dreg(*ra);
                state.write_dreg(*rd, result);
            } else {
                let result = -(state.read_sreg(*rn) * state.read_sreg(*rm)) + state.read_sreg(*ra);
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Scalar FP max/min (NaN-aware) =====
        // FMAXNM: if either is NaN, return the non-NaN; if both NaN, return NaN
        A64Inst::Fmaxnm { rd, rn, rm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*rn);
                let b = state.read_dreg(*rm);
                let result = if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.max(b)
                };
                state.write_dreg(*rd, result);
            } else {
                let a = state.read_sreg(*rn);
                let b = state.read_sreg(*rm);
                let result = if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.max(b)
                };
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        // FMINNM: if either is NaN, return the non-NaN; if both NaN, return NaN
        A64Inst::Fminnm { rd, rn, rm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*rn);
                let b = state.read_dreg(*rm);
                let result = if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.min(b)
                };
                state.write_dreg(*rd, result);
            } else {
                let a = state.read_sreg(*rn);
                let b = state.read_sreg(*rm);
                let result = if a.is_nan() {
                    b
                } else if b.is_nan() {
                    a
                } else {
                    a.min(b)
                };
                state.write_sreg(*rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== FP conditional compare =====
        // FCCMP: compare Rn and Rm if cond is true, else set NZCV to imm4
        A64Inst::Fccmp {
            rn,
            rm,
            nzcv,
            cond,
            is_64,
        } => {
            let cond_enum = crate::state::Condition::from_bits(*cond);
            if state.eval_cond(cond_enum) {
                let (a, b) = if *is_64 {
                    (state.read_dreg(*rn), state.read_dreg(*rm))
                } else {
                    (state.read_sreg(*rn) as f64, state.read_sreg(*rm) as f64)
                };
                fp_set_flags(state, a, b);
            } else {
                state.nzcv = (*nzcv as u32) << 28;
            }
            Ok(Some(ExecResult::Continue))
        }
        // FCCMPE: same as FCCMP but signals on NaN
        A64Inst::Fccmpe {
            rn,
            rm,
            nzcv,
            cond,
            is_64,
        } => {
            let cond_enum = crate::state::Condition::from_bits(*cond);
            if state.eval_cond(cond_enum) {
                let (a, b) = if *is_64 {
                    (state.read_dreg(*rn), state.read_dreg(*rm))
                } else {
                    (state.read_sreg(*rn) as f64, state.read_sreg(*rm) as f64)
                };
                if a.is_nan() || b.is_nan() {
                    fp_set_unordered_flags(state, true);
                } else {
                    fp_set_flags(state, a, b);
                }
            } else {
                state.nzcv = (*nzcv as u32) << 28;
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== FP to integer (round to nearest with ties away) =====
        // FCVTAS: float → signed integer, round to nearest with ties away from zero
        A64Inst::Fcvtas {
            rd,
            rn,
            int_width,
            fp_is_64,
        } => {
            let value = if *fp_is_64 {
                state.read_dreg(*rn)
            } else {
                state.read_sreg(*rn) as f64
            };
            let rounded = value.round();
            let result = match int_width {
                Width::W32 => (rounded as i32) as u32 as u64,
                Width::W64 => rounded as i64 as u64,
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Fcvtau {
            rd,
            rn,
            int_width,
            fp_is_64,
        } => {
            let value = if *fp_is_64 {
                state.read_dreg(*rn)
            } else {
                state.read_sreg(*rn) as f64
            };
            let rounded = value.round();
            let result = match int_width {
                Width::W32 => (rounded as u32) as u64,
                Width::W64 => rounded as u64,
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD table lookup (TBL/TBX) =====
        A64Inst::SimdTbl {
            rd,
            rn,
            rm,
            q,
            len,
            is_tbx,
        } => {
            let (idx_lo, idx_hi) = state.read_vreg128(*rm);
            let base = *rn as usize;
            let num_regs = *len + 1;
            let (table_buf, table_len) = simd_table_bytes(state, base, num_regs, *q);
            let table_bytes = &table_buf[..table_len];
            let num_bytes = if *q == 1 { 16 } else { 8 };
            let dst_lo = if *is_tbx { state.read_vreg(*rd) } else { 0u64 };
            let dst_hi = if *is_tbx {
                state.read_vreg128(*rd).1
            } else {
                0u64
            };
            let (mut r_lo, mut r_hi) = (dst_lo, dst_hi);
            for i in 0..num_bytes {
                let idx = if i < 8 {
                    ((idx_lo >> (i * 8)) & 0xFF) as usize
                } else {
                    ((idx_hi >> ((i - 8) * 8)) & 0xFF) as usize
                };
                if idx < table_bytes.len() {
                    let byte = table_bytes[idx] as u64;
                    if i < 8 {
                        r_lo = (r_lo & !(0xFF << (i * 8))) | (byte << (i * 8));
                    } else {
                        r_hi = (r_hi & !(0xFF << ((i - 8) * 8))) | (byte << ((i - 8) * 8));
                    }
                }
            }
            write_simd_result(state, *rd, *q, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD ZIP (ZIP1/ZIP2) =====
        A64Inst::SimdZip {
            rd,
            rn,
            rm,
            q,
            size,
            part,
        } => {
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            let eb = 1usize << *size; // element bytes
            let total_elems = if *q == 1 { 16 } else { 8 } / eb;
            let half = total_elems / 2;
            let skip = if *part == 2 { half } else { 0 };
            let mut r_lo = 0u64;
            let mut r_hi = 0u64;
            for i in 0..half {
                let a = simd_get_elem(rn_lo, rn_hi, skip + i, eb);
                let b = simd_get_elem(rm_lo, rm_hi, skip + i, eb);
                simd_set_elem(&mut r_lo, &mut r_hi, i * 2, eb, a);
                simd_set_elem(&mut r_lo, &mut r_hi, i * 2 + 1, eb, b);
            }
            if *q == 1 {
                state.write_vreg128(*rd, r_lo, r_hi);
            } else {
                state.write_vreg(*rd, r_lo);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD UZP (UZP1/UZP2) =====
        A64Inst::SimdUzp {
            rd,
            rn,
            rm,
            q,
            size,
            part,
        } => {
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            let eb = 1usize << *size;
            let total_elems = if *q == 1 { 16 } else { 8 } / eb;
            let half = total_elems / 2;
            let skip = if *part == 2 { 1 } else { 0 };
            let mut r_lo = 0u64;
            let mut r_hi = 0u64;
            for i in 0..half {
                let src_idx = skip + i * 2;
                let from_rn = simd_get_elem(rn_lo, rn_hi, src_idx, eb);
                let from_rm = simd_get_elem(rm_lo, rm_hi, src_idx, eb);
                simd_set_elem(&mut r_lo, &mut r_hi, i, eb, from_rn);
                simd_set_elem(&mut r_lo, &mut r_hi, half + i, eb, from_rm);
            }
            write_simd_result(state, *rd, *q, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD TRN (TRN1/TRN2) =====
        A64Inst::SimdTrn {
            rd,
            rn,
            rm,
            q,
            size,
            part,
        } => {
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            let eb = 1usize << *size;
            let total_elems = if *q == 1 { 16 } else { 8 } / eb;
            let half = total_elems / 2;
            let skip = if *part == 2 { 1 } else { 0 };
            let mut r_lo = 0u64;
            let mut r_hi = 0u64;
            for i in 0..half {
                let a = simd_get_elem(rn_lo, rn_hi, skip + i * 2, eb);
                let b = simd_get_elem(rm_lo, rm_hi, skip + i * 2, eb);
                simd_set_elem(&mut r_lo, &mut r_hi, i * 2, eb, a);
                simd_set_elem(&mut r_lo, &mut r_hi, i * 2 + 1, eb, b);
            }
            write_simd_result(state, *rd, *q, r_lo, r_hi);
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD reverse elements (REV16/REV32/REV64) =====
        A64Inst::SimdRev {
            rd,
            rn,
            q,
            size,
            opc,
        } => {
            let elem_bits = 8u32 << *opc; // 16, 32, or 64
            let sub_elem_bits = 8u32 << *size;
            if sub_elem_bits >= elem_bits {
                // Invalid: skip
                let (lo, hi) = state.read_vreg128(*rn);
                if *q == 1 {
                    state.write_vreg128(*rd, lo, hi);
                } else {
                    state.write_vreg(*rd, lo);
                }
            } else {
                let (lo, hi) = state.read_vreg128(*rn);
                let num_chunks = if *q == 1 {
                    128 / elem_bits
                } else {
                    64 / elem_bits
                };
                let sub_per_chunk = elem_bits / sub_elem_bits;
                let mut r_lo = 0u64;
                let mut r_hi = 0u64;
                for chunk in 0..num_chunks {
                    let base_bit = chunk * elem_bits;
                    for j in 0..sub_per_chunk {
                        let src_bit = base_bit + j * sub_elem_bits;
                        let dst_bit = base_bit + (sub_per_chunk - 1 - j) * sub_elem_bits;
                        let val = simd_extract_bits(lo, hi, src_bit, sub_elem_bits);
                        simd_insert_bits(&mut r_lo, &mut r_hi, dst_bit, sub_elem_bits, val);
                    }
                }
                if *q == 1 {
                    state.write_vreg128(*rd, r_lo, r_hi);
                } else {
                    state.write_vreg(*rd, r_lo);
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== SIMD extract (EXT) =====
        // EXT extracts 16 bytes (q=1) or 8 bytes (q=0) from concatenated Rn:Rm at byte offset imm4.
        A64Inst::SimdExt {
            rd,
            rn,
            rm,
            q,
            imm4,
        } => {
            let (rn_lo, rn_hi) = state.read_vreg128(*rn);
            let (rm_lo, rm_hi) = state.read_vreg128(*rm);
            let width = if *q == 1 { 16 } else { 8 };
            let mut rn_bytes = [0u8; 16];
            rn_bytes[..8].copy_from_slice(&rn_lo.to_le_bytes());
            rn_bytes[8..].copy_from_slice(&rn_hi.to_le_bytes());
            let mut rm_bytes = [0u8; 16];
            rm_bytes[..8].copy_from_slice(&rm_lo.to_le_bytes());
            rm_bytes[8..].copy_from_slice(&rm_hi.to_le_bytes());

            // Architecturally EXT selects from Vn followed by Vm, with imm4
            // expressed in bytes from the least-significant end of Vn.
            let mut concatenated = [0u8; 32];
            concatenated[..width].copy_from_slice(&rn_bytes[..width]);
            concatenated[width..width * 2].copy_from_slice(&rm_bytes[..width]);
            let offset = *imm4 as usize;
            let selected = &concatenated[offset..offset + width];
            let low = u64::from_le_bytes(selected[..8].try_into().unwrap());
            let high = if width == 16 {
                u64::from_le_bytes(selected[8..].try_into().unwrap())
            } else {
                0
            };
            state.write_vreg128(*rd, low, high);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Across-lane reductions =====
        A64Inst::SimdAddv { rd, rn, q, size } => {
            let (lo, hi) = state.read_vreg128(*rn);
            let eb = elem_bytes(*size);
            let bits = if *q == 1 { 128 } else { 64 };
            let lanes = bits / (eb as u32 * 8);
            let mask = element_mask(*size);
            let mut sum = 0u64;
            for i in 0..lanes {
                let shift = (i as u64) * (eb as u64 * 8);
                let elem = if shift < 64 {
                    (lo >> shift) & mask
                } else {
                    (hi >> (shift - 64)) & mask
                };
                sum = sum.wrapping_add(elem);
            }
            // Result in lowest element, zero rest
            let result = sum & mask;
            state.write_vreg(*rd, result);
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::SimdSmaxv { rd, rn, q, size } | A64Inst::SimdSminv { rd, rn, q, size } => {
            let is_max = matches!(inst, A64Inst::SimdSmaxv { .. });
            let (lo, hi) = state.read_vreg128(*rn);
            let eb = elem_bytes(*size);
            let bits = if *q == 1 { 128 } else { 64 };
            let lanes = bits / (eb as u32 * 8);
            let mask = element_mask(*size);
            let mut best = if is_max { i64::MIN } else { i64::MAX };
            for i in 0..lanes {
                let shift = (i as u64) * (eb as u64 * 8);
                let elem = if shift < 64 {
                    (lo >> shift) & mask
                } else {
                    (hi >> (shift - 64)) & mask
                };
                let signed = to_signed(elem, *size);
                if is_max {
                    best = best.max(signed);
                } else {
                    best = best.min(signed);
                }
            }
            state.write_vreg(*rd, from_signed(best, *size));
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::SimdUmaxv { rd, rn, q, size } | A64Inst::SimdUminv { rd, rn, q, size } => {
            let is_max = matches!(inst, A64Inst::SimdUmaxv { .. });
            let (lo, hi) = state.read_vreg128(*rn);
            let eb = elem_bytes(*size);
            let bits = if *q == 1 { 128 } else { 64 };
            let lanes = bits / (eb as u32 * 8);
            let mask = element_mask(*size);
            let mut best = if is_max { 0u64 } else { u64::MAX };
            for i in 0..lanes {
                let shift = (i as u64) * (eb as u64 * 8);
                let elem = if shift < 64 {
                    (lo >> shift) & mask
                } else {
                    (hi >> (shift - 64)) & mask
                };
                if is_max {
                    best = best.max(elem);
                } else {
                    best = best.min(elem);
                }
            }
            state.write_vreg(*rd, best & mask);
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::SimdFmaxv {
            rd,
            rn,
            q: _,
            size: _,
        }
        | A64Inst::SimdFminv {
            rd,
            rn,
            q: _,
            size: _,
        } => {
            let is_max = matches!(inst, A64Inst::SimdFmaxv { .. });
            let (lo, _hi) = state.read_vreg128(*rn); // FP reductions require Q=1, use full 128
            // FP reductions: 4x f32 lanes in lower 128 bits
            let mut best = if is_max {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
            for i in 0..4u32 {
                let bits32 = ((lo >> (i * 32)) & 0xFFFFFFFF) as u32;
                let val = f32::from_bits(bits32);
                if val.is_nan() {
                    continue;
                }
                if is_max {
                    best = best.max(val);
                } else {
                    best = best.min(val);
                }
            }
            // Write result to lowest element
            state.write_vreg(*rd, best.to_bits() as u64);
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::SimdFmaxnmv {
            rd,
            rn,
            q: _,
            size: _,
        }
        | A64Inst::SimdFminnmv {
            rd,
            rn,
            q: _,
            size: _,
        } => {
            let is_max = matches!(inst, A64Inst::SimdFmaxnmv { .. });
            let (lo, _hi) = state.read_vreg128(*rn);
            // NaN-aware: if either operand is NaN, return non-NaN
            let mut best = if is_max {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
            for i in 0..4u32 {
                let bits32 = ((lo >> (i * 32)) & 0xFFFFFFFF) as u32;
                let val = f32::from_bits(bits32);
                if is_max {
                    best = best.max(val); // f32::max propagates NaN correctly
                } else {
                    best = best.min(val);
                }
            }
            state.write_vreg(*rd, best.to_bits() as u64);
            Ok(Some(ExecResult::Continue))
        }

        // FRECPS: reciprocal estimate step: Vd = 2.0 - Vn * Vm
        A64Inst::SimdFrecps {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| 2.0 - a * b);
            Ok(Some(ExecResult::Continue))
        }
        // FRSQRTS: reciprocal sqrt estimate step: Vd = (3.0 - Vn * Vm) / 2.0
        A64Inst::SimdFrsqrts {
            rd,
            rn,
            rm,
            q,
            size,
        } => {
            simd_fp_binop(state, *rd, *rn, *rm, *q, *size, |a, b| (3.0 - a * b) / 2.0);
            Ok(Some(ExecResult::Continue))
        }
        _ => Ok(None),
    }
}

/// Set NZCV flags for floating-point comparison (FCMP).
fn fp_set_flags(state: &mut CpuState, a: f64, b: f64) {
    if a.is_nan() || b.is_nan() {
        // NaN: N=0, Z=0, C=1, V=1
        state.nzcv = C_FLAG | V_FLAG;
    } else if a == b {
        // Equal: N=0, Z=1, C=1, V=0
        state.nzcv = Z_FLAG | C_FLAG;
    } else if a < b {
        // Less than: N=1, Z=0, C=0, V=0
        state.nzcv = N_FLAG;
    } else {
        // Greater than: N=0, Z=0, C=1, V=0
        state.nzcv = C_FLAG;
    }
}

/// Set the architectural unordered result. Signaling comparisons also set
/// FPSR.IOC; quiet comparisons retain the same NZCV without the exception bit.
fn fp_set_unordered_flags(state: &mut CpuState, signaling: bool) {
    state.nzcv = C_FLAG | V_FLAG;
    if signaling {
        state.fpsr |= 1 << 0;
    }
}

/// Convert ARM 8-bit floating-point immediate to f64.
///
/// Encoding: bit[7] is the sign, bit[6] selects the exponent range,
/// bits[5:4] extend the exponent, and bits[3:0] encode the fraction.
/// The unbiased exponent is `((!bit[6]) : bits[5:4]) - 3`.
fn fp_imm_to_f64(imm8: u8) -> f64 {
    let sign = if imm8 >> 7 != 0 { -1.0 } else { 1.0 };
    let exponent = (((!(imm8 >> 6) & 1) << 2) | ((imm8 >> 4) & 0x3)) as i32 - 3;
    let mantissa = (imm8 & 0xF) as f64;
    sign * 2.0f64.powi(exponent) * (1.0 + mantissa / 16.0)
}

// ===== SIMD helpers =====

/// Element mask for comparison results: all-ones for the given element size.
fn element_mask(size: u8) -> u64 {
    match size {
        0 => 0xFF,
        1 => 0xFFFF,
        2 => 0xFFFFFFFF,
        3 => 0xFFFFFFFFFFFFFFFF,
        _ => 0xFFFFFFFFFFFFFFFF,
    }
}

/// Convert unsigned element to signed for the given size.
fn to_signed(val: u64, size: u8) -> i64 {
    match size {
        0 => val as i8 as i64,
        1 => val as i16 as i64,
        2 => val as i32 as i64,
        3 => val as i64,
        _ => val as i64,
    }
}

/// Convert signed value back to unsigned element for the given size.
fn from_signed(val: i64, size: u8) -> u64 {
    match size {
        0 => val as i8 as u64,
        1 => val as i16 as u64,
        2 => val as i32 as u64,
        3 => val as u64,
        _ => val as u64,
    }
}

/// Count set bits per byte in a 64-bit word.
fn count_bytes(word: u64) -> u64 {
    let mut result = 0u64;
    for i in 0..8 {
        let byte = ((word >> (i * 8)) & 0xFF) as u8;
        result |= (byte.count_ones() as u64) << (i * 8);
    }
    result
}

/// Element width in bytes: size 0→1 byte, 1→2 bytes, 2→4 bytes, 3→8 bytes.
fn elem_bytes(size: u8) -> u8 {
    1u8 << size
}

/// Commit an A64 SIMD vector result. A 64-bit (Q=0) operation writes the
/// low half and clears the upper 64 bits of the architectural V register.
fn write_simd_result(state: &mut CpuState, rd: u8, q: u8, low: u64, high: u64) {
    state.write_vreg128(rd, low, if q == 1 { high } else { 0 });
}

/// Apply a binary operation element-wise across SIMD register lanes.
/// q=0: D register (64 bits), q=1: Q register (128 bits).
fn simd_binop(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    rm: u8,
    q: u8,
    size: u8,
    op: impl Fn(u64, u64) -> u64,
) {
    let (a_lo, a_hi) = state.read_vreg128(rn);
    let (b_lo, b_hi) = state.read_vreg128(rm);

    let eb = elem_bytes(size);
    let bits = if q == 1 { 128 } else { 64 };
    let lanes = bits / (eb as u32 * 8);

    let (mut r_lo, mut r_hi) = (0u64, 0u64);
    let mask = element_mask(size);

    for i in 0..lanes {
        let shift = (i as u64) * (eb as u64 * 8);
        let a_elem = if shift < 64 {
            (a_lo >> shift) & mask
        } else {
            (a_hi >> (shift - 64)) & mask
        };
        let b_elem = if shift < 64 {
            (b_lo >> shift) & mask
        } else {
            (b_hi >> (shift - 64)) & mask
        };
        let result = op(a_elem, b_elem) & mask;
        if shift < 64 {
            r_lo |= result << shift;
        } else {
            r_hi |= result << (shift - 64);
        }
    }

    write_simd_result(state, rd, q, r_lo, r_hi);
}

/// Apply a unary operation element-wise across SIMD register lanes.
fn simd_unop(state: &mut CpuState, rd: u8, rn: u8, q: u8, size: u8, op: impl Fn(u64) -> u64) {
    let (a_lo, a_hi) = state.read_vreg128(rn);

    let eb = elem_bytes(size);
    let bits = if q == 1 { 128 } else { 64 };
    let lanes = bits / (eb as u32 * 8);

    let (mut r_lo, mut r_hi) = (0u64, 0u64);
    let mask = element_mask(size);

    for i in 0..lanes {
        let shift = (i as u64) * (eb as u64 * 8);
        let a_elem = if shift < 64 {
            (a_lo >> shift) & mask
        } else {
            (a_hi >> (shift - 64)) & mask
        };
        let result = op(a_elem) & mask;
        if shift < 64 {
            r_lo |= result << shift;
        } else {
            r_hi |= result << (shift - 64);
        }
    }

    write_simd_result(state, rd, q, r_lo, r_hi);
}

/// Apply a binary FP operation element-wise across SIMD register lanes.
/// size: 0=f32, 1=f64.
fn simd_fp_binop(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    rm: u8,
    q: u8,
    size: u8,
    op: impl Fn(f64, f64) -> f64,
) {
    if size == 1 {
        let lanes = if q == 1 { 2 } else { 1 };
        let (rn_lo, rn_hi) = state.read_vreg128(rn);
        let (rm_lo, rm_hi) = state.read_vreg128(rm);
        let mut result = [0u64; 2];
        for i in 0..lanes {
            let a = f64::from_bits(if i == 0 { rn_lo } else { rn_hi });
            let b = f64::from_bits(if i == 0 { rm_lo } else { rm_hi });
            result[i] = op(a, b).to_bits();
        }
        write_simd_result(state, rd, q, result[0], result[1]);
    } else {
        let lanes = if q == 1 { 4 } else { 2 };
        let (rn_lo, rn_hi) = state.read_vreg128(rn);
        let (rm_lo, rm_hi) = state.read_vreg128(rm);
        let mut result_lo = 0u64;
        let mut result_hi = 0u64;
        for i in 0..lanes {
            let shift = i * 32;
            let a_bits = ((if shift < 64 {
                rn_lo >> shift
            } else {
                rn_hi >> (shift - 64)
            }) & 0xFFFFFFFF) as u32;
            let b_bits = ((if shift < 64 {
                rm_lo >> shift
            } else {
                rm_hi >> (shift - 64)
            }) & 0xFFFFFFFF) as u32;
            let res = op(f32::from_bits(a_bits) as f64, f32::from_bits(b_bits) as f64) as f32;
            let res_bits = res.to_bits() as u64;
            if shift < 64 {
                result_lo |= res_bits << shift;
            } else {
                result_hi |= res_bits << (shift - 64);
            }
        }
        write_simd_result(state, rd, q, result_lo, result_hi);
    }
}

/// Apply a unary FP operation element-wise across SIMD register lanes.
fn simd_fp_unop(state: &mut CpuState, rd: u8, rn: u8, q: u8, size: u8, op: impl Fn(f64) -> f64) {
    if size == 1 {
        let lanes = if q == 1 { 2 } else { 1 };
        let (rn_lo, rn_hi) = state.read_vreg128(rn);
        let mut result = [0u64; 2];
        for i in 0..lanes {
            let a = f64::from_bits(if i == 0 { rn_lo } else { rn_hi });
            result[i] = op(a).to_bits();
        }
        write_simd_result(state, rd, q, result[0], result[1]);
    } else {
        let lanes = if q == 1 { 4 } else { 2 };
        let (rn_lo, rn_hi) = state.read_vreg128(rn);
        let mut result_lo = 0u64;
        let mut result_hi = 0u64;
        for i in 0..lanes {
            let shift = i * 32;
            let a_bits = ((if shift < 64 {
                rn_lo >> shift
            } else {
                rn_hi >> (shift - 64)
            }) & 0xFFFFFFFF) as u32;
            let res = op(f32::from_bits(a_bits) as f64) as f32;
            let res_bits = res.to_bits() as u64;
            if shift < 64 {
                result_lo |= res_bits << shift;
            } else {
                result_hi |= res_bits << (shift - 64);
            }
        }
        write_simd_result(state, rd, q, result_lo, result_hi);
    }
}

/// Apply an accumulate binary operation: Rd[i] = op(Rd[i], Rn[i], Rm[i]).
fn simd_binop_acc(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    rm: u8,
    q: u8,
    size: u8,
    op: impl Fn(u64, u64, u64) -> u64,
) {
    let (a_lo, a_hi) = state.read_vreg128(rn);
    let (b_lo, b_hi) = state.read_vreg128(rm);
    let (acc_lo, acc_hi) = state.read_vreg128(rd);

    let eb = elem_bytes(size);
    let bits = if q == 1 { 128 } else { 64 };
    let lanes = bits / (eb as u32 * 8);

    let (mut r_lo, mut r_hi) = (0u64, 0u64);
    let mask = element_mask(size);

    for i in 0..lanes {
        let shift = (i as u64) * (eb as u64 * 8);
        let a_elem = if shift < 64 {
            (a_lo >> shift) & mask
        } else {
            (a_hi >> (shift - 64)) & mask
        };
        let b_elem = if shift < 64 {
            (b_lo >> shift) & mask
        } else {
            (b_hi >> (shift - 64)) & mask
        };
        let acc_elem = if shift < 64 {
            (acc_lo >> shift) & mask
        } else {
            (acc_hi >> (shift - 64)) & mask
        };
        let result = op(acc_elem, a_elem, b_elem) & mask;
        if shift < 64 {
            r_lo |= result << shift;
        } else {
            r_hi |= result << (shift - 64);
        }
    }

    write_simd_result(state, rd, q, r_lo, r_hi);
}

/// Build a byte table from consecutive SIMD registers for TBL/TBX without heap allocation.
/// `base`: starting register, `num_regs`: how many registers (1..4), `q`: 0=64-bit, 1=128-bit.
fn simd_table_bytes(state: &CpuState, base: usize, num_regs: u8, q: u8) -> ([u8; 64], usize) {
    let mut table = [0u8; 64];
    let mut len = 0usize;
    for i in 0..num_regs {
        let reg = ((base + i as usize) & 31) as u8;
        let (lo, hi) = state.read_vreg128(reg);
        table[len..len + 8].copy_from_slice(&lo.to_le_bytes());
        len += 8;
        if q == 1 {
            table[len..len + 8].copy_from_slice(&hi.to_le_bytes());
            len += 8;
        }
    }
    (table, len)
}

/// Extract a multi-byte element from a (lo, hi) pair.
/// `idx`: element index, `eb`: element size in bytes.
fn simd_get_elem(lo: u64, hi: u64, idx: usize, eb: usize) -> u64 {
    let shift = (idx * eb * 8) as u32;
    let mask = if eb >= 8 {
        u64::MAX
    } else {
        (1u64 << (eb * 8)) - 1
    };
    if shift < 64 {
        (lo >> shift) & mask
    } else {
        (hi >> (shift - 64)) & mask
    }
}

/// Set a multi-byte element in a (lo, hi) pair.
fn simd_set_elem(lo: &mut u64, hi: &mut u64, idx: usize, eb: usize, val: u64) {
    let shift = (idx * eb * 8) as u32;
    let mask = if eb >= 8 {
        u64::MAX
    } else {
        (1u64 << (eb * 8)) - 1
    };
    if shift < 64 {
        *lo = (*lo & !(mask << shift)) | ((val & mask) << shift);
    } else {
        let hshift = shift - 64;
        *hi = (*hi & !(mask << hshift)) | ((val & mask) << hshift);
    }
}

/// Extract `bits` bits starting at position `pos` from (lo, hi).
fn simd_extract_bits(lo: u64, hi: u64, pos: u32, bits: u32) -> u64 {
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if pos + bits <= 64 {
        (lo >> pos) & mask
    } else if pos >= 64 {
        (hi >> (pos - 64)) & mask
    } else {
        let lo_bits = 64 - pos;
        ((lo >> pos) & ((1u64 << lo_bits) - 1))
            | ((hi & ((1u64 << (bits - lo_bits)) - 1)) << lo_bits)
    }
}

/// Insert `bits` bits starting at position `pos` into (lo, hi).
fn simd_insert_bits(lo: &mut u64, hi: &mut u64, pos: u32, bits: u32, val: u64) {
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let val = val & mask;
    if pos + bits <= 64 {
        *lo = (*lo & !(mask << pos)) | (val << pos);
    } else if pos >= 64 {
        let hpos = pos - 64;
        *hi = (*hi & !(mask << hpos)) | (val << hpos);
    } else {
        let lo_bits = 64 - pos;
        let lo_mask = (1u64 << lo_bits) - 1;
        *lo = (*lo & !(lo_mask << pos)) | ((val & lo_mask) << pos);
        let hi_bits = bits - lo_bits;
        let hi_mask = (1u64 << hi_bits) - 1;
        *hi = (*hi & !hi_mask) | ((val >> lo_bits) & hi_mask);
    }
}

/// GF(2^8) polynomial multiply (used by PMUL).
/// Multiplies two bytes as polynomials over GF(2) modulo x^8 + x^4 + x^3 + x + 1.
fn gf8_mul(a: u8, b: u8) -> u8 {
    let mut result = 0u8;
    let mut a = a;
    for i in 0..8 {
        if (b >> i) & 1 != 0 {
            result ^= a;
        }
        let carry = a & 0x80;
        a <<= 1;
        if carry != 0 {
            a ^= 0x1B; // irreducible polynomial x^8 + x^4 + x^3 + x + 1
        }
    }
    result
}

/// Execute a narrowing move or shift-right narrowing operation.
///
/// The source is always all 128 bits of Vn. The packed result is exactly one
/// 64-bit half; Q selects the destination half. Saturation is reported through
/// the sticky FPSR.QC flag.
fn simd_narrow(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    q: u8,
    source_bits: u8,
    op: A64NarrowOp,
    mode: A64NarrowMode,
) {
    debug_assert!(matches!(source_bits, 16 | 32 | 64));
    let (source_low, source_high) = state.read_vreg128(rn);
    let source = (source_low as u128) | ((source_high as u128) << 64);
    let destination_bits = source_bits / 2;
    let source_mask = (1u128 << source_bits) - 1;
    let destination_mask = (1u128 << destination_bits) - 1;
    let lane_count = 128 / source_bits as usize;
    let signed_source = matches!(
        op,
        A64NarrowOp::SaturateSigned | A64NarrowOp::SaturateSignedToUnsigned
    );
    let mut packed = 0u64;
    let mut saturated = false;

    for lane in 0..lane_count {
        let raw = (source >> (lane * source_bits as usize)) & source_mask;
        let value = match mode {
            A64NarrowMode::Move => {
                if signed_source {
                    sign_extend_u128(raw, source_bits)
                } else {
                    raw as i128
                }
            }
            A64NarrowMode::ShiftRight { amount, rounding } => {
                debug_assert!(amount > 0 && amount <= destination_bits);
                let bias = if rounding { 1i128 << (amount - 1) } else { 0 };
                if signed_source {
                    (sign_extend_u128(raw, source_bits) + bias) >> amount
                } else {
                    ((raw + bias as u128) >> amount) as i128
                }
            }
        };

        let narrowed = match op {
            A64NarrowOp::Truncate => (value as u128) & destination_mask,
            A64NarrowOp::SaturateSigned => {
                let min = -(1i128 << (destination_bits - 1));
                let max = (1i128 << (destination_bits - 1)) - 1;
                let clamped = value.clamp(min, max);
                saturated |= clamped != value;
                (clamped as u128) & destination_mask
            }
            A64NarrowOp::SaturateUnsigned | A64NarrowOp::SaturateSignedToUnsigned => {
                let clamped = value.clamp(0, destination_mask as i128);
                saturated |= clamped != value;
                clamped as u128
            }
        };
        packed |= (narrowed as u64) << (lane * destination_bits as usize);
    }

    if saturated {
        state.fpsr |= FPSR_QC;
    }
    if q == 0 {
        state.write_vreg128(rd, packed, 0);
    } else {
        let (old_low, _) = state.read_vreg128(rd);
        state.write_vreg128(rd, old_low, packed);
    }
}

fn sign_extend_u128(value: u128, bits: u8) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

/// Shift left and widen: read 64-bit source half (low when q==0, high when q==1),
/// shift each element left, widen to dst_size=size+1, write 128-bit result.
fn simd_widen_shift(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    q: u8,
    size: u8,
    shift: u32,
    is_signed: bool,
) {
    let (rn_lo, rn_hi) = state.read_vreg128(rn);
    let src_half = if q == 1 { rn_hi } else { rn_lo };
    let src_eb = elem_bytes(size) as u32;
    let dst_size = size + 1;
    let dst_eb = elem_bytes(dst_size) as u32;
    let src_bits = src_eb * 8;
    let dst_bits = dst_eb * 8;
    let src_mask = element_mask(size);
    let dst_mask = element_mask(dst_size);
    let lanes = 64 / src_bits;
    let mut r_lo = 0u64;
    let mut r_hi = 0u64;
    for i in 0..lanes {
        let a = (src_half >> ((i as u32) * src_bits)) & src_mask;
        let widened = if is_signed {
            to_signed(a, size) as u64
        } else {
            a
        };
        let result = (widened << shift) & dst_mask;
        let d = (i as u32) * dst_bits;
        if d < 64 {
            r_lo |= result << d;
        } else {
            r_hi |= result << (d - 64);
        }
    }
    state.write_vreg128(rd, r_lo, r_hi);
}

/// Saturate a signed value to the given element size.
fn saturate_signed(val: i64, size: u8) -> u64 {
    let (min, max) = match size {
        0 => (i8::MIN as i64, i8::MAX as i64),
        1 => (i16::MIN as i64, i16::MAX as i64),
        2 => (i32::MIN as i64, i32::MAX as i64),
        3 => (i64::MIN, i64::MAX),
        _ => (i64::MIN, i64::MAX),
    };
    let clamped = if val < min {
        min
    } else if val > max {
        max
    } else {
        val
    };
    clamped as u64
}

/// Saturate an unsigned value to the given element size.
fn saturate_unsigned(val: u64, size: u8) -> u64 {
    let max = match size {
        0 => u8::MAX as u64,
        1 => u16::MAX as u64,
        2 => u32::MAX as u64,
        3 => u64::MAX,
        _ => u64::MAX,
    };
    if val > max { max } else { val }
}

/// FP comparison register form: result is all-ones or all-zeros per lane.
fn simd_fp_cmp_reg(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    rm: u8,
    q: u8,
    size: u8,
    cmp: impl Fn(f64, f64) -> bool,
) {
    let (rn_lo, rn_hi) = state.read_vreg128(rn);
    let (rm_lo, rm_hi) = state.read_vreg128(rm);
    if size == 1 {
        let lanes = if q == 1 { 2 } else { 1 };
        let mut result = [0u64; 2];
        for i in 0..lanes {
            let a = f64::from_bits(if i == 0 { rn_lo } else { rn_hi });
            let b = f64::from_bits(if i == 0 { rm_lo } else { rm_hi });
            result[i] = if cmp(a, b) { 0xFFFFFFFFFFFFFFFF } else { 0 };
        }
        if q == 1 {
            state.write_vreg128(rd, result[0], result[1]);
        } else {
            state.write_vreg(rd, result[0]);
        }
    } else {
        let lanes = if q == 1 { 4 } else { 2 };
        let mut result_lo = 0u64;
        let mut result_hi = 0u64;
        for i in 0..lanes {
            let shift = i * 32;
            let a_bits = ((if shift < 64 {
                rn_lo >> shift
            } else {
                rn_hi >> (shift - 64)
            }) & 0xFFFFFFFF) as u32;
            let b_bits = ((if shift < 64 {
                rm_lo >> shift
            } else {
                rm_hi >> (shift - 64)
            }) & 0xFFFFFFFF) as u32;
            let a = f32::from_bits(a_bits) as f64;
            let b = f32::from_bits(b_bits) as f64;
            let mask = if cmp(a, b) { 0xFFFFFFFFu64 } else { 0 };
            if shift < 64 {
                result_lo |= mask << shift;
            } else {
                result_hi |= mask << (shift - 64);
            }
        }
        if q == 1 {
            state.write_vreg128(rd, result_lo, result_hi);
        } else {
            state.write_vreg(rd, result_lo);
        }
    }
}

/// FP pairwise operation: combine adjacent pairs from Rn and Rm.
fn simd_fp_pairwise(
    state: &mut CpuState,
    rd: u8,
    rn: u8,
    rm: u8,
    q: u8,
    size: u8,
    op: impl Fn(f64, f64) -> f64,
) {
    let (rn_lo, rn_hi) = state.read_vreg128(rn);
    let (rm_lo, rm_hi) = state.read_vreg128(rm);
    if size == 1 {
        // Double-precision: 1 or 2 pairs
        if q == 1 {
            // Q=1: 2 pairs from 4 elements: (rn[0],rn[1]), (rm[0],rm[1])
            let a0 = f64::from_bits(rn_lo);
            let a1 = f64::from_bits(rn_hi);
            let b0 = f64::from_bits(rm_lo);
            let b1 = f64::from_bits(rm_hi);
            state.write_vreg128(rd, op(a0, a1).to_bits(), op(b0, b1).to_bits());
        } else {
            // Q=0: 1 pair from 2 elements: (rn[0],rn[1])
            let a0 = f64::from_bits(rn_lo);
            let a1 = f64::from_bits(rn_hi);
            state.write_vreg(rd, op(a0, a1).to_bits());
        }
    } else {
        // Single-precision: 2 or 4 pairs
        if q == 1 {
            // Q=1: 4 pairs from 8 elements
            let mut result_lo = 0u64;
            let mut result_hi = 0u64;
            // Pairs from rn: (0,1), (2,3)
            for pair in 0..2 {
                let i = pair * 2;
                let a_bits = ((if i * 32 < 64 {
                    rn_lo >> (i * 32)
                } else {
                    rn_hi >> (i * 32 - 64)
                }) & 0xFFFFFFFF) as u32;
                let b_bits = ((if (i + 1) * 32 < 64 {
                    rn_lo >> ((i + 1) * 32)
                } else {
                    rn_hi >> ((i + 1) * 32 - 64)
                }) & 0xFFFFFFFF) as u32;
                let res = op(f32::from_bits(a_bits) as f64, f32::from_bits(b_bits) as f64) as f32;
                result_lo |= (res.to_bits() as u64) << (pair * 32);
            }
            // Pairs from rm: (0,1), (2,3)
            for pair in 0..2 {
                let i = pair * 2;
                let a_bits = ((if i * 32 < 64 {
                    rm_lo >> (i * 32)
                } else {
                    rm_hi >> (i * 32 - 64)
                }) & 0xFFFFFFFF) as u32;
                let b_bits = ((if (i + 1) * 32 < 64 {
                    rm_lo >> ((i + 1) * 32)
                } else {
                    rm_hi >> ((i + 1) * 32 - 64)
                }) & 0xFFFFFFFF) as u32;
                let res = op(f32::from_bits(a_bits) as f64, f32::from_bits(b_bits) as f64) as f32;
                result_hi |= (res.to_bits() as u64) << (pair * 32);
            }
            state.write_vreg128(rd, result_lo, result_hi);
        } else {
            // Q=0: 2 pairs from 4 elements
            let mut result = 0u64;
            for pair in 0..2 {
                let i = pair * 2;
                let a_bits = ((rn_lo >> (i * 32)) & 0xFFFFFFFF) as u32;
                let b_bits = ((rn_lo >> ((i + 1) * 32)) & 0xFFFFFFFF) as u32;
                let res = op(f32::from_bits(a_bits) as f64, f32::from_bits(b_bits) as f64) as f32;
                result |= (res.to_bits() as u64) << (pair * 32);
            }
            state.write_vreg(rd, result);
        }
    }
}
