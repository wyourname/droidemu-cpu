use super::helpers::{apply_shift, read_a32_reg, write_a32_reg};
use crate::callback::MemoryCallbacks;
use crate::decoder::{A32Inst, ParallelMode, ParallelOp};
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::CpuState;

const CPSR_Q: u32 = 1 << 27;

// Both signed (width - 1) and unsigned (width) saturation encode the
// exponent of the exclusive upper bound. Use i64 even for SSAT #32.
fn saturate_with_q(state: &mut CpuState, value: i64, imm5: u8, unsigned: bool) -> i64 {
    let limit = 1i64 << imm5;
    let clamped = value.clamp(if unsigned { 0 } else { -limit }, limit - 1);
    if value != clamped {
        state.cpsr_extra |= CPSR_Q;
    }
    clamped
}

fn parallel_add_sub(
    state: &mut CpuState,
    lhs: u32,
    rhs: u32,
    op: ParallelOp,
    mode: ParallelMode,
    unsigned: bool,
) -> u32 {
    use ParallelOp::*;
    let bits = if matches!(op, Add8 | Sub8) { 8 } else { 16 };
    let mask = (1i32 << bits) - 1;
    let sign = 1i32 << (bits - 1);
    let rhs = if matches!(op, Asx | Sax) {
        rhs.rotate_right(16)
    } else {
        rhs
    };
    let mut result = 0;
    let mut ge = 0;
    for lane in 0..32 / bits {
        let shift = lane * bits;
        let extract = |word: u32| {
            let value = (word >> shift) as i32 & mask;
            if unsigned {
                value
            } else {
                (value ^ sign) - sign
            }
        };
        let a = extract(lhs);
        let b = extract(rhs);
        let subtract = match op {
            Sub8 | Sub16 => true,
            Add8 | Add16 => false,
            Asx => lane == 0,
            Sax => lane == 1,
        };
        let wide = if subtract { a - b } else { a + b };
        let value = match mode {
            ParallelMode::SetGe => {
                // Test the full sum/difference before truncation. Halfwords set GE in pairs.
                let set = if unsigned && !subtract {
                    wide > mask
                } else {
                    wide >= 0
                };
                if set {
                    ge |= if bits == 8 {
                        1 << lane
                    } else {
                        3 << (lane * 2)
                    };
                }
                wide
            }
            ParallelMode::Halving => wide >> 1,
            ParallelMode::Saturating if unsigned => wide.clamp(0, mask),
            ParallelMode::Saturating => wide.clamp(-sign, sign - 1),
        };
        result |= ((value & mask) as u32) << shift;
    }
    if mode == ParallelMode::SetGe {
        state.cpsr_extra = (state.cpsr_extra & !0x000f_0000) | (ge << 16);
    }
    result
}

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    _mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<Option<ExecResult>> {
    if let Some(result) = super::data::execute(state, inst, current_pc) {
        return Ok(Some(result));
    }
    match inst {
        A32Inst::Nop => Ok(Some(ExecResult::Continue)),

        A32Inst::MovWide { rd, imm16 } => {
            write_a32_reg(state, *rd, u64::from(*imm16));
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::MovTop { rd, imm16 } => {
            let current = read_a32_reg(state, *rd, current_pc) as u32;
            let result = (current & 0x0000_ffff) | (u32::from(*imm16) << 16);
            write_a32_reg(state, *rd, u64::from(result));
            Ok(Some(ExecResult::Continue))
        }
        // ===== Multiply =====
        A32Inst::Mul { rd, rm, rs, s } => {
            let a = read_a32_reg(state, *rm, current_pc) as u32;
            let b = read_a32_reg(state, *rs, current_pc) as u32;
            let result = a.wrapping_mul(b);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                super::helpers::set_nz_flags(state, result as u64, crate::ir::Width::W32);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Mla { rd, rm, rs, rn, s } => {
            let a = read_a32_reg(state, *rm, current_pc) as u32;
            let b = read_a32_reg(state, *rs, current_pc) as u32;
            let c = read_a32_reg(state, *rn, current_pc) as u32;
            let result = a.wrapping_mul(b).wrapping_add(c);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                super::helpers::set_nz_flags(state, result as u64, crate::ir::Width::W32);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Mls { rd, rn, rm, ra } => {
            let a = read_a32_reg(state, *rm, current_pc) as u32;
            let b = read_a32_reg(state, *rn, current_pc) as u32;
            let c = read_a32_reg(state, *ra, current_pc) as u32;
            let result = c.wrapping_sub(a.wrapping_mul(b));
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Umull {
            rd_lo,
            rd_hi,
            rm,
            rs,
            s,
        } => {
            let a = read_a32_reg(state, *rm, current_pc) as u32 as u64;
            let b = read_a32_reg(state, *rs, current_pc) as u32 as u64;
            let result = a.wrapping_mul(b);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, result >> 32);
            if *s {
                super::helpers::set_nz_flags(state, result, crate::ir::Width::W64);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smull {
            rd_lo,
            rd_hi,
            rm,
            rs,
            s,
        } => {
            let a = read_a32_reg(state, *rm, current_pc) as i32 as i64;
            let b = read_a32_reg(state, *rs, current_pc) as i32 as i64;
            let result = a.wrapping_mul(b) as u64;
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, result >> 32);
            if *s {
                super::helpers::set_nz_flags(state, result, crate::ir::Width::W64);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Umlal {
            rd_lo,
            rd_hi,
            rm,
            rs,
            s,
        } => {
            let a = read_a32_reg(state, *rm, current_pc) as u32 as u64;
            let b = read_a32_reg(state, *rs, current_pc) as u32 as u64;
            let acc = (read_a32_reg(state, *rd_hi, current_pc) << 32)
                | u64::from(read_a32_reg(state, *rd_lo, current_pc) as u32);
            let result = a.wrapping_mul(b).wrapping_add(acc);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, result >> 32);
            if *s {
                super::helpers::set_nz_flags(state, result, crate::ir::Width::W64);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smlal {
            rd_lo,
            rd_hi,
            rm,
            rs,
            s,
        } => {
            let a = read_a32_reg(state, *rm, current_pc) as i32 as i64;
            let b = read_a32_reg(state, *rs, current_pc) as i32 as i64;
            let acc = (read_a32_reg(state, *rd_hi, current_pc) << 32)
                | u64::from(read_a32_reg(state, *rd_lo, current_pc) as u32);
            let result = (a.wrapping_mul(b) as u64).wrapping_add(acc);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, result >> 32);
            if *s {
                super::helpers::set_nz_flags(state, result, crate::ir::Width::W64);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Divide =====
        A32Inst::Sdiv { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as i32;
            let b = read_a32_reg(state, *rm, current_pc) as i32;
            let result = if b == 0 { 0 } else { a.wrapping_div(b) };
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Udiv { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let result = if b == 0 { 0 } else { a.wrapping_div(b) };
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Parallel add/sub =====
        A32Inst::Sadd8 { rd, rn, rm }
        | A32Inst::Ssub8 { rd, rn, rm }
        | A32Inst::Uadd8 { rd, rn, rm }
        | A32Inst::Usub8 { rd, rn, rm }
        | A32Inst::Shadd8 { rd, rn, rm }
        | A32Inst::Shsub8 { rd, rn, rm }
        | A32Inst::Uhadd8 { rd, rn, rm }
        | A32Inst::Uhsub8 { rd, rn, rm }
        | A32Inst::Parallel { rd, rn, rm, .. } => {
            use ParallelMode::{Halving, SetGe};
            use ParallelOp::{Add8, Sub8};
            let (op, mode, unsigned) = match inst {
                A32Inst::Sadd8 { .. } => (Add8, SetGe, false),
                A32Inst::Ssub8 { .. } => (Sub8, SetGe, false),
                A32Inst::Uadd8 { .. } => (Add8, SetGe, true),
                A32Inst::Usub8 { .. } => (Sub8, SetGe, true),
                A32Inst::Shadd8 { .. } => (Add8, Halving, false),
                A32Inst::Shsub8 { .. } => (Sub8, Halving, false),
                A32Inst::Uhadd8 { .. } => (Add8, Halving, true),
                A32Inst::Uhsub8 { .. } => (Sub8, Halving, true),
                A32Inst::Parallel {
                    op, mode, unsigned, ..
                } => (*op, *mode, *unsigned),
                _ => unreachable!("parallel arithmetic dispatch"),
            };
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let result = parallel_add_sub(state, a, b, op, mode, unsigned);
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Saturating add/sub =====
        A32Inst::Qadd { rd, rn, rm }
        | A32Inst::Qsub { rd, rn, rm }
        | A32Inst::Qdadd { rd, rn, rm }
        | A32Inst::Qdsub { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32 as i64;
            let m = read_a32_reg(state, *rm, current_pc) as i32 as i64;
            // QDADD/QDSUB saturate the doubled operand before the final operation.
            let rhs = if matches!(inst, A32Inst::Qdadd { .. } | A32Inst::Qdsub { .. }) {
                saturate_with_q(state, n * 2, 31, false)
            } else {
                n
            };
            let wide = if matches!(inst, A32Inst::Qsub { .. } | A32Inst::Qdsub { .. }) {
                m - rhs
            } else {
                m + rhs
            };
            let result = saturate_with_q(state, wide, 31, false);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Packing =====
        A32Inst::Pkhbt { rd, rn, rm, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let lo = n & 0xFFFF;
            let hi = (m << *imm5) & 0xffff_0000;
            write_a32_reg(state, *rd, (lo | hi) as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Pkhtb { rd, rn, rm, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let lo = apply_shift(m, 2, *imm5) & 0xffff;
            let hi = n & 0xffff_0000;
            write_a32_reg(state, *rd, (lo | hi) as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Saturation =====
        A32Inst::Ssat { rd, rn, imm5, .. }
        | A32Inst::Usat { rd, rn, imm5 }
        | A32Inst::SaturateShifted { rd, rn, imm5, .. } => {
            let input = read_a32_reg(state, *rn, current_pc) as u32;
            let (value, unsigned) = match inst {
                A32Inst::SaturateShifted {
                    asr,
                    shift,
                    unsigned,
                    ..
                } => (
                    apply_shift(input, if *asr { 2 } else { 0 }, *shift),
                    *unsigned,
                ),
                A32Inst::Ssat { .. } => (input, false),
                A32Inst::Usat { .. } => (input, true),
                _ => unreachable!("word saturation dispatch"),
            };
            let result = saturate_with_q(state, value as i32 as i64, *imm5, unsigned);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Ssat16 { rd, rn, imm5 } | A32Inst::Usat16 { rd, rn, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let unsigned = matches!(inst, A32Inst::Usat16 { .. });
            let lo = saturate_with_q(state, n as i16 as i64, *imm5, unsigned) as u16;
            let hi = saturate_with_q(state, (n >> 16) as i16 as i64, *imm5, unsigned) as u16;
            write_a32_reg(state, *rd, u64::from(hi) << 16 | u64::from(lo));
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Reversal =====
        A32Inst::Rev { rd, rn } => {
            let val = read_a32_reg(state, *rn, current_pc) as u32;
            let result = val.swap_bytes();
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Rev16 { rd, rn } => {
            let val = read_a32_reg(state, *rn, current_pc) as u32;
            let result = ((val & 0x00FF00FF) << 8) | ((val & 0xFF00FF00) >> 8);
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Revsh { rd, rn } => {
            let val = read_a32_reg(state, *rn, current_pc) as u16;
            let result = val.swap_bytes() as i16 as i32 as u32;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Rbit { rd, rn } => {
            let val = read_a32_reg(state, *rn, current_pc) as u32;
            let result = val.reverse_bits();
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Select =====
        A32Inst::Sel { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let ge = state.read_cpsr() >> 16;
            let mut result = 0u32;
            for i in 0..4 {
                let val = if ge & (1 << i) != 0 {
                    (a >> (i * 8)) & 0xFF
                } else {
                    (b >> (i * 8)) & 0xFF
                };
                result |= val << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Signed/unsigned multiply =====
        A32Inst::SmlaHalf {
            rd,
            rn,
            rm,
            n_high,
            m_high,
            ..
        }
        | A32Inst::SmulHalf {
            rd,
            rn,
            rm,
            n_high,
            m_high,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let n = (n >> (u32::from(*n_high) * 16)) as i16 as i64;
            let m = (m >> (u32::from(*m_high) * 16)) as i16 as i64;
            let acc = match inst {
                A32Inst::SmlaHalf { ra, .. } => read_a32_reg(state, *ra, current_pc) as i32 as i64,
                A32Inst::SmulHalf { .. } => 0,
                _ => unreachable!("halfword multiply dispatch"),
            };
            let result = n * m + acc;
            if result != result as i32 as i64 {
                state.cpsr_extra |= CPSR_Q;
            }
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smlaw {
            rd, rn, rm, m_high, ..
        }
        | A32Inst::Smulw { rd, rn, rm, m_high } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32 as i64;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let m = (m >> (u32::from(*m_high) * 16)) as i16 as i64;
            let acc = match inst {
                A32Inst::Smlaw { ra, .. } => read_a32_reg(state, *ra, current_pc) as i32 as i64,
                A32Inst::Smulw { .. } => 0,
                _ => unreachable!("word-halfword multiply dispatch"),
            };
            let result = ((n * m) >> 16) + acc;
            if result != result as i32 as i64 {
                state.cpsr_extra |= CPSR_Q;
            }
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::SmlalHalf {
            rd_lo,
            rd_hi,
            rn,
            rm,
            n_high,
            m_high,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let n = (n >> (u32::from(*n_high) * 16)) as i16 as i64;
            let m = (m >> (u32::from(*m_high) * 16)) as i16 as i64;
            let acc = (read_a32_reg(state, *rd_hi, current_pc) << 32)
                | u64::from(read_a32_reg(state, *rd_lo, current_pc) as u32);
            let result = acc.wrapping_add((n * m) as u64);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, result >> 32);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smmul { rd, rn, rm }
        | A32Inst::Smmulr { rd, rn, rm }
        | A32Inst::Smmla { rd, rn, rm, .. }
        | A32Inst::Smmls { rd, rn, rm, .. } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32 as i64;
            let m = read_a32_reg(state, *rm, current_pc) as i32 as i64;
            let (acc, subtract, round) = match inst {
                A32Inst::Smmla { ra, round, .. } => {
                    (read_a32_reg(state, *ra, current_pc) << 32, false, *round)
                }
                A32Inst::Smmls { ra, round, .. } => {
                    (read_a32_reg(state, *ra, current_pc) << 32, true, *round)
                }
                A32Inst::Smmul { .. } => (0, false, false),
                A32Inst::Smmulr { .. } => (0, false, true),
                _ => unreachable!("high-word multiply dispatch"),
            };
            let product = (n * m) as u64;
            let result = if subtract {
                acc.wrapping_sub(product)
            } else {
                acc.wrapping_add(product)
            };
            let result = result.wrapping_add(if round { 0x8000_0000 } else { 0 });
            write_a32_reg(state, *rd, result >> 32);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smuad { rd, rn, rm }
        | A32Inst::Smuadx { rd, rn, rm }
        | A32Inst::Smusd { rd, rn, rm }
        | A32Inst::Smusdx { rd, rn, rm }
        | A32Inst::Smlad { rd, rn, rm, .. }
        | A32Inst::Smlsd { rd, rn, rm, .. } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let (exchange, acc) = match inst {
                A32Inst::Smlad { exchange, ra, .. } | A32Inst::Smlsd { exchange, ra, .. } => (
                    *exchange,
                    read_a32_reg(state, *ra, current_pc) as i32 as i64,
                ),
                A32Inst::Smuadx { .. } | A32Inst::Smusdx { .. } => (true, 0),
                A32Inst::Smuad { .. } | A32Inst::Smusd { .. } => (false, 0),
                _ => unreachable!("dual multiply dispatch"),
            };
            let m = if exchange { m.rotate_right(16) } else { m };
            let lo = (n as i16 as i64) * (m as i16 as i64);
            let hi = ((n >> 16) as i16 as i64) * ((m >> 16) as i16 as i64);
            let subtract = matches!(
                inst,
                A32Inst::Smusd { .. } | A32Inst::Smusdx { .. } | A32Inst::Smlsd { .. }
            );
            // Detect overflow of the complete sum, not an intermediate 32-bit sum.
            let result = (if subtract { lo - hi } else { lo + hi }) + acc;
            if result != result as i32 as i64 {
                state.cpsr_extra |= CPSR_Q;
            }
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smlald {
            rd_lo,
            rd_hi,
            rn,
            rm,
            exchange,
        }
        | A32Inst::Smlsld {
            rd_lo,
            rd_hi,
            rn,
            rm,
            exchange,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let m = if *exchange { m.rotate_right(16) } else { m };
            let lo = (n as i16 as i64) * (m as i16 as i64);
            let hi = ((n >> 16) as i16 as i64) * ((m >> 16) as i16 as i64);
            let product = if matches!(inst, A32Inst::Smlsld { .. }) {
                lo - hi
            } else {
                lo + hi
            };
            let acc = (read_a32_reg(state, *rd_hi, current_pc) << 32)
                | u64::from(read_a32_reg(state, *rd_lo, current_pc) as u32);
            let result = acc.wrapping_add(product as u64);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, result >> 32);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Usad8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = (a >> (i * 8)) & 0xFF;
                let bi = (b >> (i * 8)) & 0xFF;
                result += ai.abs_diff(bi);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Usada8 { rd, rn, rm, ra } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let acc = read_a32_reg(state, *ra, current_pc) as u32;
            let mut result = acc;
            for i in 0..4 {
                let ai = (a >> (i * 8)) & 0xFF;
                let bi = (b >> (i * 8)) & 0xFF;
                result = result.wrapping_add(ai.abs_diff(bi));
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Bitfield =====
        A32Inst::Bfi {
            rd,
            rn,
            lsbit,
            widthminus1,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let d = read_a32_reg(state, *rd, current_pc) as u32;
            let mask = (u32::MAX >> (31 - *widthminus1)) << *lsbit;
            let result = (d & !mask) | ((n << *lsbit) & mask);
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Bfc {
            rd,
            lsbit,
            widthminus1,
        } => {
            let d = read_a32_reg(state, *rd, current_pc) as u32;
            let mask = (u32::MAX >> (31 - *widthminus1)) << *lsbit;
            write_a32_reg(state, *rd, (d & !mask) as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Ubfx {
            rd,
            rn,
            lsbit,
            widthminus1,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let mask = u32::MAX >> (31 - *widthminus1);
            let result = (n >> *lsbit) & mask;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Sbfx {
            rd,
            rn,
            lsbit,
            widthminus1,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let sign_extend = 31 - *widthminus1;
            let result = (((n >> *lsbit) << sign_extend) as i32) >> sign_extend;
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Byte/halfword extend =====
        A32Inst::Sxth { rd, rm, rotate } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let rotated = if *rotate == 0 {
                val
            } else {
                val.rotate_right(*rotate as u32 * 8)
            };
            let result = (rotated as i16) as i32 as u32;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Uxth { rd, rm, rotate } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let rotated = if *rotate == 0 {
                val
            } else {
                val.rotate_right(*rotate as u32 * 8)
            };
            let result = rotated & 0xFFFF;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Sxtb { rd, rm, rotate } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let rotated = if *rotate == 0 {
                val
            } else {
                val.rotate_right(*rotate as u32 * 8)
            };
            let result = (rotated as i8) as i32 as u32;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Uxtb { rd, rm, rotate } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let rotated = if *rotate == 0 {
                val
            } else {
                val.rotate_right(*rotate as u32 * 8)
            };
            let result = rotated & 0xFF;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Sxtb16 { rd, rm, rotate } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let rotated = if *rotate == 0 {
                val
            } else {
                val.rotate_right(*rotate as u32 * 8)
            };
            let lo = (rotated as i8) as i32 as u32 & 0xFFFF;
            let hi = (((rotated >> 16) as i8) as i32 as u32 & 0xFFFF) << 16;
            write_a32_reg(state, *rd, (lo | hi) as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Uxtb16 { rd, rm, rotate } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let rotated = if *rotate == 0 {
                val
            } else {
                val.rotate_right(*rotate as u32 * 8)
            };
            let lo = rotated & 0xFF;
            let hi = ((rotated >> 16) & 0xFF) << 16;
            write_a32_reg(state, *rd, (lo | hi) as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Count leading zeros =====
        A32Inst::Clz { rd, rm } => {
            let val = read_a32_reg(state, *rm, current_pc) as u32;
            let result = val.leading_zeros();
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        _ => Ok(None),
    }
}
