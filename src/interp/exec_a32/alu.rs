use super::helpers::{
    REG_PC, apply_shift, decode_arm_imm, read_a32_literal_base, read_a32_reg, write_a32_reg,
};
use crate::callback::MemoryCallbacks;
use crate::decoder::A32Inst;
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::CpuState;

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    _mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<Option<ExecResult>> {
    match inst {
        A32Inst::Nop => Ok(Some(ExecResult::Continue)),

        // ===== Data Processing (Register) =====
        A32Inst::AndReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = lhs & rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::EorReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = lhs ^ rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::SubReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = lhs.wrapping_sub(rhs);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::RsbReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = rhs.wrapping_sub(lhs);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(rhs, lhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::AddReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = lhs.wrapping_add(rhs);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.add_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::AdcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let carry = if state.c_flag() { 1u32 } else { 0 };
            let result = lhs.wrapping_add(rhs).wrapping_add(carry);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.add_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::SbcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let carry = if state.c_flag() { 0u32 } else { 1 };
            let result = lhs.wrapping_sub(rhs).wrapping_sub(carry);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::RscReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let carry = if state.c_flag() { 0u32 } else { 1 };
            let result = rhs.wrapping_sub(lhs).wrapping_sub(carry);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(rhs, lhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::OrrReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = lhs | rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::MovReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let val = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            write_a32_reg(state, *rd, val as u64);
            if *s {
                state.logic_flags_32(val);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::BicReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = lhs & !rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::MvnReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        } => {
            let val = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            let result = !val;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::TstReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            state.logic_flags_32(lhs & rhs);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::TeqReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            state.logic_flags_32(lhs ^ rhs);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::CmpReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            state.sub_flags_32(lhs, rhs, lhs.wrapping_sub(rhs));
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::CmnReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = apply_shift(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
            );
            state.add_flags_32(lhs, rhs, lhs.wrapping_add(rhs));
            Ok(Some(ExecResult::Continue))
        }

        // ===== Data Processing (Immediate) =====
        A32Inst::AndImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = lhs & rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::EorImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = lhs ^ rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::SubImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = lhs.wrapping_sub(rhs);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::RsbImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = rhs.wrapping_sub(lhs);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(rhs, lhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::AddImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            // In Thumb state, ADD (immediate) with PC as its base is the ADR
            // alias and uses Align(PC, 4).  Register-form ADD reads the raw
            // pipelined PC value instead.
            let lhs = if *rn == REG_PC {
                read_a32_literal_base(state, current_pc)
            } else {
                read_a32_reg(state, *rn, current_pc)
            } as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = lhs.wrapping_add(rhs);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.add_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::AdcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let carry = if state.c_flag() { 1u32 } else { 0 };
            let result = lhs.wrapping_add(rhs).wrapping_add(carry);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.add_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::SbcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let carry = if state.c_flag() { 0u32 } else { 1 };
            let result = lhs.wrapping_sub(rhs).wrapping_sub(carry);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(lhs, rhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::RscImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let carry = if state.c_flag() { 0u32 } else { 1 };
            let result = rhs.wrapping_sub(lhs).wrapping_sub(carry);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.sub_flags_32(rhs, lhs, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::TstImm { rn, imm, rotate } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            state.logic_flags_32(lhs & rhs);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::TeqImm { rn, imm, rotate } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            state.logic_flags_32(lhs ^ rhs);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::CmpImm { rn, imm, rotate } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            state.sub_flags_32(lhs, rhs, lhs.wrapping_sub(rhs));
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::CmnImm { rn, imm, rotate } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            state.add_flags_32(lhs, rhs, lhs.wrapping_add(rhs));
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::OrrImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = lhs | rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::MovImm { rd, imm, rotate, s } => {
            let val = decode_arm_imm(*imm, *rotate);
            write_a32_reg(state, *rd, val as u64);
            if *s {
                state.logic_flags_32(val);
            }
            Ok(Some(ExecResult::Continue))
        }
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
        A32Inst::BicImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => {
            let lhs = read_a32_reg(state, *rn, current_pc) as u32;
            let rhs = decode_arm_imm(*imm, *rotate);
            let result = lhs & !rhs;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::MvnImm { rd, imm, rotate, s } => {
            let val = decode_arm_imm(*imm, *rotate);
            let result = !val;
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Multiply =====
        A32Inst::Mul { rd, rm, rs, s } => {
            let a = read_a32_reg(state, *rm, current_pc) as u32;
            let b = read_a32_reg(state, *rs, current_pc) as u32;
            let result = a.wrapping_mul(b);
            write_a32_reg(state, *rd, result as u64);
            if *s {
                state.logic_flags_32(result);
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
                state.logic_flags_32(result);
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
            let a = read_a32_reg(state, *rm, current_pc) as u64;
            let b = read_a32_reg(state, *rs, current_pc) as u64;
            let result = a.wrapping_mul(b);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, (result >> 32) as u64);
            if *s {
                state.logic_flags_64(result);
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
            write_a32_reg(state, *rd_hi, (result >> 32) as u64);
            if *s {
                state.logic_flags_64(result);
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
            let a = read_a32_reg(state, *rm, current_pc) as u64;
            let b = read_a32_reg(state, *rs, current_pc) as u64;
            let acc = ((read_a32_reg(state, *rd_hi, current_pc) as u64) << 32)
                | (read_a32_reg(state, *rd_lo, current_pc) as u64);
            let result = a.wrapping_mul(b).wrapping_add(acc);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, (result >> 32) as u64);
            if *s {
                state.logic_flags_64(result);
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
            let acc = ((read_a32_reg(state, *rd_hi, current_pc) as u64) << 32)
                | (read_a32_reg(state, *rd_lo, current_pc) as u64);
            let result = (a.wrapping_mul(b) as u64).wrapping_add(acc);
            write_a32_reg(state, *rd_lo, result as u32 as u64);
            write_a32_reg(state, *rd_hi, (result >> 32) as u64);
            if *s {
                state.logic_flags_64(result);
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
        A32Inst::Sadd8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = ((a >> (i * 8)) & 0xFF) as i8 as i32;
                let bi = ((b >> (i * 8)) & 0xFF) as i8 as i32;
                result |= (((ai + bi) as u32) & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Ssub8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = ((a >> (i * 8)) & 0xFF) as i8 as i32;
                let bi = ((b >> (i * 8)) & 0xFF) as i8 as i32;
                result |= (((ai - bi) as u32) & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Uadd8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = (a >> (i * 8)) & 0xFF;
                let bi = (b >> (i * 8)) & 0xFF;
                result |= ((ai.wrapping_add(bi)) & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Usub8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = (a >> (i * 8)) & 0xFF;
                let bi = (b >> (i * 8)) & 0xFF;
                result |= ((ai.wrapping_sub(bi)) & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Shadd8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = ((a >> (i * 8)) & 0xFF) as i8 as i32;
                let bi = ((b >> (i * 8)) & 0xFF) as i8 as i32;
                result |= (((ai + bi) >> 1) as u32 & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Shsub8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = ((a >> (i * 8)) & 0xFF) as i8 as i32;
                let bi = ((b >> (i * 8)) & 0xFF) as i8 as i32;
                result |= (((ai - bi) >> 1) as u32 & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Uhadd8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = (a >> (i * 8)) & 0xFF;
                let bi = (b >> (i * 8)) & 0xFF;
                result |= (((ai + bi) >> 1) & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Uhsub8 { rd, rn, rm } => {
            let a = read_a32_reg(state, *rn, current_pc) as u32;
            let b = read_a32_reg(state, *rm, current_pc) as u32;
            let mut result = 0u32;
            for i in 0..4 {
                let ai = (a >> (i * 8)) & 0xFF;
                let bi = (b >> (i * 8)) & 0xFF;
                result |= (((ai.wrapping_sub(bi)) >> 1) & 0xFF) << (i * 8);
            }
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Saturating add/sub =====
        A32Inst::Qadd { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32;
            let m = read_a32_reg(state, *rm, current_pc) as i32;
            let result = m.saturating_add(n);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Qsub { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32;
            let m = read_a32_reg(state, *rm, current_pc) as i32;
            let result = m.saturating_sub(n);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Qdadd { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32;
            let m = read_a32_reg(state, *rm, current_pc) as i32;
            let doubled = n.saturating_mul(2);
            let result = m.saturating_add(doubled);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Qdsub { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as i32;
            let m = read_a32_reg(state, *rm, current_pc) as i32;
            let doubled = n.saturating_mul(2);
            let result = m.saturating_sub(doubled);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Packing =====
        A32Inst::Pkhbt { rd, rn, rm, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let lo = n & 0xFFFF;
            let hi = ((m >> *imm5) & 0xFFFF) << 16;
            write_a32_reg(state, *rd, (lo | hi) as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Pkhtb { rd, rn, rm, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let lo = (n >> *imm5) & 0xFFFF;
            let hi = (m as u32 & 0xFFFF) << 16;
            write_a32_reg(state, *rd, (lo | hi) as u64);
            Ok(Some(ExecResult::Continue))
        }

        // ===== Media: Saturation =====
        A32Inst::Ssat {
            rd,
            rn,
            imm5,
            rm: _,
        } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let sat_imm = (*imm5 as i32) + 1;
            let max_val = (1i32 << (sat_imm - 1)) - 1;
            let min_val = -(1i32 << (sat_imm - 1));
            let val = n as i32;
            let result = val.clamp(min_val, max_val);
            write_a32_reg(state, *rd, result as u32 as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Ssat16 { rd, rn, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let sat_imm = (*imm5 as i32) + 1;
            let max_val = (1i16 << (sat_imm - 1)) - 1;
            let min_val = -(1i16 << (sat_imm - 1));
            let lo = (n as i16).clamp(min_val, max_val) as u16;
            let hi = ((n >> 16) as i16).clamp(min_val, max_val) as u16;
            write_a32_reg(state, *rd, ((hi as u32) << 16 | lo as u32) as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Usat { rd, rn, imm5 } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let max_val = (1u32 << *imm5) - 1;
            let val = n as i32;
            let result = if val < 0 {
                0
            } else {
                (val as u32).min(max_val)
            };
            write_a32_reg(state, *rd, result as u64);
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
            let mut result = 0u32;
            for i in 0..4 {
                let ge = (state.nzcv >> (16 + i)) & 1;
                let val = if ge != 0 {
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
        A32Inst::Smmul { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as i64;
            let m = read_a32_reg(state, *rm, current_pc) as i64;
            let result = ((n * m) >> 32) as u32;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smuad { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let n_lo = (n & 0xFFFF) as i16 as i64;
            let n_hi = ((n >> 16) & 0xFFFF) as i16 as i64;
            let m_lo = (m & 0xFFFF) as i16 as i64;
            let m_hi = ((m >> 16) & 0xFFFF) as i16 as i64;
            let result = (n_lo * m_lo + n_hi * m_hi) as u32;
            write_a32_reg(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Smusd { rd, rn, rm } => {
            let n = read_a32_reg(state, *rn, current_pc) as u32;
            let m = read_a32_reg(state, *rm, current_pc) as u32;
            let n_lo = (n & 0xFFFF) as i16 as i64;
            let n_hi = ((n >> 16) & 0xFFFF) as i16 as i64;
            let m_lo = (m & 0xFFFF) as i16 as i64;
            let m_hi = ((m >> 16) & 0xFFFF) as i16 as i64;
            let result = (n_lo * m_lo - n_hi * m_hi) as u32;
            write_a32_reg(state, *rd, result as u64);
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
            let width = *widthminus1 as u32 + 1;
            let mask = ((1u32 << width) - 1) << *lsbit;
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
            let width = *widthminus1 as u32 + 1;
            let mask = ((1u32 << width) - 1) << *lsbit;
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
            let width = *widthminus1 as u32 + 1;
            let mask = (1u32 << width) - 1;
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
            let width = *widthminus1 as u32 + 1;
            let mask = (1u32 << width) - 1;
            let result = ((n >> *lsbit) & mask) as i32;
            let sign_extend = 32 - width;
            let result = (result << sign_extend) >> sign_extend;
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
            let result = (rotated & 0xFFFF) as u32;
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
            let result = (rotated & 0xFF) as u32;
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
            let lo = (rotated & 0xFF) as u32;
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
