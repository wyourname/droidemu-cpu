use super::ExecResult;
use super::helpers::{
    apply_extend, apply_shift, apply_shift_32, read_gp, read_gp_or_sp, write_gp, write_gp_or_sp,
};
use crate::decoder::A64Inst;
use crate::error::Result;
use crate::ir::{Input, IntegerOp, LogicalKind, Width};
use crate::state::{Condition, CpuState};

pub fn execute(state: &mut CpuState, inst: &A64Inst) -> Result<Option<ExecResult>> {
    match inst {
        // Wide immediate moves
        A64Inst::Movz { rd, imm16, shift } => {
            let val = (*imm16 as u64) << shift;
            write_gp(state, *rd, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Movk {
            rd,
            imm16,
            shift,
            is_64,
        } => {
            let mask = !(0xFFFFu64 << shift);
            let val = (read_gp(state, *rd) & mask) | ((*imm16 as u64) << shift);
            write_gp(state, *rd, if *is_64 { val } else { val as u32 as u64 });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Movn {
            rd,
            imm16,
            shift,
            is_64,
        } => {
            let val = if *is_64 {
                !((*imm16 as u64) << shift)
            } else {
                (!((*imm16 as u32) << shift)) as u64
            };
            write_gp(state, *rd, val);
            Ok(Some(ExecResult::Continue))
        }

        // Arithmetic (immediate)
        A64Inst::AddImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        } => {
            let imm = if *shift {
                (*imm12 as u64) << 12
            } else {
                *imm12 as u64
            };
            let lhs = if *is_64 {
                read_gp_or_sp(state, *rn)
            } else {
                read_gp_or_sp(state, *rn) as u32 as u64
            };
            let result = lhs.wrapping_add(imm);
            write_gp_or_sp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SubImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        } => {
            let imm = if *shift {
                (*imm12 as u64) << 12
            } else {
                *imm12 as u64
            };
            let lhs = if *is_64 {
                read_gp_or_sp(state, *rn)
            } else {
                read_gp_or_sp(state, *rn) as u32 as u64
            };
            let result = lhs.wrapping_sub(imm);
            write_gp_or_sp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::AddsImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        } => {
            let imm = if *shift {
                (*imm12 as u64) << 12
            } else {
                *imm12 as u64
            };
            let lhs = if *is_64 {
                read_gp_or_sp(state, *rn)
            } else {
                read_gp_or_sp(state, *rn) as u32 as u64
            };
            let result = lhs.wrapping_add(imm);
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            if *is_64 {
                state.add_flags_64(lhs, imm, result);
            } else {
                state.add_flags_32(lhs as u32, imm as u32, result as u32);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SubsImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        } => {
            let imm = if *shift {
                (*imm12 as u64) << 12
            } else {
                *imm12 as u64
            };
            let lhs = if *is_64 {
                read_gp_or_sp(state, *rn)
            } else {
                read_gp_or_sp(state, *rn) as u32 as u64
            };
            let result = lhs.wrapping_sub(imm);
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            if *is_64 {
                state.sub_flags_64(lhs, imm, result);
            } else {
                state.sub_flags_32(lhs as u32, imm as u32, result as u32);
            }
            Ok(Some(ExecResult::Continue))
        }

        // Add/Sub (register)
        A64Inst::AddReg {
            rd,
            rn,
            rm,
            shift,
            amount,
            is_64,
        } => {
            let lhs = read_gp(state, *rn);
            let result = if *is_64 {
                let rhs = apply_shift(read_gp(state, *rm), *shift, *amount);
                lhs.wrapping_add(rhs)
            } else {
                let rhs = apply_shift_32(read_gp(state, *rm) as u32, *shift, *amount);
                (lhs as u32).wrapping_add(rhs) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SubReg {
            rd,
            rn,
            rm,
            shift,
            amount,
            is_64,
        } => {
            let lhs = read_gp(state, *rn);
            let result = if *is_64 {
                let rhs = apply_shift(read_gp(state, *rm), *shift, *amount);
                lhs.wrapping_sub(rhs)
            } else {
                let rhs = apply_shift_32(read_gp(state, *rm) as u32, *shift, *amount);
                (lhs as u32).wrapping_sub(rhs) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::AddsReg {
            rd,
            rn,
            rm,
            shift,
            amount,
            is_64,
        } => {
            let lhs = read_gp(state, *rn);
            if *is_64 {
                let rhs = apply_shift(read_gp(state, *rm), *shift, *amount);
                let result = lhs.wrapping_add(rhs);
                write_gp(state, *rd, result);
                state.add_flags_64(lhs, rhs, result);
            } else {
                let lhs32 = lhs as u32;
                let rhs32 = apply_shift_32(read_gp(state, *rm) as u32, *shift, *amount);
                let result32 = lhs32.wrapping_add(rhs32);
                write_gp(state, *rd, result32 as u64);
                state.add_flags_32(lhs32, rhs32, result32);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::SubsReg {
            rd,
            rn,
            rm,
            shift,
            amount,
            is_64,
        } => {
            let lhs = read_gp(state, *rn);
            if *is_64 {
                let rhs = apply_shift(read_gp(state, *rm), *shift, *amount);
                let result = lhs.wrapping_sub(rhs);
                write_gp(state, *rd, result);
                state.sub_flags_64(lhs, rhs, result);
            } else {
                let lhs32 = lhs as u32;
                let rhs32 = apply_shift_32(read_gp(state, *rm) as u32, *shift, *amount);
                let result32 = lhs32.wrapping_sub(rhs32);
                write_gp(state, *rd, result32 as u64);
                state.sub_flags_32(lhs32, rhs32, result32);
            }
            Ok(Some(ExecResult::Continue))
        }

        // Add/Subtract with carry (ADC/ADCS/SBC/SBCS)
        A64Inst::Adc {
            rd,
            rn,
            rm,
            is_64,
            sub,
            set_flags,
        } => {
            let carry_in = state.c_flag() as u128;
            if *is_64 {
                let lhs = read_gp(state, *rn);
                let rhs = if *sub {
                    !read_gp(state, *rm)
                } else {
                    read_gp(state, *rm)
                };
                let unsigned_sum = (lhs as u128) + (rhs as u128) + carry_in;
                let result = unsigned_sum as u64;
                write_gp(state, *rd, result);
                if *set_flags {
                    let signed_sum =
                        (lhs as i64 as i128) + (rhs as i64 as i128) + (carry_in as i128);
                    let n = (result as i64) < 0;
                    let z = result == 0;
                    let c = (unsigned_sum >> 64) != 0;
                    let v = (result as i64 as i128) != signed_sum;
                    state.nzcv = ((n as u32) << 31)
                        | ((z as u32) << 30)
                        | ((c as u32) << 29)
                        | ((v as u32) << 28);
                }
            } else {
                let lhs = read_gp(state, *rn) as u32;
                let rhs = if *sub {
                    !(read_gp(state, *rm) as u32)
                } else {
                    read_gp(state, *rm) as u32
                };
                let unsigned_sum = (lhs as u64) + (rhs as u64) + (carry_in as u64);
                let result = unsigned_sum as u32;
                write_gp(state, *rd, result as u64);
                if *set_flags {
                    let signed_sum = (lhs as i32 as i64) + (rhs as i32 as i64) + (carry_in as i64);
                    let n = (result as i32) < 0;
                    let z = result == 0;
                    let c = (unsigned_sum >> 32) != 0;
                    let v = (result as i32 as i64) != signed_sum;
                    state.nzcv = ((n as u32) << 31)
                        | ((z as u32) << 30)
                        | ((c as u32) << 29)
                        | ((v as u32) << 28);
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // Add/Sub (extended register)
        A64Inst::AddExt {
            rd,
            rn,
            rm,
            extend,
            amount,
            is_64,
        }
        | A64Inst::SubExt {
            rd,
            rn,
            rm,
            extend,
            amount,
            is_64,
        }
        | A64Inst::AddsExt {
            rd,
            rn,
            rm,
            extend,
            amount,
            is_64,
        }
        | A64Inst::SubsExt {
            rd,
            rn,
            rm,
            extend,
            amount,
            is_64,
        } => {
            let lhs = if *is_64 {
                read_gp_or_sp(state, *rn)
            } else {
                read_gp_or_sp(state, *rn) as u32 as u64
            };
            let rhs = apply_extend(read_gp(state, *rm), *extend, *amount);
            let rhs = if *is_64 { rhs } else { rhs as u32 as u64 };
            let subtract = matches!(inst, A64Inst::SubExt { .. } | A64Inst::SubsExt { .. });
            let result = if subtract {
                lhs.wrapping_sub(rhs)
            } else {
                lhs.wrapping_add(rhs)
            };
            let set_flags = matches!(inst, A64Inst::AddsExt { .. } | A64Inst::SubsExt { .. });
            let result = if *is_64 { result } else { result as u32 as u64 };
            if set_flags {
                write_gp(state, *rd, result);
            } else {
                write_gp_or_sp(state, *rd, result);
            }
            if set_flags {
                if *is_64 {
                    if subtract {
                        state.sub_flags_64(lhs, rhs, result);
                    } else {
                        state.add_flags_64(lhs, rhs, result);
                    }
                } else {
                    let lhs32 = lhs as u32;
                    let rhs32 = rhs as u32;
                    let result32 = result as u32;
                    if subtract {
                        state.sub_flags_32(lhs32, rhs32, result32);
                    } else {
                        state.add_flags_32(lhs32, rhs32, result32);
                    }
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // AddImmSP
        A64Inst::AddImmSP {
            rd,
            rn,
            imm12,
            shift,
        } => {
            let imm = if *shift {
                (*imm12 as u64) << 12
            } else {
                *imm12 as u64
            };
            let base = read_gp_or_sp(state, *rn);
            let result = base.wrapping_add(imm);
            write_gp_or_sp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }

        // Logical (immediate)
        A64Inst::AndImm {
            rd,
            rn,
            immr,
            imms,
            n,
            is_64,
        } => {
            if let Some(imm) = CpuState::decode_bitmask(*is_64, *n, *immr, *imms) {
                let lhs = if *is_64 {
                    read_gp(state, *rn)
                } else {
                    read_gp(state, *rn) as u32 as u64
                };
                let result = lhs & imm;
                write_gp_or_sp(state, *rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::OrrImm {
            rd,
            rn,
            immr,
            imms,
            n,
            is_64,
        } => {
            if let Some(imm) = CpuState::decode_bitmask(*is_64, *n, *immr, *imms) {
                let lhs = if *is_64 {
                    read_gp(state, *rn)
                } else {
                    read_gp(state, *rn) as u32 as u64
                };
                let result = lhs | imm;
                write_gp_or_sp(state, *rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::EorImm {
            rd,
            rn,
            immr,
            imms,
            n,
            is_64,
        } => {
            if let Some(imm) = CpuState::decode_bitmask(*is_64, *n, *immr, *imms) {
                let lhs = if *is_64 {
                    read_gp(state, *rn)
                } else {
                    read_gp(state, *rn) as u32 as u64
                };
                let result = lhs ^ imm;
                write_gp_or_sp(state, *rd, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::AndsImm {
            rd,
            rn,
            immr,
            imms,
            n,
            is_64,
        } => {
            if let Some(imm) = CpuState::decode_bitmask(*is_64, *n, *immr, *imms) {
                let lhs = if *is_64 {
                    read_gp(state, *rn)
                } else {
                    read_gp(state, *rn) as u32 as u64
                };
                let result = lhs & imm;
                write_gp(state, *rd, result);
                if *is_64 {
                    state.logic_flags_64(result);
                } else {
                    state.logic_flags_32(result as u32);
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // Logical (register)
        A64Inst::LogicalReg {
            op,
            width,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => {
            let lhs = read_gp(state, *rn);
            let rhs = read_gp(state, *rm);
            let shifted = match width {
                Width::W32 => apply_shift_32(rhs as u32, *shift, *amount) as u64,
                Width::W64 => apply_shift(rhs, *shift, *amount),
            };
            let rhs = if op.inverts_rhs() { !shifted } else { shifted };
            let result = width.truncate(match op.kind() {
                LogicalKind::And => lhs & rhs,
                LogicalKind::Or => lhs | rhs,
                LogicalKind::Xor => lhs ^ rhs,
            });
            write_gp(state, *rd, result);
            if op.sets_flags() {
                match width {
                    Width::W32 => state.logic_flags_32(result as u32),
                    Width::W64 => state.logic_flags_64(result),
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // Shift (register)
        A64Inst::Lslv { rd, rn, rm, is_64 } => {
            let result = if *is_64 {
                let shift = (read_gp(state, *rm) & 63) as u32;
                read_gp(state, *rn).wrapping_shl(shift)
            } else {
                let shift = (read_gp(state, *rm) & 31) as u32;
                (read_gp(state, *rn) as u32).wrapping_shl(shift) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Lsrv { rd, rn, rm, is_64 } => {
            let result = if *is_64 {
                let shift = (read_gp(state, *rm) & 63) as u32;
                read_gp(state, *rn).wrapping_shr(shift)
            } else {
                let shift = (read_gp(state, *rm) & 31) as u32;
                (read_gp(state, *rn) as u32).wrapping_shr(shift) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Asrv { rd, rn, rm, is_64 } => {
            let result = if *is_64 {
                let shift = (read_gp(state, *rm) & 63) as u32;
                (read_gp(state, *rn) as i64).wrapping_shr(shift) as u64
            } else {
                let shift = (read_gp(state, *rm) & 31) as u32;
                ((read_gp(state, *rn) as i32).wrapping_shr(shift) as u32) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Rorv { rd, rn, rm, is_64 } => {
            let result = if *is_64 {
                let shift = (read_gp(state, *rm) & 63) as u32;
                read_gp(state, *rn).rotate_right(shift)
            } else {
                let shift = (read_gp(state, *rm) & 31) as u32;
                (read_gp(state, *rn) as u32).rotate_right(shift) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::Integer { op, rd, rn, rm } => {
            let (input, output) = op.widths();
            let read = |reg| {
                let value = read_gp(state, reg);
                match input {
                    Input::Word => value as u32 as u64,
                    Input::SignedWord => value as i32 as i64 as u64,
                    Input::Doubleword => value,
                }
            };
            let lhs = read(*rn);
            let rhs = read(*rm);
            let value = match *op {
                IntegerOp::MultiplyAccumulate {
                    accumulator,
                    subtract,
                    ..
                } => {
                    let product = lhs.wrapping_mul(rhs);
                    let acc = read_gp(state, accumulator);
                    if subtract {
                        acc.wrapping_sub(product)
                    } else {
                        acc.wrapping_add(product)
                    }
                }
                IntegerOp::Extract { lsb, .. } => {
                    let pair = ((lhs as u128) << output.bits()) | rhs as u128;
                    (pair >> lsb) as u64
                }
            };
            write_gp(state, *rd, output.truncate(value));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Smulh { rd, rn, rm } => {
            let n = read_gp(state, *rn) as i64 as i128;
            let m = read_gp(state, *rm) as i64 as i128;
            let result = ((n.wrapping_mul(m)) >> 64) as u64;
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Umulh { rd, rn, rm } => {
            let n = read_gp(state, *rn) as u128;
            let m = read_gp(state, *rm) as u128;
            let result = ((n.wrapping_mul(m)) >> 64) as u64;
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }

        // Divide
        A64Inst::Sdiv { rd, rn, rm, is_64 } => {
            let result = if *is_64 {
                let divisor = read_gp(state, *rm) as i64;
                let dividend = read_gp(state, *rn) as i64;
                if divisor == 0 {
                    0
                } else {
                    dividend.wrapping_div(divisor) as u64
                }
            } else {
                let divisor = read_gp(state, *rm) as i32;
                let dividend = read_gp(state, *rn) as i32;
                if divisor == 0 {
                    0
                } else {
                    (dividend.wrapping_div(divisor) as u32) as u64
                }
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Udiv { rd, rn, rm, is_64 } => {
            let result = if *is_64 {
                let divisor = read_gp(state, *rm);
                let dividend = read_gp(state, *rn);
                if divisor == 0 { 0 } else { dividend / divisor }
            } else {
                let divisor = read_gp(state, *rm) as u32;
                let dividend = read_gp(state, *rn) as u32;
                if divisor == 0 {
                    0
                } else {
                    (dividend / divisor) as u64
                }
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        // CRC32
        A64Inst::Crc32 { rd, rn, rm, sz, c } => {
            let data = read_gp(state, *rm);
            let crc = read_gp(state, *rn) as u32;
            let result = if *c {
                match sz {
                    0 => crc32c_byte(crc, data as u8),
                    1 => crc32c_half(crc, data as u16),
                    2 => crc32c_word(crc, data as u32),
                    3 => crc32c_double(crc, data),
                    _ => crc,
                }
            } else {
                match sz {
                    0 => crc32_byte(crc, data as u8),
                    1 => crc32_half(crc, data as u16),
                    2 => crc32_word(crc, data as u32),
                    3 => crc32_double(crc, data),
                    _ => crc,
                }
            };
            write_gp(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        // RBIT: reverse bits
        A64Inst::Rbit { rd, rn, sf } => {
            let val = read_gp(state, *rn);
            let result = if *sf {
                val.reverse_bits()
            } else {
                (val as u32).reverse_bits() as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        // REV16: reverse bytes within each halfword
        A64Inst::Rev16 { rd, rn, sf } => {
            let val = read_gp(state, *rn);
            let result = if *sf {
                ((val & 0x00FF_00FF_00FF_00FF) << 8) | ((val & 0xFF00_FF00_FF00_FF00) >> 8)
            } else {
                let val = val as u32;
                (((val & 0x00FF_00FF) << 8) | ((val & 0xFF00_FF00) >> 8)) as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        // REV32: reverse bytes within each word
        A64Inst::Rev32 { rd, rn, sf } => {
            let val = read_gp(state, *rn);
            let result = if *sf {
                let lo = (val as u32).swap_bytes() as u64;
                let hi = ((val >> 32) as u32).swap_bytes() as u64;
                (hi << 32) | lo
            } else {
                (val as u32).swap_bytes() as u64
            };
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        // REV64: reverse bytes in 64-bit register
        A64Inst::Rev64 { rd, rn } => {
            let val = read_gp(state, *rn);
            write_gp(state, *rd, val.swap_bytes());
            Ok(Some(ExecResult::Continue))
        }
        // CLZ: count leading zeros
        A64Inst::Clz { rd, rn, sf } => {
            let val = read_gp(state, *rn);
            let result = if *sf {
                val.leading_zeros()
            } else {
                (val as u32).leading_zeros()
            };
            write_gp(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }
        // CLS: count leading sign bits
        A64Inst::Cls { rd, rn, sf } => {
            let val = read_gp(state, *rn);
            let result = if *sf {
                let v = val as i64;
                if v >= 0 {
                    v.leading_zeros() - 1
                } else {
                    (!v).leading_zeros() - 1
                }
            } else {
                let v = val as i32;
                if v >= 0 {
                    v.leading_zeros() - 1
                } else {
                    (!v).leading_zeros() - 1
                }
            };
            write_gp(state, *rd, result as u64);
            Ok(Some(ExecResult::Continue))
        }

        // Conditional select
        A64Inst::Csel {
            rd,
            rn,
            rm,
            cond,
            is_64,
        } => {
            let cond = Condition::from_bits(*cond);
            let result = if state.eval_cond(cond) {
                read_gp(state, *rn)
            } else {
                read_gp(state, *rm)
            };
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Csinc {
            rd,
            rn,
            rm,
            cond,
            is_64,
        } => {
            let cond = Condition::from_bits(*cond);
            let result = if state.eval_cond(cond) {
                read_gp(state, *rn)
            } else {
                read_gp(state, *rm).wrapping_add(1)
            };
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Csinv {
            rd,
            rn,
            rm,
            cond,
            is_64,
        } => {
            let cond = Condition::from_bits(*cond);
            let result = if state.eval_cond(cond) {
                read_gp(state, *rn)
            } else {
                !read_gp(state, *rm)
            };
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Csneg {
            rd,
            rn,
            rm,
            cond,
            is_64,
        } => {
            let cond = Condition::from_bits(*cond);
            let result = if state.eval_cond(cond) {
                read_gp(state, *rn)
            } else {
                read_gp(state, *rm).wrapping_neg()
            };
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }

        // Bitfield
        A64Inst::Sbfm {
            rd,
            rn,
            immr,
            imms,
            is_64,
        } => {
            let bits = if *is_64 { 64 } else { 32 };
            let val = if *is_64 {
                read_gp(state, *rn)
            } else {
                read_gp(state, *rn) as u32 as u64
            };
            let r = *immr as u32;
            let s = *imms as u32;
            let width = if s >= r { s - r + 1 } else { s + 1 };
            let mask = if width == 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let extracted = if s >= r {
                (val >> r) & mask
            } else {
                (val & mask) << (bits - r)
            };
            let sign_bit = if s >= r { width - 1 } else { bits - r + s };
            let result = if sign_bit + 1 < bits && extracted & (1u64 << sign_bit) != 0 {
                extracted | !((1u64 << (sign_bit + 1)) - 1)
            } else {
                extracted
            };
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Bfm {
            rd,
            rn,
            immr,
            imms,
            is_64,
        } => {
            let bits = if *is_64 { 64 } else { 32 };
            let width_mask = if *is_64 { u64::MAX } else { u32::MAX as u64 };
            let val = read_gp(state, *rn) & width_mask;
            let dest = read_gp(state, *rd) & width_mask;
            let r = *immr as u32;
            let s = *imms as u32;
            let width = if s >= r { s - r + 1 } else { s + 1 };
            let mask = if width == 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let (inserted, dest_mask) = if s >= r {
                ((val >> r) & mask, mask)
            } else {
                let shift = bits - r;
                ((val & mask) << shift, mask << shift)
            };
            let result = (dest & !dest_mask) | (inserted & dest_mask);
            write_gp(state, *rd, result & width_mask);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Ubfm {
            rd,
            rn,
            immr,
            imms,
            is_64,
        } => {
            let bits = if *is_64 { 64 } else { 32 };
            let val = if *is_64 {
                read_gp(state, *rn)
            } else {
                read_gp(state, *rn) as u32 as u64
            };
            let r = *immr as u32;
            let s = *imms as u32;
            let width = if s >= r { s - r + 1 } else { s + 1 };
            let mask = if width == 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let result = if s >= r {
                (val >> r) & mask
            } else {
                (val & mask) << (bits - r)
            };
            write_gp(
                state,
                *rd,
                if *is_64 { result } else { result as u32 as u64 },
            );
            Ok(Some(ExecResult::Continue))
        }

        // Address generation
        A64Inst::Adr { rd, imm21 } => {
            let result = state.pc.wrapping_add(*imm21 as i64 as u64);
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Adrp { rd, imm21 } => {
            let base = state.pc & !0xFFF;
            let result = base.wrapping_add((*imm21 as i64 as u64) << 12);
            write_gp(state, *rd, result);
            Ok(Some(ExecResult::Continue))
        }

        // Nop
        A64Inst::Nop => Ok(Some(ExecResult::Continue)),

        // Conditional compare
        A64Inst::CcmnImm {
            rn,
            imm5,
            nzcv,
            cond,
            sf,
        } => {
            let cond = Condition::from_bits(*cond);
            if state.eval_cond(cond) {
                if *sf {
                    let lhs = read_gp(state, *rn);
                    let rhs = *imm5 as u64;
                    let result = lhs.wrapping_add(rhs);
                    state.add_flags_64(lhs, rhs, result);
                } else {
                    let lhs = read_gp(state, *rn) as u32;
                    let rhs = *imm5 as u32;
                    let result = lhs.wrapping_add(rhs);
                    state.add_flags_32(lhs, rhs, result);
                }
            } else {
                state.write_nzcv((*nzcv as u32) << 28);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::CcmpImm {
            rn,
            imm5,
            nzcv,
            cond,
            sf,
        } => {
            let cond = Condition::from_bits(*cond);
            if state.eval_cond(cond) {
                if *sf {
                    let lhs = read_gp(state, *rn);
                    let rhs = *imm5 as u64;
                    let result = lhs.wrapping_sub(rhs);
                    state.sub_flags_64(lhs, rhs, result);
                } else {
                    let lhs = read_gp(state, *rn) as u32;
                    let rhs = *imm5 as u32;
                    let result = lhs.wrapping_sub(rhs);
                    state.sub_flags_32(lhs, rhs, result);
                }
            } else {
                state.write_nzcv((*nzcv as u32) << 28);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::CcmnReg {
            rn,
            rm,
            nzcv,
            cond,
            sf,
        } => {
            let cond = Condition::from_bits(*cond);
            if state.eval_cond(cond) {
                if *sf {
                    let lhs = read_gp(state, *rn);
                    let rhs = read_gp(state, *rm);
                    let result = lhs.wrapping_add(rhs);
                    state.add_flags_64(lhs, rhs, result);
                } else {
                    let lhs = read_gp(state, *rn) as u32;
                    let rhs = read_gp(state, *rm) as u32;
                    let result = lhs.wrapping_add(rhs);
                    state.add_flags_32(lhs, rhs, result);
                }
            } else {
                state.write_nzcv((*nzcv as u32) << 28);
            }
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::CcmpReg {
            rn,
            rm,
            nzcv,
            cond,
            sf,
        } => {
            let cond = Condition::from_bits(*cond);
            if state.eval_cond(cond) {
                if *sf {
                    let lhs = read_gp(state, *rn);
                    let rhs = read_gp(state, *rm);
                    let result = lhs.wrapping_sub(rhs);
                    state.sub_flags_64(lhs, rhs, result);
                } else {
                    let lhs = read_gp(state, *rn) as u32;
                    let rhs = read_gp(state, *rm) as u32;
                    let result = lhs.wrapping_sub(rhs);
                    state.sub_flags_32(lhs, rhs, result);
                }
            } else {
                state.write_nzcv((*nzcv as u32) << 28);
            }
            Ok(Some(ExecResult::Continue))
        }

        _ => Ok(None),
    }
}

// CRC32 helper functions
fn crc32_step(crc: u32, data: u8, poly: u32) -> u32 {
    let mut crc = crc ^ (data as u32);
    for _ in 0..8 {
        if crc & 1 != 0 {
            crc = (crc >> 1) ^ poly;
        } else {
            crc >>= 1;
        }
    }
    crc
}

fn crc32_byte(crc: u32, data: u8) -> u32 {
    crc32_step(crc, data, 0xEDB88320)
}

fn crc32_half(crc: u32, data: u16) -> u32 {
    let mut c = crc32_byte(crc, data as u8);
    c = crc32_byte(c, (data >> 8) as u8);
    c
}

fn crc32_word(crc: u32, data: u32) -> u32 {
    let mut c = crc;
    for i in 0..4 {
        c = crc32_byte(c, (data >> (i * 8)) as u8);
    }
    c
}

fn crc32_double(crc: u32, data: u64) -> u32 {
    let mut c = crc;
    for i in 0..8 {
        c = crc32_byte(c, (data >> (i * 8)) as u8);
    }
    c
}

fn crc32c_byte(crc: u32, data: u8) -> u32 {
    crc32_step(crc, data, 0x82F63B78)
}

fn crc32c_half(crc: u32, data: u16) -> u32 {
    let mut c = crc32c_byte(crc, data as u8);
    c = crc32c_byte(c, (data >> 8) as u8);
    c
}

fn crc32c_word(crc: u32, data: u32) -> u32 {
    let mut c = crc;
    for i in 0..4 {
        c = crc32c_byte(c, (data >> (i * 8)) as u8);
    }
    c
}

fn crc32c_double(crc: u32, data: u64) -> u32 {
    let mut c = crc;
    for i in 0..8 {
        c = crc32c_byte(c, (data >> (i * 8)) as u8);
    }
    c
}
