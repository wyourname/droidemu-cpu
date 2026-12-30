use super::helpers::{
    REG_PC, calc_ldr_addr, calc_reg_addr, read_a32_literal_base, read_a32_reg, shift_imm_c,
    write_a32_reg,
};
use crate::callback::MemoryCallbacks;
use crate::decoder::A32Inst;
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::CpuState;

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<Option<ExecResult>> {
    match inst {
        // ===== Load/Store (Immediate) =====
        A32Inst::LdrImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => {
            let rn_val = if *rn == REG_PC {
                read_a32_literal_base(state, current_pc)
            } else {
                read_a32_reg(state, *rn, current_pc)
            };
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm12, *p, *u, *w);
            let val = mem.read_u32(addr)?;
            write_a32_reg(state, *rt, val as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            if *rt == REG_PC {
                return Ok(Some(ExecResult::BranchTaken));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::StrImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm12, *p, *u, *w);
            let val = read_a32_reg(state, *rt, current_pc) as u32;
            mem.write_u32(addr, val)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrbImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm12, *p, *u, *w);
            let val = mem.read_u8(addr)?;
            write_a32_reg(state, *rt, val as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::StrbImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm12, *p, *u, *w);
            let val = read_a32_reg(state, *rt, current_pc) as u8;
            mem.write_u8(addr, val)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Load/Store (Register) =====
        A32Inst::LdrReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = shift_imm_c(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
                state.c_flag(),
            )
            .0;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = mem.read_u32(addr)?;
            write_a32_reg(state, *rt, val as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            if *rt == REG_PC {
                return Ok(Some(ExecResult::BranchTaken));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::StrReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = shift_imm_c(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
                state.c_flag(),
            )
            .0;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = read_a32_reg(state, *rt, current_pc) as u32;
            mem.write_u32(addr, val)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrbReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = shift_imm_c(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
                state.c_flag(),
            )
            .0;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = mem.read_u8(addr)?;
            write_a32_reg(state, *rt, val as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::StrbReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = shift_imm_c(
                read_a32_reg(state, *rm, current_pc) as u32,
                *shift_type,
                *shift_imm,
                state.c_flag(),
            )
            .0;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = read_a32_reg(state, *rt, current_pc) as u8;
            mem.write_u8(addr, val)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Load/Store halfword and signed byte =====
        A32Inst::LdrhImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm8, *p, *u, *w);
            let val = mem.read_u16(addr)?;
            write_a32_reg(state, *rt, val as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::StrhImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm8, *p, *u, *w);
            let val = read_a32_reg(state, *rt, current_pc) as u16;
            mem.write_u16(addr, val)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrsbImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm8, *p, *u, *w);
            let val = mem.read_u8(addr)? as i8 as i32 as u32 as u64;
            write_a32_reg(state, *rt, val);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrshImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm8, *p, *u, *w);
            let val = mem.read_u16(addr)? as i16 as i32 as u32 as u64;
            write_a32_reg(state, *rt, val);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrhReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = read_a32_reg(state, *rm, current_pc) as u32;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = mem.read_u16(addr)?;
            write_a32_reg(state, *rt, val as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::StrhReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = read_a32_reg(state, *rm, current_pc) as u32;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = read_a32_reg(state, *rt, current_pc) as u16;
            mem.write_u16(addr, val)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrsbReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = read_a32_reg(state, *rm, current_pc) as u32;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = mem.read_u8(addr)? as i8 as i32 as u32 as u64;
            write_a32_reg(state, *rt, val);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::LdrshReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let rm_val = read_a32_reg(state, *rm, current_pc) as u32;
            let (addr, new_base) = calc_reg_addr(rn_val, rm_val, *p, *u, *w);
            let val = mem.read_u16(addr)? as i16 as i32 as u32 as u64;
            write_a32_reg(state, *rt, val);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Load/Store Multiple (LDM/STM core) =====
        A32Inst::Ldm {
            rn,
            register_list,
            p,
            u,
            s: _,
            w,
        } => {
            let base = read_a32_reg(state, *rn, current_pc) as u32;
            let count = register_list.count_ones();
            let mut addr = match (*p, *u) {
                (false, true) => base,
                (true, true) => base.wrapping_add(4),
                (false, false) => base.wrapping_sub(count.saturating_sub(1) * 4),
                (true, false) => base.wrapping_sub(count * 4),
            };
            for i in 0..16u8 {
                if (*register_list >> i) & 1 != 0 {
                    let val = mem.read_u32(addr as u64)?;
                    write_a32_reg(state, i, val as u64);
                    addr = addr.wrapping_add(4);
                }
            }
            if *w {
                let new_base = if *u {
                    base.wrapping_add(count * 4)
                } else {
                    base.wrapping_sub(count * 4)
                };
                write_a32_reg(state, *rn, new_base as u64);
            }
            if (*register_list >> REG_PC) & 1 != 0 {
                return Ok(Some(ExecResult::BranchTaken));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Stm {
            rn,
            register_list,
            p,
            u,
            s: _,
            w,
        } => {
            let base = read_a32_reg(state, *rn, current_pc) as u32;
            let count = register_list.count_ones();
            let mut addr = match (*p, *u) {
                (false, true) => base,
                (true, true) => base.wrapping_add(4),
                (false, false) => base.wrapping_sub(count.saturating_sub(1) * 4),
                (true, false) => base.wrapping_sub(count * 4),
            };
            for i in 0..16u8 {
                if (*register_list >> i) & 1 != 0 {
                    let val = read_a32_reg(state, i, current_pc) as u32;
                    mem.write_u32(addr as u64, val)?;
                    addr = addr.wrapping_add(4);
                }
            }
            if *w {
                let new_base = if *u {
                    base.wrapping_add(count * 4)
                } else {
                    base.wrapping_sub(count * 4)
                };
                write_a32_reg(state, *rn, new_base as u64);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Load/Store Dual =====
        A32Inst::Ldrd {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm8, *p, *u, *w);
            let lo = mem.read_u32(addr)?;
            let hi = mem.read_u32(addr.wrapping_add(4))?;
            write_a32_reg(state, *rt, lo as u64);
            write_a32_reg(state, *rt + 1, hi as u64);
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Strd {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => {
            let rn_val = read_a32_reg(state, *rn, current_pc);
            let (addr, new_base) = calc_ldr_addr(rn_val, *imm8, *p, *u, *w);
            let lo = read_a32_reg(state, *rt, current_pc) as u32;
            let hi = read_a32_reg(state, *rt + 1, current_pc) as u32;
            mem.write_u32(addr, lo)?;
            mem.write_u32(addr.wrapping_add(4), hi)?;
            if !*p || *w {
                write_a32_reg(state, *rn, new_base);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Exclusive =====
        A32Inst::Ldrex { rt, rn, imm } => {
            let addr = read_a32_reg(state, *rn, current_pc).wrapping_add(*imm as u64);
            let val = mem.read_u32(addr)?;
            state.exclusive.set(addr, val as u64);
            write_a32_reg(state, *rt, val as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Strex { rd, rt, rn, imm } => {
            let addr = read_a32_reg(state, *rn, current_pc).wrapping_add(*imm as u64);
            let val = read_a32_reg(state, *rt, current_pc) as u32;
            let success = match state.exclusive.matches_addr(addr) {
                Some(expected) => {
                    if mem.read_u32(addr)? as u64 != expected {
                        false
                    } else {
                        mem.write_u32(addr, val)?;
                        true
                    }
                }
                None => false,
            };
            state.exclusive.clear();
            write_a32_reg(state, *rd, if success { 0 } else { 1 });
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Ldrexh { rt, rn } => {
            let addr = read_a32_reg(state, *rn, current_pc);
            let val = mem.read_u16(addr)?;
            state.exclusive.set(addr, val as u64);
            write_a32_reg(state, *rt, val as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Strexh { rd, rt, rn } => {
            let addr = read_a32_reg(state, *rn, current_pc);
            let val = read_a32_reg(state, *rt, current_pc) as u16;
            let success = match state.exclusive.matches_addr(addr) {
                Some(expected) => {
                    if mem.read_u16(addr)? as u64 != expected {
                        false
                    } else {
                        mem.write_u16(addr, val)?;
                        true
                    }
                }
                None => false,
            };
            state.exclusive.clear();
            write_a32_reg(state, *rd, if success { 0 } else { 1 });
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Ldrexd { rt, rt2, rn } => {
            let addr = read_a32_reg(state, *rn, current_pc);
            let lo = mem.read_u32(addr)?;
            let hi = mem.read_u32(addr.wrapping_add(4))?;
            state.exclusive.set(addr, ((hi as u64) << 32) | lo as u64);
            write_a32_reg(state, *rt, lo as u64);
            write_a32_reg(state, *rt2, hi as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Strexd { rd, rt, rt2, rn } => {
            let addr = read_a32_reg(state, *rn, current_pc);
            let lo = read_a32_reg(state, *rt, current_pc) as u32;
            let hi = read_a32_reg(state, *rt2, current_pc) as u32;
            let success = match state.exclusive.matches_addr(addr) {
                Some(expected) => {
                    let current_lo = mem.read_u32(addr)?;
                    let current_hi = mem.read_u32(addr.wrapping_add(4))?;
                    let current = (u64::from(current_hi) << 32) | u64::from(current_lo);
                    if current != expected {
                        false
                    } else {
                        mem.write_u32(addr, lo)?;
                        mem.write_u32(addr.wrapping_add(4), hi)?;
                        true
                    }
                }
                None => false,
            };
            state.exclusive.clear();
            write_a32_reg(state, *rd, if success { 0 } else { 1 });
            Ok(Some(ExecResult::Continue))
        }

        _ => Ok(None),
    }
}
