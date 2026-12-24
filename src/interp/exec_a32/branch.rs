use super::helpers::read_a32_reg;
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
        A32Inst::B { imm24 } => {
            let offset = (*imm24 as i32) << 2;
            let pc = state.pc;
            state.pc = (pc as i64 + 8 + offset as i64) as u64;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::BThumb { imm } => {
            state.pc = (state.pc as i64 + 4 + *imm as i64) as u64;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::Bl { imm24 } => {
            let offset = (*imm24 as i32) << 2;
            state.regs[14] = state.pc.wrapping_add(4);
            let pc = state.pc;
            state.pc = (pc as i64 + 8 + offset as i64) as u64;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::BlThumb { imm, exchange } => {
            let pc = state.pc;
            state.regs[14] = pc.wrapping_add(4) | 1;
            let base = if *exchange {
                pc.wrapping_add(4) & !3
            } else {
                pc.wrapping_add(4)
            };
            state.pc = (base as i64 + *imm as i64) as u64;
            state.thumb_mode = !*exchange;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::Bx { rm } => {
            let target = read_a32_reg(state, *rm, current_pc);
            state.thumb_mode = (target & 1) != 0;
            state.pc = target & !1;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::Blx { rm } => {
            let target = read_a32_reg(state, *rm, current_pc);
            let return_address = if state.thumb_mode {
                current_pc.wrapping_add(2) | 1
            } else {
                current_pc.wrapping_add(4)
            };
            state.regs[14] = return_address;
            state.thumb_mode = (target & 1) != 0;
            state.pc = target & !1;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::BlxImm { imm24, h } => {
            let offset = ((*imm24 as i32) << 2) | if *h { 2 } else { 0 };
            state.regs[14] = state.pc.wrapping_add(4);
            state.thumb_mode = true;
            let pc = state.pc;
            state.pc = (pc as i64 + 8 + offset as i64) as u64;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::Bxj { rm } => {
            let target = read_a32_reg(state, *rm, current_pc);
            state.pc = target & !1;
            Ok(Some(ExecResult::BranchTaken))
        }
        A32Inst::Bcond { cond, imm8 } => {
            let cond_val = crate::state::Condition::from_bits(*cond);
            if state.eval_cond(cond_val) {
                let offset = (*imm8 as i32) << 1;
                let pc = state.pc;
                state.pc = (pc as i64 + 4 + offset as i64) as u64;
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }
        A32Inst::Cbz { rn, imm } => {
            let val = read_a32_reg(state, *rn, current_pc) as u32;
            if val == 0 {
                let pc = state.pc;
                state.pc = (pc as i64 + 4 + *imm as i64) as u64;
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }
        A32Inst::Cbnz { rn, imm } => {
            let val = read_a32_reg(state, *rn, current_pc) as u32;
            if val != 0 {
                let pc = state.pc;
                state.pc = (pc as i64 + 4 + *imm as i64) as u64;
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }

        A32Inst::Bcond32 { cond, imm32 } => {
            let cond_val = crate::state::Condition::from_bits(*cond);
            if state.eval_cond(cond_val) {
                let pc = state.pc;
                // Thumb32 wide branch: PC + 4 + offset (offset already in bytes)
                state.pc = (pc as i64 + 4 + *imm32 as i64) as u64;
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }

        A32Inst::Tbb { rn, rm } => {
            let base = read_a32_reg(state, *rn, current_pc);
            let index = read_a32_reg(state, *rm, current_pc) as u32 as u64;
            let halfwords = mem.read_u8(base.wrapping_add(index))? as u64;
            state.pc = current_pc.wrapping_add(4).wrapping_add(halfwords << 1);
            Ok(Some(ExecResult::BranchTaken))
        }

        A32Inst::Tbh { rn, rm } => {
            let base = read_a32_reg(state, *rn, current_pc);
            let index = read_a32_reg(state, *rm, current_pc) as u32 as u64;
            let halfwords = mem.read_u16(base.wrapping_add(index << 1))? as u64;
            state.pc = current_pc.wrapping_add(4).wrapping_add(halfwords << 1);
            Ok(Some(ExecResult::BranchTaken))
        }

        _ => Ok(None),
    }
}
