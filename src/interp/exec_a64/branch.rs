use super::ExecResult;
use super::helpers::{read_gp, write_gp};
use crate::decoder::A64Inst;
use crate::error::Result;
use crate::state::{Condition, CpuState};

pub fn execute(state: &mut CpuState, inst: &A64Inst) -> Result<Option<ExecResult>> {
    match inst {
        A64Inst::B { imm26 } => {
            let offset = (*imm26 as i64) << 2;
            state.pc = state.pc.wrapping_add(offset as u64);
            Ok(Some(ExecResult::BranchTaken))
        }
        A64Inst::Bl { imm26 } => {
            let return_addr = state.pc.wrapping_add(4);
            write_gp(state, 30, return_addr);
            let offset = (*imm26 as i64) << 2;
            state.pc = state.pc.wrapping_add(offset as u64);
            Ok(Some(ExecResult::BranchTaken))
        }
        A64Inst::Br { rn } => {
            state.pc = read_gp(state, *rn);
            Ok(Some(ExecResult::BranchTaken))
        }
        A64Inst::Blr { rn } => {
            let target = read_gp(state, *rn);
            let return_addr = state.pc.wrapping_add(4);
            write_gp(state, 30, return_addr);
            state.pc = target;
            Ok(Some(ExecResult::BranchTaken))
        }
        A64Inst::Ret { rn } => {
            state.pc = read_gp(state, *rn);
            Ok(Some(ExecResult::BranchTaken))
        }
        A64Inst::Bcond { cond, imm19 } => {
            let cond = Condition::from_bits(*cond);
            if state.eval_cond(cond) {
                let offset = (*imm19 as i64) << 2;
                state.pc = state.pc.wrapping_add(offset as u64);
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }
        A64Inst::Cbz { rt, imm19, is_64 } => {
            let val = if *is_64 {
                read_gp(state, *rt)
            } else {
                read_gp(state, *rt) as u32 as u64
            };
            if val == 0 {
                let offset = (*imm19 as i64) << 2;
                state.pc = state.pc.wrapping_add(offset as u64);
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }
        A64Inst::Cbnz { rt, imm19, is_64 } => {
            let val = if *is_64 {
                read_gp(state, *rt)
            } else {
                read_gp(state, *rt) as u32 as u64
            };
            if val != 0 {
                let offset = (*imm19 as i64) << 2;
                state.pc = state.pc.wrapping_add(offset as u64);
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }
        A64Inst::Tbz { rt, b40, imm14 } => {
            let bit = (*b40 & 0x3F) as u32;
            let val = read_gp(state, *rt);
            if (val >> bit) & 1 == 0 {
                let offset = (*imm14 as i64) << 2;
                state.pc = state.pc.wrapping_add(offset as u64);
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }
        A64Inst::Tbnz { rt, b40, imm14 } => {
            let bit = (*b40 & 0x3F) as u32;
            let val = read_gp(state, *rt);
            if (val >> bit) & 1 != 0 {
                let offset = (*imm14 as i64) << 2;
                state.pc = state.pc.wrapping_add(offset as u64);
                Ok(Some(ExecResult::BranchTaken))
            } else {
                Ok(Some(ExecResult::Continue))
            }
        }

        _ => Ok(None),
    }
}
