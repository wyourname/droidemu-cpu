use super::ExecResult;
use super::helpers::{read_gp, write_gp};
use crate::decoder::A64Inst;
use crate::error::Result;
use crate::state::CpuState;

pub fn execute(state: &mut CpuState, inst: &A64Inst) -> Result<Option<ExecResult>> {
    match inst {
        A64Inst::Svc { imm16 } => Ok(Some(ExecResult::Svc(*imm16 as u32))),
        A64Inst::Brk { imm16 } => Ok(Some(ExecResult::Brk(*imm16))),
        A64Inst::Mrs {
            rt,
            o0,
            op1,
            crn,
            crm,
            op2,
        } => {
            let val = state.read_sysreg(*o0, *op1, *crn, *crm, *op2);
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Msr {
            rt,
            o0,
            op1,
            crn,
            crm,
            op2,
        } => {
            let val = read_gp(state, *rt);
            state.write_sysreg(*o0, *op1, *crn, *crm, *op2, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Dmb { .. } | A64Inst::Dsb { .. } | A64Inst::Isb => {
            // Memory barriers are no-ops in single-threaded emulation
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Hint { .. } | A64Inst::Yield | A64Inst::Wfe | A64Inst::Wfi | A64Inst::Sev => {
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Clrex { .. } => {
            state.exclusive.clear();
            Ok(Some(ExecResult::Continue))
        }

        // Unimplemented
        A64Inst::Unimplemented(inst) => Err(crate::error::CpuError::Unimplemented(format!(
            "0x{:08X}",
            inst
        ))),

        _ => Ok(None),
    }
}
