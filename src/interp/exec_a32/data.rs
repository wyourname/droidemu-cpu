//! Shared ARM/Thumb data processing, including shifter Carry and AddWithCarry.
use super::helpers::{
    REG_PC, add_with_carry, decode_arm_imm, read_a32_literal_base, read_a32_reg, set_nzc_flags,
    shift_imm_c, shift_reg_c, write_a32_reg,
};
use crate::decoder::a32_inst::{A32Inst, DataOperand, DataProcessingOp, ShiftAmount};
use crate::interp::ExecResult;
use crate::state::CpuState;

pub(super) fn execute(state: &mut CpuState, inst: &A32Inst, pc: u64) -> Option<ExecResult> {
    use A32Inst::*;
    use DataProcessingOp as Op;
    let op = match inst {
        DataProcessing { op, .. } => *op,
        AndReg { .. } | AndImm { .. } => Op::And,
        EorReg { .. } | EorImm { .. } => Op::Eor,
        SubReg { .. } | SubImm { .. } => Op::Sub,
        RsbReg { .. } | RsbImm { .. } => Op::Rsb,
        AddReg { .. } | AddImm { .. } => Op::Add,
        AdcReg { .. } | AdcImm { .. } => Op::Adc,
        SbcReg { .. } | SbcImm { .. } => Op::Sbc,
        RscReg { .. } | RscImm { .. } => Op::Rsc,
        TstReg { .. } | TstImm { .. } => Op::Tst,
        TeqReg { .. } | TeqImm { .. } => Op::Teq,
        CmpReg { .. } | CmpImm { .. } => Op::Cmp,
        CmnReg { .. } | CmnImm { .. } => Op::Cmn,
        OrrReg { .. } | OrrImm { .. } => Op::Orr,
        MovReg { .. } | MovImm { .. } => Op::Mov,
        BicReg { .. } | BicImm { .. } => Op::Bic,
        MvnReg { .. } | MvnImm { .. } => Op::Mvn,
        _ => return None,
    };
    let shifted = |rm, shift_type, shift_imm| DataOperand::ShiftedRegister {
        rm,
        shift_type,
        amount: ShiftAmount::Immediate(shift_imm),
    };
    let immediate = |imm, rotate| {
        let value = decode_arm_imm(imm, rotate);
        DataOperand::Immediate {
            value,
            carry: (rotate != 0).then_some(value >> 31 != 0),
        }
    };
    let (rd, rn, operand, sets_flags) = match *inst {
        DataProcessing {
            rd, rn, operand, s, ..
        } => (rd, rn, operand, s),
        AndReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | EorReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | SubReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | RsbReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | AddReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | AdcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | SbcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | RscReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | OrrReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | BicReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        } => (rd, rn, shifted(rm, shift_type, shift_imm), s),
        MovReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        }
        | MvnReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        } => (rd, 0, shifted(rm, shift_type, shift_imm), s),
        TstReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }
        | TeqReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }
        | CmpReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }
        | CmnReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        } => (0, rn, shifted(rm, shift_type, shift_imm), true),
        AndImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | EorImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | SubImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | RsbImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | AddImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | AdcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | SbcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | RscImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | OrrImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }
        | BicImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        } => (rd, rn, immediate(imm, rotate), s),
        MovImm { rd, imm, rotate, s } | MvnImm { rd, imm, rotate, s } => {
            (rd, 0, immediate(imm, rotate), s)
        }
        TstImm { rn, imm, rotate }
        | TeqImm { rn, imm, rotate }
        | CmpImm { rn, imm, rotate }
        | CmnImm { rn, imm, rotate } => (0, rn, immediate(imm, rotate), true),
        _ => unreachable!("data processing operation was selected above"),
    };
    // Capture old C before either the shifter or the arithmetic writes flags.
    let carry_in = state.c_flag();
    let lhs = if matches!(inst, AddImm { rn: REG_PC, .. } | SubImm { rn: REG_PC, .. }) {
        read_a32_literal_base(state, pc)
    } else {
        read_a32_reg(state, rn, pc)
    } as u32;
    let (rhs, shifter_carry) = match operand {
        DataOperand::Immediate { value, carry } => (value, carry.unwrap_or(carry_in)),
        DataOperand::ShiftedRegister {
            rm,
            shift_type,
            amount,
        } => {
            let value = read_a32_reg(state, rm, pc) as u32;
            match amount {
                ShiftAmount::Immediate(amount) => shift_imm_c(value, shift_type, amount, carry_in),
                ShiftAmount::Register(rs) => {
                    let amount = read_a32_reg(state, rs, pc) as u8;
                    shift_reg_c(value, shift_type, amount, carry_in)
                }
            }
        }
    };
    let (result, arithmetic_flags) = match op {
        Op::Add | Op::Cmn => {
            let (v, f) = add_with_carry(lhs, rhs, false);
            (v, Some(f))
        }
        Op::Adc => {
            let (v, f) = add_with_carry(lhs, rhs, carry_in);
            (v, Some(f))
        }
        Op::Sub | Op::Cmp => {
            let (v, f) = add_with_carry(lhs, !rhs, true);
            (v, Some(f))
        }
        Op::Rsb => {
            let (v, f) = add_with_carry(rhs, !lhs, true);
            (v, Some(f))
        }
        Op::Sbc => {
            let (v, f) = add_with_carry(lhs, !rhs, carry_in);
            (v, Some(f))
        }
        Op::Rsc => {
            let (v, f) = add_with_carry(rhs, !lhs, carry_in);
            (v, Some(f))
        }
        Op::And | Op::Tst => (lhs & rhs, None),
        Op::Eor | Op::Teq => (lhs ^ rhs, None),
        Op::Orr => (lhs | rhs, None),
        Op::Bic => (lhs & !rhs, None),
        Op::Orn => (lhs | !rhs, None),
        Op::Mov => (rhs, None),
        Op::Mvn => (!rhs, None),
    };
    if !matches!(op, Op::Tst | Op::Teq | Op::Cmp | Op::Cmn) {
        write_a32_reg(state, rd, u64::from(result));
    }
    if sets_flags {
        if let Some(flags) = arithmetic_flags {
            state.nzcv = flags;
        } else {
            set_nzc_flags(state, result, shifter_carry);
        }
    }
    Some(ExecResult::Continue)
}
