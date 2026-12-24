//! Scalar ARM and Thumb operations common to both native lowering paths.
use crate::decoder::A32Inst;
use crate::interp::exec_a32::helpers::{REG_PC, decode_arm_imm};
use crate::ir::arithmetic::{Arithmetic, Binary, Instruction, Operand, Operation};
use crate::ir::{
    Width,
    transfer::{Addressing, BlockTransfer, RegisterAddressing, Size, Transfer, TransferOp},
};

pub(super) fn scalar(inst: &A32Inst) -> Option<Instruction> {
    use A32Inst::*;
    let block_transfer = match *inst {
        Ldm {
            rn,
            register_list,
            p,
            u,
            s: false,
            w,
        } => Some((TransferOp::Load, rn, register_list, p, u, w)),
        Stm {
            rn,
            register_list,
            p,
            u,
            s: false,
            w,
        } => Some((TransferOp::Store, rn, register_list, p, u, w)),
        _ => None,
    };
    if let Some((op, rn, register_list, p, u, writeback)) = block_transfer {
        if rn == REG_PC || register_list == 0 {
            return None;
        }
        return Some(Instruction::BlockTransfer(BlockTransfer {
            op,
            rn,
            register_list,
            p,
            u,
            writeback,
        }));
    }

    let transfer = match *inst {
        LdrImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => Some((rt, rn, imm12, p, u, w, TransferOp::Load, Size::Word)),
        StrImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => Some((rt, rn, imm12, p, u, w, TransferOp::Store, Size::Word)),
        LdrbImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => Some((rt, rn, imm12, p, u, w, TransferOp::Load, Size::Byte)),
        StrbImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        } => Some((rt, rn, imm12, p, u, w, TransferOp::Store, Size::Byte)),
        LdrhImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => Some((rt, rn, imm8, p, u, w, TransferOp::Load, Size::Half)),
        StrhImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => Some((rt, rn, imm8, p, u, w, TransferOp::Store, Size::Half)),
        LdrsbImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            imm8,
            p,
            u,
            w,
            TransferOp::LoadSigned(Width::W32),
            Size::Byte,
        )),
        LdrshImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            imm8,
            p,
            u,
            w,
            TransferOp::LoadSigned(Width::W32),
            Size::Half,
        )),
        _ => None,
    };
    if let Some((rt, rn, imm, p, u, w, access, size)) = transfer {
        if rn == REG_PC || rt == REG_PC {
            return None;
        }
        let offset = if u { imm.abs() } else { -imm.abs() };
        let addressing = if !p {
            Addressing::Post
        } else if w {
            Addressing::Pre
        } else {
            Addressing::Offset
        };
        return Some(Instruction::Transfer(Transfer {
            op: access,
            size,
            rt,
            rt2: None,
            rn,
            offset: i16::try_from(offset).expect("ARM32 immediate offset fits Transfer"),
            addressing,
        }));
    }

    let register_transfer = match *inst {
        LdrReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
            TransferOp::Load,
            Size::Word,
        )),
        StrReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
            TransferOp::Store,
            Size::Word,
        )),
        LdrbReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
            TransferOp::Load,
            Size::Byte,
        )),
        StrbReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
            TransferOp::Store,
            Size::Byte,
        )),
        LdrhReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => Some((rt, rn, rm, 0, 0, p, u, w, TransferOp::Load, Size::Half)),
        StrhReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => Some((rt, rn, rm, 0, 0, p, u, w, TransferOp::Store, Size::Half)),
        LdrsbReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            rm,
            0,
            0,
            p,
            u,
            w,
            TransferOp::LoadSigned(Width::W32),
            Size::Byte,
        )),
        LdrshReg {
            rt,
            rn,
            rm,
            p,
            u,
            w,
        } => Some((
            rt,
            rn,
            rm,
            0,
            0,
            p,
            u,
            w,
            TransferOp::LoadSigned(Width::W32),
            Size::Half,
        )),
        _ => None,
    };
    if let Some((rt, rn, rm, shift_type, shift_imm, p, u, w, op, size)) = register_transfer {
        if rn == REG_PC || rt == REG_PC || rm == REG_PC {
            return None;
        }
        if shift_type == 3 && shift_imm == 0 {
            return None;
        }
        let offset = if u {
            RegisterAddressing::Offset {
                rm,
                shift_type,
                shift_imm,
                add: true,
            }
        } else {
            RegisterAddressing::Offset {
                rm,
                shift_type,
                shift_imm,
                add: false,
            }
        };
        let addressing = match (p, w) {
            (false, _) => RegisterAddressing::Post {
                rm,
                shift_type,
                shift_imm,
                add: u,
            },
            (true, true) => RegisterAddressing::Pre {
                rm,
                shift_type,
                shift_imm,
                add: u,
            },
            (true, false) => offset,
        };
        return Some(Instruction::Transfer(Transfer {
            op,
            size,
            rt,
            rt2: None,
            rn,
            offset: 0,
            addressing: Addressing::Register(addressing),
        }));
    }

    let binary = match *inst {
        EorReg {
            rd,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: false,
        } => Some((Binary::Xor, rd, rn, rm)),
        Mul {
            rd,
            rm,
            rs,
            s: false,
        } => Some((Binary::MultiplyLow, rd, rm, rs)),
        _ => None,
    };
    if let Some((kind, dst, lhs, rhs)) = binary {
        if dst == REG_PC || lhs == REG_PC || rhs == REG_PC {
            return None;
        }
        return Some(Instruction::Binary {
            kind,
            width: Width::W32,
            dst,
            lhs,
            rhs,
        });
    }
    let (dst, lhs, rhs, sets_flags) = match *inst {
        AddReg {
            rd,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s,
        }
        | SubReg {
            rd,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s,
        } => (Some(rd), rn, Operand::Register(rm), s),
        AddImm {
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
        } => (
            Some(rd),
            rn,
            Operand::Immediate(decode_arm_imm(imm, rotate)),
            s,
        ),
        CmpReg {
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
        }
        | CmnReg {
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
        } => (None, rn, Operand::Register(rm), true),
        CmpImm { rn, imm, rotate } | CmnImm { rn, imm, rotate } => (
            None,
            rn,
            Operand::Immediate(decode_arm_imm(imm, rotate)),
            true,
        ),
        _ => return None,
    };
    if lhs == REG_PC
        || dst.is_some_and(|rd| rd == REG_PC)
        || matches!(rhs, Operand::Register(REG_PC))
    {
        return None;
    }
    let kind = match *inst {
        AddReg { .. } | AddImm { .. } | CmnReg { .. } | CmnImm { .. } => Arithmetic::Add,
        _ => Arithmetic::Sub,
    };
    Some(Instruction::Alu(Operation {
        kind,
        width: Width::W32,
        dst,
        lhs,
        rhs,
        sets_flags,
    }))
}
