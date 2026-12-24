use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode data processing (register) instructions.
pub fn decode_dp_reg(inst: u32) -> Result<A32Inst> {
    let s = ((inst >> 20) & 1) != 0;
    let opcode = (inst >> 21) & 0xF;
    let rn = ((inst >> 16) & 0xF) as u8;
    let rd = ((inst >> 12) & 0xF) as u8;
    let rm = (inst & 0xF) as u8;
    let shift_type = ((inst >> 5) & 0x3) as u8;
    let shift_imm = ((inst >> 7) & 0x1F) as u8;

    match opcode {
        0b0000 => Ok(A32Inst::AndReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0001 => Ok(A32Inst::EorReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0010 => Ok(A32Inst::SubReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0011 => Ok(A32Inst::RsbReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0100 => Ok(A32Inst::AddReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0101 => Ok(A32Inst::AdcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0110 => Ok(A32Inst::SbcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b0111 => Ok(A32Inst::RscReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b1100 => Ok(A32Inst::OrrReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b1101 => Ok(A32Inst::MovReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b1110 => Ok(A32Inst::BicReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        0b1111 => Ok(A32Inst::MvnReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        // TST, TEQ, CMP, CMN (register) - set flags, no Rd write
        0b1000 => Ok(A32Inst::TstReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        0b1001 => Ok(A32Inst::TeqReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        0b1010 => Ok(A32Inst::CmpReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        0b1011 => Ok(A32Inst::CmnReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

/// Decode data processing (immediate) instructions.
pub fn decode_dp_imm(inst: u32) -> Result<A32Inst> {
    let s = ((inst >> 20) & 1) != 0;
    let opcode = (inst >> 21) & 0xF;
    let rn = ((inst >> 16) & 0xF) as u8;
    let rd = ((inst >> 12) & 0xF) as u8;
    // Keep the architectural rotate_imm field. Execution expands it as
    // ROR(imm8, 2 * rotate_imm); storing the bit count here would rotate twice.
    let rotate = ((inst >> 8) & 0xF) as u8;
    let imm = (inst & 0xFF) as u32;

    match opcode {
        0b0000 => Ok(A32Inst::AndImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0001 => Ok(A32Inst::EorImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0010 => Ok(A32Inst::SubImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0011 => Ok(A32Inst::RsbImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0100 => Ok(A32Inst::AddImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0101 => Ok(A32Inst::AdcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0110 => Ok(A32Inst::SbcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0111 => Ok(A32Inst::RscImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b1000 => Ok(A32Inst::TstImm { rn, imm, rotate }),
        0b1001 => Ok(A32Inst::TeqImm { rn, imm, rotate }),
        0b1010 => Ok(A32Inst::CmpImm { rn, imm, rotate }),
        0b1011 => Ok(A32Inst::CmnImm { rn, imm, rotate }),
        0b1100 => Ok(A32Inst::OrrImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b1101 => Ok(A32Inst::MovImm { rd, imm, rotate, s }),
        0b1110 => Ok(A32Inst::BicImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b1111 => Ok(A32Inst::MvnImm { rd, imm, rotate, s }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}
