use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode multiply instructions.
pub fn decode_multiply(inst: u32) -> Result<A32Inst> {
    let opcode = (inst >> 21) & 0xF;
    let s = ((inst >> 20) & 1) != 0;
    let rd = ((inst >> 16) & 0xF) as u8;
    let rn = ((inst >> 12) & 0xF) as u8;
    let rs = ((inst >> 8) & 0xF) as u8;
    let rm = (inst & 0xF) as u8;

    if [rd, rm, rs].contains(&15) {
        return Ok(A32Inst::Unimplemented(inst));
    }
    match opcode {
        0b0000 if rn == 0 => Ok(A32Inst::Mul { rd, rm, rs, s }),
        0b0001 if rn != 15 => Ok(A32Inst::Mla { rd, rm, rs, rn, s }),
        0b0011 if !s && rn != 15 => Ok(A32Inst::Mls {
            rd,
            rn: rm,
            rm: rs,
            ra: rn,
        }),
        0b0100 if rn != 15 && rn != rd => Ok(A32Inst::Umull {
            rd_lo: rn,
            rd_hi: rd,
            rm,
            rs,
            s,
        }),
        0b0101 if rn != 15 && rn != rd => Ok(A32Inst::Umlal {
            rd_lo: rn,
            rd_hi: rd,
            rm,
            rs,
            s,
        }),
        0b0110 if rn != 15 && rn != rd => Ok(A32Inst::Smull {
            rd_lo: rn,
            rd_hi: rd,
            rm,
            rs,
            s,
        }),
        0b0111 if rn != 15 && rn != rd => Ok(A32Inst::Smlal {
            rd_lo: rn,
            rd_hi: rd,
            rm,
            rs,
            s,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}
