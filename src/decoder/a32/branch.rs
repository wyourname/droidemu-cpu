use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode branch instructions.
pub fn decode_branch(inst: u32) -> Result<A32Inst> {
    let link = ((inst >> 24) & 1) != 0;
    let imm24 = (inst & 0xFFFFFF) as i32;
    let imm24 = if imm24 & (1 << 23) != 0 {
        imm24 | !0xFFFFFF
    } else {
        imm24
    };

    if link {
        Ok(A32Inst::Bl { imm24 })
    } else {
        Ok(A32Inst::B { imm24 })
    }
}
