use super::super::a64_inst::A64Inst;
use crate::error::Result;
use crate::ir::{IntegerOp, Width};

/// Decode data processing (immediate) instructions.
pub fn decode(inst: u32) -> Result<A64Inst> {
    let op0 = (inst >> 23) & 0x7; // bits [25:23]

    match op0 {
        // PC-rel addressing
        0b000 | 0b001 => decode_pc_rel(inst),
        // Add/sub (immediate)
        0b010 | 0b011 => decode_add_sub_imm(inst),
        // Logical (immediate) / Move wide (immediate)
        0b100 | 0b101 | 0b110 | 0b111 => decode_logic_move_imm(inst),
        _ => Ok(A64Inst::Unimplemented(inst)),
    }
}

/// Decode PC-relative addressing (ADR/ADRP).
fn decode_pc_rel(inst: u32) -> Result<A64Inst> {
    let op = (inst >> 31) & 1;
    let rd = (inst & 0x1F) as u8;
    let immlo = (inst >> 29) & 0x3;
    let immhi = (inst >> 5) & 0x7FFFF;
    let imm21 = ((immhi << 2) | immlo) as i32;
    // Sign extend 21-bit
    let imm21 = if imm21 & (1 << 20) != 0 {
        imm21 | !((1 << 21) - 1)
    } else {
        imm21
    };

    if op == 1 {
        Ok(A64Inst::Adrp { rd, imm21 })
    } else {
        Ok(A64Inst::Adr { rd, imm21 })
    }
}

/// Decode add/subtract (immediate).
fn decode_add_sub_imm(inst: u32) -> Result<A64Inst> {
    let sf = (inst >> 31) & 1;
    let op = (inst >> 30) & 1;
    let s = (inst >> 29) & 1;
    let sh = (inst >> 22) & 1;
    let imm12 = ((inst >> 10) & 0xFFF) as u16;
    let rn = ((inst >> 5) & 0x1F) as u8;
    let rd = (inst & 0x1F) as u8;

    let shift = sh == 1;

    // Special case: ADD Xd, SP, #imm or ADD SP, SP, #imm
    if sf == 1 && op == 0 && s == 0 {
        if rn == 31 || rd == 31 {
            return Ok(A64Inst::AddImmSP {
                rd,
                rn,
                imm12,
                shift,
            });
        }
    }

    let is_64 = sf != 0;
    match (op, s) {
        (0, 0) => Ok(A64Inst::AddImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        }),
        (1, 0) => Ok(A64Inst::SubImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        }),
        (0, 1) => Ok(A64Inst::AddsImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        }),
        (1, 1) => Ok(A64Inst::SubsImm {
            rd,
            rn,
            imm12,
            shift,
            is_64,
        }),
        _ => unreachable!(),
    }
}

/// Decode logical (immediate) and move wide (immediate).
fn decode_logic_move_imm(inst: u32) -> Result<A64Inst> {
    let sf = (inst >> 31) & 1;
    let opc = (inst >> 29) & 0x3;
    let n = (inst >> 22) & 1;
    let class = (inst >> 23) & 0x3f;
    let immr = ((inst >> 16) & 0x3f) as u8;
    let imms = ((inst >> 10) & 0x3f) as u8;
    let rn = ((inst >> 5) & 0x1f) as u8;
    let rd = (inst & 0x1f) as u8;

    if class == 0b100101 {
        let opc_mw = (inst >> 29) & 0x3;
        let hw = ((inst >> 21) & 0x3) as u8;
        let imm16 = ((inst >> 5) & 0xFFFF) as u16;
        let is_64 = sf != 0;
        if !is_64 && hw >= 2 {
            return Ok(A64Inst::Unimplemented(inst));
        }

        match opc_mw {
            0b00 => Ok(A64Inst::Movn {
                rd,
                imm16,
                shift: hw * 16,
                is_64,
            }),
            0b10 => Ok(A64Inst::Movz {
                rd,
                imm16,
                shift: hw * 16,
            }),
            0b11 => Ok(A64Inst::Movk {
                rd,
                imm16,
                shift: hw * 16,
                is_64,
            }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        }
    } else if class == 0b100110 {
        if n != sf {
            return Ok(A64Inst::Unimplemented(inst));
        }
        match opc {
            0b00 => Ok(A64Inst::Sbfm {
                rd,
                rn,
                immr,
                imms,
                is_64: sf != 0,
            }),
            0b01 => Ok(A64Inst::Bfm {
                rd,
                rn,
                immr,
                imms,
                is_64: sf != 0,
            }),
            0b10 => Ok(A64Inst::Ubfm {
                rd,
                rn,
                immr,
                imms,
                is_64: sf != 0,
            }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        }
    } else if class == 0b100111 {
        // Extract (EXTR): sf | op21(00) | 100111 | N | o0(0) | Rm | imms | Rn | Rd
        let o0 = (inst >> 21) & 1;
        if opc == 0b00 && n == sf && o0 == 0 && (sf == 1 || imms < 32) {
            let rm = ((inst >> 16) & 0x1F) as u8;
            let width = if sf == 1 { Width::W64 } else { Width::W32 };
            Ok(A64Inst::Integer {
                rd,
                rn,
                rm,
                op: IntegerOp::Extract { width, lsb: imms },
            })
        } else {
            Ok(A64Inst::Unimplemented(inst))
        }
    } else if class == 0b100100 {
        let opc_logic = opc;
        let n_flag = n == 1;

        // For 32-bit, N must be 0
        if sf == 0 && n_flag {
            return Ok(A64Inst::Unimplemented(inst));
        }

        match opc_logic {
            0b00 => Ok(A64Inst::AndImm {
                rd,
                rn,
                immr,
                imms,
                n: n_flag,
                is_64: sf != 0,
            }),
            0b01 => Ok(A64Inst::OrrImm {
                rd,
                rn,
                immr,
                imms,
                n: n_flag,
                is_64: sf != 0,
            }),
            0b10 => Ok(A64Inst::EorImm {
                rd,
                rn,
                immr,
                imms,
                n: n_flag,
                is_64: sf != 0,
            }),
            0b11 => Ok(A64Inst::AndsImm {
                rd,
                rn,
                immr,
                imms,
                n: n_flag,
                is_64: sf != 0,
            }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        }
    } else {
        Ok(A64Inst::Unimplemented(inst))
    }
}
