use super::super::a64_inst::A64Inst;
use crate::error::Result;

/// Decode branch, exception, and system instructions.
pub fn decode(inst: u32) -> Result<A64Inst> {
    // Exception generation
    if (inst >> 24) & 0xFF == 0b11010100 {
        let opc = (inst >> 21) & 0x7;
        let imm16 = ((inst >> 5) & 0xFFFF) as u16;

        return match opc {
            0b000 => Ok(A64Inst::Svc { imm16 }),
            0b001 => Ok(A64Inst::Brk { imm16 }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    // Unconditional branch (immediate)
    if (inst >> 26) & 0x1 == 1 && (inst >> 29) & 0x3 == 0b00 {
        let op = (inst >> 31) & 1;
        let imm26 = (inst & 0x3FFFFFF) as i32;
        let imm26 = if imm26 & (1 << 25) != 0 {
            imm26 | !((1 << 26) - 1)
        } else {
            imm26
        };

        return if op == 0 {
            Ok(A64Inst::B { imm26 })
        } else {
            Ok(A64Inst::Bl { imm26 })
        };
    }

    // Unconditional branch (register)
    if (inst >> 25) & 0x7F == 0b1101011 {
        let opc = (inst >> 21) & 0xF;
        let rn = ((inst >> 5) & 0x1F) as u8;

        return match opc {
            0b0000 => Ok(A64Inst::Br { rn }),
            0b0001 => Ok(A64Inst::Blr { rn }),
            0b0010 => Ok(A64Inst::Ret { rn }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    // Conditional branch (immediate)
    if (inst >> 25) & 0x7F == 0b0101010 {
        let imm19 = ((inst >> 5) & 0x7FFFF) as i32;
        let imm19 = if imm19 & (1 << 18) != 0 {
            imm19 | !((1 << 19) - 1)
        } else {
            imm19
        };
        let cond = (inst & 0xF) as u8;

        return Ok(A64Inst::Bcond { cond, imm19 });
    }

    // Compare and branch (CBZ/CBNZ) - mask sf bit
    if (inst >> 25) & 0x3F == 0b011010 {
        let sf = (inst >> 31) & 1;
        let op = (inst >> 24) & 1;
        let imm19 = ((inst >> 5) & 0x7FFFF) as i32;
        let imm19 = if imm19 & (1 << 18) != 0 {
            imm19 | !((1 << 19) - 1)
        } else {
            imm19
        };
        let rt = (inst & 0x1F) as u8;
        let is_64 = sf == 1;

        return if op == 0 {
            Ok(A64Inst::Cbz { rt, imm19, is_64 })
        } else {
            Ok(A64Inst::Cbnz { rt, imm19, is_64 })
        };
    }

    // Test and branch (TBZ/TBNZ) - mask sf bit (b5)
    if (inst >> 25) & 0x3F == 0b011011 {
        let op = (inst >> 24) & 1;
        let b5 = ((inst >> 31) & 1) as u8;
        let b40 = ((inst >> 19) & 0x1F) as u8;
        let imm14 = ((inst >> 5) & 0x3FFF) as i16;
        let imm14 = if imm14 & (1 << 13) != 0 {
            (imm14 | !((1 << 14) - 1)) as i16
        } else {
            imm14
        };
        let rt = (inst & 0x1F) as u8;
        let b40 = (b5 << 5) | b40;

        return if op == 0 {
            Ok(A64Inst::Tbz { rt, b40, imm14 })
        } else {
            Ok(A64Inst::Tbnz { rt, b40, imm14 })
        };
    }

    // System instructions (HINT, MRS, MSR, etc.)
    if (inst >> 22) & 0x3FF == 0b1101010100 {
        let l = (inst >> 21) & 1;
        let imm = ((inst >> 5) & 0x7) as u8;
        let crm = ((inst >> 8) & 0xF) as u8;
        let crn = (inst >> 12) & 0xF;

        // HINT instructions (CRn = 0010)
        if l == 0 && crn == 0b0010 {
            let hint_op = (crm << 3) | imm;
            return match hint_op {
                0b0000_000 => Ok(A64Inst::Nop),
                0b0000_001 => Ok(A64Inst::Yield),
                0b0000_010 => Ok(A64Inst::Wfe),
                0b0000_011 => Ok(A64Inst::Wfi),
                0b0000_100 => Ok(A64Inst::Sev),
                _ => Ok(A64Inst::Hint { imm: hint_op as u8 }),
            };
        }

        // CLREX (CRn = 0011, op2 = 010)
        if l == 0 && crn == 0b0011 && (inst >> 2) & 0x3 == 0b10 {
            return Ok(A64Inst::Clrex { crm });
        }

        // DMB/DSB/ISB (CRn = 0011)
        if l == 0 && crn == 0b0011 {
            let opc = (inst >> 8) & 0x3;
            let option = (inst & 0xF) as u8;
            return match opc {
                0b10 => Ok(A64Inst::Dsb { option }),
                0b11 => Ok(A64Inst::Dmb { option }),
                0b01 => Ok(A64Inst::Isb),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        // MRS (all system registers) / MSR (system register, CRn >= 4)
        if l == 1 || crn >= 4 {
            let o0 = ((inst >> 19) & 0x3) as u8;
            let op1 = ((inst >> 16) & 0x7) as u8;
            let crn = ((inst >> 12) & 0xF) as u8;
            let crm = ((inst >> 8) & 0xF) as u8;
            let op2 = ((inst >> 5) & 0x7) as u8;
            let rt = (inst & 0x1F) as u8;

            return if l == 1 {
                Ok(A64Inst::Mrs {
                    rt,
                    o0,
                    op1,
                    crn,
                    crm,
                    op2,
                })
            } else {
                Ok(A64Inst::Msr {
                    rt,
                    o0,
                    op1,
                    crn,
                    crm,
                    op2,
                })
            };
        }
    }

    Ok(A64Inst::Unimplemented(inst))
}
