use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode load/store (immediate offset).
pub fn decode_load_store_imm(inst: u32) -> Result<A32Inst> {
    let p = ((inst >> 24) & 1) != 0;
    let u = ((inst >> 23) & 1) != 0;
    let b = ((inst >> 22) & 1) != 0;
    let w = ((inst >> 21) & 1) != 0;
    let l = ((inst >> 20) & 1) != 0;
    let rn = ((inst >> 16) & 0xF) as u8;
    let rt = ((inst >> 12) & 0xF) as u8;
    let imm12 = (inst & 0xFFF) as i32;

    match (l, b) {
        (true, false) => Ok(A32Inst::LdrImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        }),
        (false, false) => Ok(A32Inst::StrImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        }),
        (true, true) => Ok(A32Inst::LdrbImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        }),
        (false, true) => Ok(A32Inst::StrbImm {
            rt,
            rn,
            imm12,
            p,
            u,
            w,
        }),
    }
}

/// Decode load/store (register offset).
pub fn decode_load_store_reg(inst: u32) -> Result<A32Inst> {
    let p = ((inst >> 24) & 1) != 0;
    let u = ((inst >> 23) & 1) != 0;
    let b = ((inst >> 22) & 1) != 0;
    let w = ((inst >> 21) & 1) != 0;
    let l = ((inst >> 20) & 1) != 0;
    let rn = ((inst >> 16) & 0xF) as u8;
    let rt = ((inst >> 12) & 0xF) as u8;
    let shift_type = ((inst >> 5) & 0x3) as u8;
    let shift_imm = ((inst >> 7) & 0x1F) as u8;
    let rm = (inst & 0xF) as u8;

    match (l, b) {
        (true, false) => Ok(A32Inst::LdrReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        }),
        (false, false) => Ok(A32Inst::StrReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        }),
        (true, true) => Ok(A32Inst::LdrbReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        }),
        (false, true) => Ok(A32Inst::StrbReg {
            rt,
            rn,
            rm,
            shift_type,
            shift_imm,
            p,
            u,
            w,
        }),
    }
}

/// Decode load/store multiple.
pub fn decode_load_store_multiple(inst: u32) -> Result<A32Inst> {
    let p = ((inst >> 24) & 1) != 0;
    let u = ((inst >> 23) & 1) != 0;
    let s = ((inst >> 22) & 1) != 0;
    let w = ((inst >> 21) & 1) != 0;
    let l = ((inst >> 20) & 1) != 0;
    let rn = ((inst >> 16) & 0xF) as u8;
    let register_list = (inst & 0xFFFF) as u16;

    if l {
        Ok(A32Inst::Ldm {
            rn,
            register_list,
            p,
            u,
            s,
            w,
        })
    } else {
        Ok(A32Inst::Stm {
            rn,
            register_list,
            p,
            u,
            s,
            w,
        })
    }
}

/// Decode extra load/store instructions.
///
/// Encoding: op0=000, bit[7]=1, bit[4]=1.
/// Opcode bits[6:5]: 00=SWP/LDRD/STRD, 01=H, 10=SB, 11=SH.
/// L=1: load, L=0: store. I=1: immediate offset, I=0: register offset.
pub fn decode_extra_load_store(inst: u32) -> Result<A32Inst> {
    let p = ((inst >> 24) & 1) != 0;
    let u = ((inst >> 23) & 1) != 0;
    let i = ((inst >> 22) & 1) != 0;
    let w = ((inst >> 21) & 1) != 0;
    let l = ((inst >> 20) & 1) != 0;
    let rn = ((inst >> 16) & 0xF) as u8;
    let rt = ((inst >> 12) & 0xF) as u8;
    let opcode = (inst >> 5) & 0x3;
    let rm = (inst & 0xF) as u8;
    let imm8h = ((inst >> 8) & 0xF) as u8;
    let imm8l = (inst & 0xF) as u8;
    let imm8 = ((imm8h << 4) | imm8l) as i32;

    if i {
        // Immediate offset
        match (l, opcode) {
            // LDRD/STRD (imm)
            (false, 0b10) => Ok(A32Inst::Ldrd {
                rt,
                rn,
                imm8,
                p,
                u,
                w,
            }),
            (false, 0b11) => Ok(A32Inst::Strd {
                rt,
                rn,
                imm8,
                p,
                u,
                w,
            }),
            // LDRH/STRH (imm)
            (true, 0b01) => Ok(A32Inst::LdrhImm {
                rt,
                rn,
                imm8,
                p,
                u,
                w,
            }),
            (false, 0b01) => Ok(A32Inst::StrhImm {
                rt,
                rn,
                imm8,
                p,
                u,
                w,
            }),
            // LDRSB (imm)
            (true, 0b10) => Ok(A32Inst::LdrsbImm {
                rt,
                rn,
                imm8,
                p,
                u,
                w,
            }),
            // LDRSH (imm)
            (true, 0b11) => Ok(A32Inst::LdrshImm {
                rt,
                rn,
                imm8,
                p,
                u,
                w,
            }),
            _ => Ok(A32Inst::Unimplemented(inst)),
        }
    } else {
        // Register offset
        match (l, opcode) {
            // LDRD/STRD (reg) - rare, treat as unimplemented
            (true, 0b00) | (false, 0b00) => Ok(A32Inst::Unimplemented(inst)),
            // LDRH/STRH (reg)
            (true, 0b01) => Ok(A32Inst::LdrhReg {
                rt,
                rn,
                rm,
                p,
                u,
                w,
            }),
            (false, 0b01) => Ok(A32Inst::StrhReg {
                rt,
                rn,
                rm,
                p,
                u,
                w,
            }),
            // LDRSB (reg)
            (true, 0b10) => Ok(A32Inst::LdrsbReg {
                rt,
                rn,
                rm,
                p,
                u,
                w,
            }),
            // LDRSH (reg)
            (true, 0b11) => Ok(A32Inst::LdrshReg {
                rt,
                rn,
                rm,
                p,
                u,
                w,
            }),
            _ => Ok(A32Inst::Unimplemented(inst)),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::decoder::{A32Inst, decode_a32};

    #[test]
    fn arm_dual_immediate_transfers_decode_real_opcodes() {
        for (opcode, expected) in [
            (
                0xe1c9_01dc,
                A32Inst::Ldrd {
                    rt: 0,
                    rn: 9,
                    imm8: 28,
                    p: true,
                    u: true,
                    w: false,
                },
            ),
            (
                0xe1c9_01fc,
                A32Inst::Strd {
                    rt: 0,
                    rn: 9,
                    imm8: 28,
                    p: true,
                    u: true,
                    w: false,
                },
            ),
        ] {
            assert_eq!(
                decode_a32(opcode).expect("valid A32 immediate dual transfer"),
                expected
            );
        }
    }
}
