use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode system instructions (SWI, coprocessor, etc.)
pub fn decode_system(inst: u32) -> Result<A32Inst> {
    let op1 = (inst >> 24) & 0xF;

    match op1 {
        0b1111 => {
            let imm24 = inst & 0xFFFFFF;
            Ok(A32Inst::Swi { imm24 })
        }
        0b1110 => {
            let cp = ((inst >> 8) & 0xF) as u8;
            let opc1 = ((inst >> 21) & 0x7) as u8;
            let rt = ((inst >> 12) & 0xF) as u8;
            let crn = ((inst >> 16) & 0xF) as u8;
            let crm = (inst & 0xF) as u8;
            let opc2 = ((inst >> 5) & 0x7) as u8;
            let l = ((inst >> 20) & 1) != 0;

            if cp == 15 {
                if l {
                    Ok(A32Inst::Mrc {
                        cp,
                        opc1,
                        rt,
                        crn,
                        crm,
                        opc2,
                    })
                } else {
                    Ok(A32Inst::Mcr {
                        cp,
                        opc1,
                        rt,
                        crn,
                        crm,
                        opc2,
                    })
                }
            } else if cp == 0b1010 || cp == 0b1011 {
                // VFP data processing or register transfer
                super::vfp::decode_vfp(inst)
            } else {
                Ok(A32Inst::Unimplemented(inst))
            }
        }
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

/// Decode miscellaneous instructions (BX, BLX, MRS, MSR, BKPT, etc.)
pub fn decode_misc(inst: u32) -> Result<A32Inst> {
    let bits_27_20 = (inst >> 20) & 0xFF;
    let bits_7_4 = (inst >> 4) & 0xF;

    // BX: bits[27:20]=00010010, bits[7:4]=0001
    if bits_27_20 == 0b0001_0010 && bits_7_4 == 0b0001 {
        let rm = (inst & 0xF) as u8;
        return Ok(A32Inst::Bx { rm });
    }

    // BLX (register): bits[27:20]=00010010, bits[7:4]=0011
    if bits_27_20 == 0b0001_0010 && bits_7_4 == 0b0011 {
        let rm = (inst & 0xF) as u8;
        return Ok(A32Inst::Blx { rm });
    }

    // BXJ: bits[27:20]=00010010, bits[7:4]=0010
    if bits_27_20 == 0b0001_0010 && bits_7_4 == 0b0010 {
        let rm = (inst & 0xF) as u8;
        return Ok(A32Inst::Bxj { rm });
    }

    // MRS: bits[27:20]=00010000, bits[7:4]=0000
    if bits_27_20 == 0b0001_0000 && bits_7_4 == 0b0000 {
        let rd = ((inst >> 12) & 0xF) as u8;
        let r = ((inst >> 22) & 1) != 0;
        return Ok(A32Inst::Mrs { rd, r });
    }

    // MSR (register): bits[27:20]=00010010, bits[7:4]=0000
    if bits_27_20 == 0b0001_0010 && bits_7_4 == 0b0000 {
        let rm = (inst & 0xF) as u8;
        let mask = ((inst >> 16) & 0xF) as u8;
        return Ok(A32Inst::MsrReg { rm, mask });
    }

    // BKPT: bits[27:20]=00010010, bits[7:4]=0111
    if bits_27_20 == 0b0001_0010 && bits_7_4 == 0b0111 {
        let imm12 = ((inst >> 8) & 0xFFF) as u16;
        let imm4 = (inst & 0xF) as u16;
        let imm = (imm12 << 4) | imm4;
        return Ok(A32Inst::Bkpt { imm });
    }

    Ok(A32Inst::Unimplemented(inst))
}
