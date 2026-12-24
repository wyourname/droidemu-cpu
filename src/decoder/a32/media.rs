use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode ARM32 media instructions (op0=0b011, bit[4]=1).
///
/// Classification by op1[7:5] (bits[22:20]):
/// - 0b000/0b001: Parallel add/sub, packing, reversal
/// - 0b010/0b011: Signed/unsigned multiply
/// - 0b100/0b101: Bitfield, byte/halfword extend
/// - 0b110/0b111: Reversal, select
pub fn decode_media(inst: u32) -> Result<A32Inst> {
    let op1 = (inst >> 20) & 0xFF;
    let rn = ((inst >> 16) & 0xF) as u8;
    let rd = ((inst >> 12) & 0xF) as u8;

    let group = (op1 >> 5) & 0x7;
    let sub_op = op1 & 0x1F;

    match group {
        0b000 => decode_parallel_addsub(inst, rn, rd, sub_op),
        0b001 => decode_pack_extract_reverse(inst, rn, rd, sub_op),
        0b010 | 0b011 => decode_signed_unsigned_mul(inst, rn, rd, sub_op, group),
        0b100 | 0b101 => decode_bitfield_extend(inst, rn, rd, sub_op, group),
        0b110 => decode_reverse(inst, rn, rd, sub_op),
        0b111 => decode_select(inst, rn, rd, sub_op),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_parallel_addsub(inst: u32, rn: u8, rd: u8, sub_op: u32) -> Result<A32Inst> {
    let rm = (inst & 0xF) as u8;
    match sub_op {
        0b00000 => Ok(A32Inst::AddReg {
            rd,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: false,
        }), // QADD
        0b00001 => Ok(A32Inst::Sadd8 { rd, rn, rm }),
        0b00010 => Ok(A32Inst::Qadd { rd, rn, rm }),
        0b00100 => Ok(A32Inst::SubReg {
            rd,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: false,
        }), // QSUB
        0b00101 => Ok(A32Inst::Ssub8 { rd, rn, rm }),
        0b00110 => Ok(A32Inst::Qsub { rd, rn, rm }),
        0b01000 => Ok(A32Inst::Shadd8 { rd, rn, rm }),
        0b01010 => Ok(A32Inst::Uadd8 { rd, rn, rm }),
        0b01100 => Ok(A32Inst::Shsub8 { rd, rn, rm }),
        0b01110 => Ok(A32Inst::Usub8 { rd, rn, rm }),
        0b10000 => Ok(A32Inst::Qdadd { rd, rn, rm }),
        0b10100 => Ok(A32Inst::Qdsub { rd, rn, rm }),
        0b11010 => Ok(A32Inst::Uhadd8 { rd, rn, rm }),
        0b11110 => Ok(A32Inst::Uhsub8 { rd, rn, rm }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_pack_extract_reverse(inst: u32, rn: u8, rd: u8, sub_op: u32) -> Result<A32Inst> {
    let rm = (inst & 0xF) as u8;
    let imm5 = ((inst >> 7) & 0x1F) as u8;
    match sub_op {
        0b00000..=0b00011 => Ok(A32Inst::Pkhbt { rd, rn, rm, imm5 }),
        0b00100..=0b00111 => Ok(A32Inst::Pkhtb { rd, rn, rm, imm5 }),
        0b01000..=0b01011 => Ok(A32Inst::Ssat { rd, rn, imm5, rm }),
        0b01100..=0b01111 => Ok(A32Inst::Ssat { rd, rn, imm5, rm }), // SSAT16 variant
        0b10000..=0b10011 => Ok(A32Inst::Rev { rd, rn }),
        0b10100..=0b10111 => Ok(A32Inst::Ssat16 {
            rd,
            rn,
            imm5: (imm5 & 0xF),
        }),
        0b11000..=0b11011 => Ok(A32Inst::Rev16 { rd, rn }),
        0b11100..=0b11111 => Ok(A32Inst::Rbit { rd, rn }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_signed_unsigned_mul(
    inst: u32,
    rn: u8,
    rd: u8,
    sub_op: u32,
    group: u32,
) -> Result<A32Inst> {
    let rm = (inst & 0xF) as u8;
    if group == 0b010 {
        match sub_op {
            0b00000..=0b00011 => Ok(A32Inst::Smmul { rd, rn, rm }),
            0b00100..=0b00111 => Ok(A32Inst::Smuad { rd, rn, rm }),
            0b01000..=0b01011 => Ok(A32Inst::Smusd { rd, rn, rm }),
            _ => Ok(A32Inst::Unimplemented(inst)),
        }
    } else {
        // group 0b011: USAD8, USADA8
        match sub_op {
            0b00000 => Ok(A32Inst::Usad8 { rd, rn, rm }),
            0b00001..=0b00111 => {
                let ra = ((inst >> 12) & 0xF) as u8;
                Ok(A32Inst::Usada8 { rd, rn, rm, ra })
            }
            _ => Ok(A32Inst::Unimplemented(inst)),
        }
    }
}

fn decode_bitfield_extend(inst: u32, rn: u8, rd: u8, sub_op: u32, group: u32) -> Result<A32Inst> {
    let rm = (inst & 0xF) as u8;
    let lsbit = ((inst >> 5) & 0x1F) as u8;
    let widthminus1 = ((inst >> 16) & 0x1F) as u8;

    if group == 0b100 {
        match sub_op {
            0b00000..=0b00111 => {
                if rn == 15 {
                    Ok(A32Inst::Bfc {
                        rd,
                        lsbit,
                        widthminus1,
                    })
                } else {
                    Ok(A32Inst::Bfi {
                        rd,
                        rn,
                        lsbit,
                        widthminus1,
                    })
                }
            }
            0b01000..=0b01111 => Ok(A32Inst::Ubfx {
                rd,
                rn,
                lsbit,
                widthminus1,
            }),
            0b10000..=0b10111 => Ok(A32Inst::Sbfx {
                rd,
                rn,
                lsbit,
                widthminus1,
            }),
            _ => Ok(A32Inst::Unimplemented(inst)),
        }
    } else {
        // group 0b101: Byte/halfword extend
        let rotate = ((inst >> 10) & 0x3) as u8;
        match sub_op {
            0b00000..=0b00011 => Ok(A32Inst::Sxth { rd, rm, rotate }),
            0b00100..=0b00111 => Ok(A32Inst::Uxth { rd, rm, rotate }),
            0b01000..=0b01011 => Ok(A32Inst::Sxtb16 { rd, rm, rotate }),
            0b01100..=0b01111 => Ok(A32Inst::Uxtb16 { rd, rm, rotate }),
            0b10000..=0b10011 => Ok(A32Inst::Sxtb { rd, rm, rotate }),
            0b10100..=0b10111 => Ok(A32Inst::Uxtb { rd, rm, rotate }),
            _ => Ok(A32Inst::Unimplemented(inst)),
        }
    }
}

fn decode_reverse(inst: u32, rn: u8, rd: u8, sub_op: u32) -> Result<A32Inst> {
    let rm = (inst & 0xF) as u8;
    match sub_op {
        0b00000..=0b00011 => Ok(A32Inst::Rev { rd, rn }),
        0b00100..=0b00111 => Ok(A32Inst::Rev16 { rd, rn }),
        0b01000..=0b01011 => Ok(A32Inst::Rbit { rd, rn }),
        0b01100..=0b01111 => Ok(A32Inst::Revsh { rd, rn }),
        0b10000..=0b10011 => Ok(A32Inst::Sel { rd, rn, rm }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_select(inst: u32, rn: u8, rd: u8, sub_op: u32) -> Result<A32Inst> {
    let rm = (inst & 0xF) as u8;
    match sub_op {
        0b00000..=0b00011 => Ok(A32Inst::Sel { rd, rn, rm }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}
