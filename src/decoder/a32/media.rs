use super::super::a32_inst::{A32Inst, ParallelMode, ParallelOp};

/// A32 and Thumb use different opcode fields for the same packed operations.
fn parallel(rd: u8, rn: u8, rm: u8, op: ParallelOp, mode: ParallelMode, unsigned: bool) -> A32Inst {
    use ParallelMode::{Halving, SetGe};
    use ParallelOp::{Add8, Sub8};

    // Keep the existing public byte instruction variants for decoded callers.
    match (op, mode, unsigned) {
        (Add8, SetGe, false) => A32Inst::Sadd8 { rd, rn, rm },
        (Sub8, SetGe, false) => A32Inst::Ssub8 { rd, rn, rm },
        (Add8, SetGe, true) => A32Inst::Uadd8 { rd, rn, rm },
        (Sub8, SetGe, true) => A32Inst::Usub8 { rd, rn, rm },
        (Add8, Halving, false) => A32Inst::Shadd8 { rd, rn, rm },
        (Sub8, Halving, false) => A32Inst::Shsub8 { rd, rn, rm },
        (Add8, Halving, true) => A32Inst::Uhadd8 { rd, rn, rm },
        (Sub8, Halving, true) => A32Inst::Uhsub8 { rd, rn, rm },
        _ => A32Inst::Parallel {
            rd,
            rn,
            rm,
            op,
            mode,
            unsigned,
        },
    }
}

/// BFI/BFC encode the most significant bit, while SBFX/UBFX encode width-1.
fn insert(inst: u32, rd: u8, rn: u8, lsbit: u8, msbit: u8) -> A32Inst {
    let Some(widthminus1) = msbit.checked_sub(lsbit) else {
        return A32Inst::Unimplemented(inst);
    };
    if rn == 15 {
        A32Inst::Bfc {
            rd,
            lsbit,
            widthminus1,
        }
    } else {
        A32Inst::Bfi {
            rd,
            rn,
            lsbit,
            widthminus1,
        }
    }
}

fn extract(inst: u32, rd: u8, rn: u8, lsbit: u8, widthminus1: u8, unsigned: bool) -> A32Inst {
    if rn == 15 || lsbit + widthminus1 >= 32 {
        return A32Inst::Unimplemented(inst);
    }
    if unsigned {
        A32Inst::Ubfx {
            rd,
            rn,
            lsbit,
            widthminus1,
        }
    } else {
        A32Inst::Sbfx {
            rd,
            rn,
            lsbit,
            widthminus1,
        }
    }
}

fn saturate(rd: u8, rn: u8, imm5: u8, unsigned: bool, asr: bool, shift: u8) -> A32Inst {
    if asr || shift != 0 {
        A32Inst::SaturateShifted {
            rd,
            rn,
            imm5,
            unsigned,
            asr,
            shift,
        }
    } else if unsigned {
        A32Inst::Usat { rd, rn, imm5 }
    } else {
        A32Inst::Ssat {
            rd,
            rn,
            imm5,
            rm: rn,
        }
    }
}

/// The caller has selected bits[27:25] = 011 and bit[4] = 1. The operation
/// is in bits[24:20] and [7:5], not the common major opcode.
pub(super) fn decode_media(inst: u32) -> A32Inst {
    use A32Inst::*;
    let op1 = (inst >> 20) & 31;
    let op2 = (inst >> 5) & 7;
    let rn = ((inst >> 16) & 15) as u8;
    let rd = ((inst >> 12) & 15) as u8;
    let mid = ((inst >> 8) & 15) as u8;
    let rm = (inst & 15) as u8;

    if op1 < 8 {
        if mid != 15 || [rd, rn, rm].contains(&15) {
            return Unimplemented(inst);
        }
        let mode = match op1 & 3 {
            1 => ParallelMode::SetGe,
            2 => ParallelMode::Saturating,
            3 => ParallelMode::Halving,
            _ => return Unimplemented(inst),
        };
        let op = match op2 {
            0 => ParallelOp::Add16,
            1 => ParallelOp::Asx,
            2 => ParallelOp::Sax,
            3 => ParallelOp::Sub16,
            4 => ParallelOp::Add8,
            7 => ParallelOp::Sub8,
            _ => return Unimplemented(inst),
        };
        return parallel(rd, rn, rm, op, mode, op1 & 4 != 0);
    }

    if (0x10..=0x18).contains(&op1) {
        // Multiply/divide and sum of absolute differences use Rd:Ra:Rm:...:Rn.
        let (rd, ra, rm, rn) = (rn, rd, mid, rm);
        if [rd, rn, rm].contains(&15) {
            return Unimplemented(inst);
        }
        return match (op1, op2, ra) {
            (0x10, 0, 15) => Smuad { rd, rn, rm },
            (0x10, 1, 15) => Smuadx { rd, rn, rm },
            (0x10, 2, 15) => Smusd { rd, rn, rm },
            (0x10, 3, 15) => Smusdx { rd, rn, rm },
            (0x10, 0 | 1, _) => Smlad {
                rd,
                rn,
                rm,
                ra,
                exchange: op2 & 1 != 0,
            },
            (0x10, 2 | 3, _) => Smlsd {
                rd,
                rn,
                rm,
                ra,
                exchange: op2 & 1 != 0,
            },
            (0x11, 0, 15) => Sdiv { rd, rn, rm },
            (0x13, 0, 15) => Udiv { rd, rn, rm },
            (0x14, 0 | 1, 0..=14) if ra != rd => Smlald {
                rd_lo: ra,
                rd_hi: rd,
                rn,
                rm,
                exchange: op2 & 1 != 0,
            },
            (0x14, 2 | 3, 0..=14) if ra != rd => Smlsld {
                rd_lo: ra,
                rd_hi: rd,
                rn,
                rm,
                exchange: op2 & 1 != 0,
            },
            (0x15, 0, 15) => Smmul { rd, rn, rm },
            (0x15, 1, 15) => Smmulr { rd, rn, rm },
            (0x15, 0 | 1, _) => Smmla {
                rd,
                rn,
                rm,
                ra,
                round: op2 & 1 != 0,
            },
            (0x15, 6 | 7, 0..=14) => Smmls {
                rd,
                rn,
                rm,
                ra,
                round: op2 & 1 != 0,
            },
            (0x18, 0, 15) => Usad8 { rd, rn, rm },
            (0x18, 0, _) => Usada8 { rd, rn, rm, ra },
            _ => Unimplemented(inst),
        };
    }

    if rd == 15 {
        return Unimplemented(inst);
    }
    let imm5 = ((inst >> 7) & 31) as u8;
    let field = ((inst >> 16) & 31) as u8;
    if op1 & 0x1e == 0x1c && op2 & 3 == 0 {
        return insert(inst, rd, rm, imm5, field);
    }
    if matches!(op1 & 0x1e, 0x1a | 0x1e) && op2 & 3 == 2 {
        return extract(inst, rd, rm, imm5, field, op1 & 4 != 0);
    }
    if rm == 15 {
        return Unimplemented(inst);
    }
    if op1 == 8 && op2 & 1 == 0 && rn != 15 {
        return if op2 & 2 == 0 {
            Pkhbt { rd, rn, rm, imm5 }
        } else {
            Pkhtb { rd, rn, rm, imm5 }
        };
    }
    if matches!(op1 & 0x1e, 10 | 14) && op2 & 1 == 0 {
        return saturate(rd, rm, field, op1 & 4 != 0, op2 & 2 != 0, imm5);
    }
    if rn == 15 && op2 == 3 && mid & 3 == 0 {
        let rotate = mid >> 2;
        return match op1 {
            8 => Sxtb16 { rd, rm, rotate },
            10 => Sxtb { rd, rm, rotate },
            11 => Sxth { rd, rm, rotate },
            12 => Uxtb16 { rd, rm, rotate },
            14 => Uxtb { rd, rm, rotate },
            15 => Uxth { rd, rm, rotate },
            _ => Unimplemented(inst),
        };
    }
    match (op1, op2, mid, rn) {
        (8, 5, 15, 0..=14) => Sel { rd, rn, rm },
        (10, 1, 15, _) => Ssat16 {
            rd,
            rn: rm,
            imm5: rn,
        },
        (14, 1, 15, _) => Usat16 {
            rd,
            rn: rm,
            imm5: rn,
        },
        (11, 1, 15, 15) => Rev { rd, rn: rm },
        (11, 5, 15, 15) => Rev16 { rd, rn: rm },
        (15, 1, 15, 15) => Rbit { rd, rn: rm },
        (15, 5, 15, 15) => Revsh { rd, rn: rm },
        _ => Unimplemented(inst),
    }
}

/// T32 F3xx with bit 15 clear: plain immediates, not modified-immediate ALU ops.
pub(super) fn decode_thumb_media_imm(inst: u32) -> A32Inst {
    use A32Inst::*;
    let rd = ((inst >> 8) & 15) as u8;
    let rn = ((inst >> 16) & 15) as u8;
    let shift = (((inst >> 10) & 28) | ((inst >> 6) & 3)) as u8;
    let imm5 = (inst & 31) as u8;
    if rd == 15 || inst & 0x20 != 0 {
        return Unimplemented(inst);
    }
    match (inst >> 20) & 15 {
        6 => insert(inst, rd, rn, shift, imm5),
        4 | 12 => extract(inst, rd, rn, shift, imm5, inst & (1 << 23) != 0),
        op @ (0 | 2 | 8 | 10) if rn != 15 => {
            let asr = op & 2 != 0;
            let unsigned = op & 8 != 0;
            // In T32 the ASR #0 encoding selects the two halfword form.
            if asr && shift == 0 {
                return match (unsigned, imm5) {
                    (false, 0..=15) => Ssat16 { rd, rn, imm5 },
                    (true, 0..=15) => Usat16 { rd, rn, imm5 },
                    _ => Unimplemented(inst),
                };
            }
            saturate(rd, rn, imm5, unsigned, asr, shift)
        }
        _ => Unimplemented(inst),
    }
}

/// Thumb FAxx register data processing, after the extend aliases.
pub(super) fn decode_thumb_media(inst: u32) -> A32Inst {
    use A32Inst::*;
    let rn = ((inst >> 16) & 15) as u8;
    let rd = ((inst >> 8) & 15) as u8;
    let rm = (inst & 15) as u8;
    if inst & 0xf000 != 0xf000 || [rd, rn, rm].contains(&15) {
        return Unimplemented(inst);
    }
    let op1 = (inst >> 20) & 15;
    let op2 = (inst >> 4) & 15;
    if op2 < 8 {
        let op = match op1 {
            8 => ParallelOp::Add8,
            9 => ParallelOp::Add16,
            10 => ParallelOp::Asx,
            12 => ParallelOp::Sub8,
            13 => ParallelOp::Sub16,
            14 => ParallelOp::Sax,
            _ => return Unimplemented(inst),
        };
        let mode = match op2 & 3 {
            0 => ParallelMode::SetGe,
            1 => ParallelMode::Saturating,
            2 => ParallelMode::Halving,
            _ => return Unimplemented(inst),
        };
        return parallel(rd, rn, rm, op, mode, op2 & 4 != 0);
    }
    match (op1, op2) {
        (8, 8) => Qadd { rd, rn, rm },
        (8, 9) => Qdadd { rd, rn, rm },
        (8, 10) => Qsub { rd, rn, rm },
        (8, 11) => Qdsub { rd, rn, rm },
        (9, 8) if rn == rm => Rev { rd, rn },
        (9, 9) if rn == rm => Rev16 { rd, rn },
        (9, 10) if rn == rm => Rbit { rd, rn },
        (9, 11) if rn == rm => Revsh { rd, rn },
        (10, 8) => Sel { rd, rn, rm },
        (11, 8) if rn == rm => Clz { rd, rm },
        _ => Unimplemented(inst),
    }
}

#[cfg(test)]
mod tests {
    use crate::decoder::{A32Inst::*, decode_a32, decode_thumb16, decode_thumb32};

    #[test]
    fn media_register_encodings_do_not_alias_transfers_or_usada8() {
        let (rd, rn, rm) = (3, 1, 2);
        for (arm, thumb, expected) in [
            (0xe681_3fb2, 0xfaa1_f382, Sel { rd, rn, rm }),
            (0xe611_3f92, 0xfa81_f302, Sadd8 { rd, rn, rm }),
            (0xe651_3f92, 0xfa81_f342, Uadd8 { rd, rn, rm }),
            (0xe783_f211, 0xfb71_f302, Usad8 { rd, rn, rm }),
            (0xe783_4211, 0xfb71_4302, Usada8 { rd, rn, rm, ra: 4 }),
            (0xe6ff_3f31, 0xfa91_f3a1, Rbit { rd, rn }),
            (0xe16f_3f11, 0xfab1_f381, Clz { rd, rm: rn }),
        ] {
            assert_eq!(decode_a32(arm).unwrap(), expected, "ARM {arm:#010x}");
            assert_eq!(
                decode_thumb32(thumb).unwrap(),
                expected,
                "Thumb {thumb:#010x}"
            );
        }
    }

    #[test]
    fn media_reverse_short_and_wide_encodings_agree() {
        let (rd, rn) = (3, 1);
        for (arm, narrow, wide, expected) in [
            (0xe6bf_3f31, 0xba0b, 0xfa91_f381, Rev { rd, rn }),
            (0xe6bf_3fb1, 0xba4b, 0xfa91_f391, Rev16 { rd, rn }),
            (0xe6ff_3fb1, 0xbacb, 0xfa91_f3b1, Revsh { rd, rn }),
        ] {
            assert_eq!(decode_a32(arm).unwrap(), expected);
            assert_eq!(decode_thumb16(narrow).unwrap(), expected);
            assert_eq!(decode_thumb32(wide).unwrap(), expected);
        }
        assert_eq!(decode_thumb16(0xba8b).unwrap(), Unimplemented(0xba8b));
    }

    #[test]
    fn media_invalid_fields_do_not_fall_through_to_load_store() {
        for word in [
            0xe611_3e92,
            0xe611_3fb2,
            0xe611_ff92,
            0xe68f_3fb2,
            0xe681_3fbf,
            0xe7c0_3091, // BFI msb < lsb
            0xe7ff_30d1, // UBFX lsb + width > 32
        ] {
            assert_eq!(decode_a32(word).unwrap(), Unimplemented(word));
        }
        for word in [
            0xfa81_0302,
            0xfa81_f332,
            0xfa91_f382,
            0xfaa1_ff82,
            0xfaa1_f38f,
            0xfa8f_f302,
            0xfa2f_ff81,
            0xfa3f_f38f,
            0xf361_0340,
            0xf3c1_035f,
            0xf321_0310,
            0xeac1_0312,
        ] {
            assert_eq!(decode_thumb32(word).unwrap(), Unimplemented(word));
        }
    }
}
