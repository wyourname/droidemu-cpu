use super::super::a32_inst::{
    A32Inst, NeonAesOp, NeonNarrowMode, NeonNarrowOp, NeonPostIndex, NeonSha1ThreeOp,
    NeonSha1TwoOp, NeonSha256ThreeOp, NeonStructureMode, NeonThreeSameOp,
};
use crate::error::Result;

/// Decode the ARM state encoding of the ARMv7 Advanced SIMD three-register
/// integer/bitwise instruction class.
///
/// Advanced SIMD has a separate unconditional encoding space (`cond=1111`),
/// so this decoder is called only from the unconditional A32 path.  Keeping
/// the class recognition here is important: the same coprocessor fields are
/// used by VFP, but the operation and register fields have different meaning.
pub fn decode_a32(inst: u32) -> Option<Result<A32Inst>> {
    if let Some(decoded) = decode_load_duplicate_structures(inst) {
        return Some(Ok(decoded));
    }
    if let Some(decoded) = decode_load_store_single_lane_structures(inst) {
        return Some(Ok(decoded));
    }
    if let Some(decoded) = decode_load_store_multiple_structures(inst) {
        return Some(Ok(decoded));
    }
    if let Some(decoded) = decode_aes(inst) {
        return Some(Ok(decoded));
    }
    if let Some(decoded) = decode_sha1(inst) {
        return Some(Ok(decoded));
    }
    if let Some(decoded) = decode_sha256(inst) {
        return Some(Ok(decoded));
    }
    if let Some(decoded) = decode_narrow(inst) {
        return Some(Ok(decoded));
    }

    // Three-register same occupies the `001` major class, has bit 23 clear,
    // and uses bit 4 to distinguish arithmetic (0) from logical (1).
    if ((inst >> 25) & 0x7) != 0b001 || ((inst >> 23) & 1) != 0 {
        return None;
    }

    let q = ((inst >> 6) & 1) != 0;
    let dd = simd_reg(inst, 12, 22);
    let dn = simd_reg(inst, 16, 7);
    let dm = simd_reg(inst, 0, 5);

    let op = (inst >> 8) & 0xf;
    let size = ((inst >> 20) & 0x3) as u8;
    let u = ((inst >> 24) & 1) != 0;

    let bit4 = (inst >> 4) & 1;
    let (operation, element_bits) = if bit4 == 0 && op == 0b1000 {
        let operation = if u {
            NeonThreeSameOp::Sub
        } else {
            NeonThreeSameOp::Add
        };
        (operation, 8u8 << size)
    } else if bit4 == 1 && (op == 0b0000 || op == 0b0010) {
        let operation = if op == 0b0000 {
            NeonThreeSameOp::SaturatingAdd { unsigned: u }
        } else {
            NeonThreeSameOp::SaturatingSub { unsigned: u }
        };
        (operation, 8u8 << size)
    } else if bit4 == 1 && op == 0b1001 {
        // U=1 is VMUL.P8 (polynomial multiplication), which is not integer
        // lane multiplication. I64 is not allocated for this instruction.
        if u || size == 3 {
            return Some(Ok(A32Inst::Unimplemented(inst)));
        }
        (NeonThreeSameOp::Mul, 8u8 << size)
    } else if bit4 == 1 && op == 0b0001 {
        // In the logical encoding size is an operation selector rather than
        // a lane width.  Logical operations operate on the complete D/Q bit
        // pattern and therefore do not expose an element width to execution.
        let operation = match (u, size) {
            (false, 0b00) => NeonThreeSameOp::And,
            (false, 0b01) => NeonThreeSameOp::Bic,
            (false, 0b10) => NeonThreeSameOp::Orr,
            (false, 0b11) => NeonThreeSameOp::Orn,
            (true, 0b00) => NeonThreeSameOp::Eor,
            _ => return Some(Ok(A32Inst::Unimplemented(inst))),
        };
        (operation, 64)
    } else {
        return None;
    };

    if q && (dd & 1 != 0 || dn & 1 != 0 || dm & 1 != 0) {
        return Some(Ok(A32Inst::Unimplemented(inst)));
    }

    Some(Ok(A32Inst::NeonThreeSame {
        dd,
        dn,
        dm,
        element_bits,
        q,
        op: operation,
    }))
}

fn decode_aes(inst: u32) -> Option<A32Inst> {
    let op = match inst & 0xffb3_0fd0 {
        0xf3b0_0300 => NeonAesOp::EncryptRound,
        0xf3b0_0340 => NeonAesOp::DecryptRound,
        0xf3b0_0380 => NeonAesOp::MixColumns,
        0xf3b0_03c0 => NeonAesOp::InverseMixColumns,
        _ => return None,
    };
    let dd = simd_reg(inst, 12, 22);
    let dm = simd_reg(inst, 0, 5);
    let size = (inst >> 18) & 0x3;
    if size != 0 || dd & 1 != 0 || dm & 1 != 0 {
        return Some(A32Inst::Unimplemented(inst));
    }
    Some(A32Inst::NeonAes { dd, dm, op })
}

fn decode_sha256(inst: u32) -> Option<A32Inst> {
    // SHA256H/H2/SU1 share one three-register class. Bits [21:20] select
    // the operation; selector 3 is unallocated. Q must be set and every
    // encoded D-register index must be even.
    if inst & 0xff80_0f10 == 0xf300_0c00 {
        let op = match (inst >> 20) & 0x3 {
            0 => NeonSha256ThreeOp::HashUpdate1,
            1 => NeonSha256ThreeOp::HashUpdate2,
            2 => NeonSha256ThreeOp::ScheduleUpdate1,
            _ => return Some(A32Inst::Unimplemented(inst)),
        };
        let dd = simd_reg(inst, 12, 22);
        let dn = simd_reg(inst, 16, 7);
        let dm = simd_reg(inst, 0, 5);
        let q = (inst >> 6) & 1 != 0;
        if !q || dd & 1 != 0 || dn & 1 != 0 || dm & 1 != 0 {
            return Some(A32Inst::Unimplemented(inst));
        }
        return Some(A32Inst::NeonSha256Three { dd, dn, dm, op });
    }

    // SHA256SU0 shares its major class with the AES two-register
    // instructions, but requires size=10 rather than size=00.
    if inst & 0xffb3_0fd0 == 0xf3b2_03c0 {
        let dd = simd_reg(inst, 12, 22);
        let dm = simd_reg(inst, 0, 5);
        let size = (inst >> 18) & 0x3;
        if size != 2 || dd & 1 != 0 || dm & 1 != 0 {
            return Some(A32Inst::Unimplemented(inst));
        }
        return Some(A32Inst::NeonSha256Schedule0 { dd, dm });
    }

    None
}

fn decode_sha1(inst: u32) -> Option<A32Inst> {
    if inst & 0xff80_0f10 == 0xf200_0c00 {
        let op = match (inst >> 20) & 0x3 {
            0 => NeonSha1ThreeOp::Choose,
            1 => NeonSha1ThreeOp::Parity,
            2 => NeonSha1ThreeOp::Majority,
            3 => NeonSha1ThreeOp::ScheduleUpdate0,
            _ => unreachable!(),
        };
        let dd = simd_reg(inst, 12, 22);
        let dn = simd_reg(inst, 16, 7);
        let dm = simd_reg(inst, 0, 5);
        let q = (inst >> 6) & 1 != 0;
        if !q || dd & 1 != 0 || dn & 1 != 0 || dm & 1 != 0 {
            return Some(A32Inst::Unimplemented(inst));
        }
        return Some(A32Inst::NeonSha1Three { dd, dn, dm, op });
    }

    let op = match inst & 0xffb3_0fd0 {
        0xf3b1_02c0 => NeonSha1TwoOp::FixedRotate,
        0xf3b2_0380 => NeonSha1TwoOp::ScheduleUpdate1,
        _ => return None,
    };
    let dd = simd_reg(inst, 12, 22);
    let dm = simd_reg(inst, 0, 5);
    let size = (inst >> 18) & 0x3;
    if size != 2 || dd & 1 != 0 || dm & 1 != 0 {
        return Some(A32Inst::Unimplemented(inst));
    }
    Some(A32Inst::NeonSha1Two { dd, dm, op })
}

fn decode_narrow(inst: u32) -> Option<A32Inst> {
    let (dd, dm) = (simd_reg(inst, 12, 22), simd_reg(inst, 0, 5));

    let direct = if inst & 0xffb3_0fd0 == 0xf3b2_0200 {
        Some(NeonNarrowOp::Truncate)
    } else if inst & 0xffb3_0fd0 == 0xf3b2_0240 {
        Some(NeonNarrowOp::SaturatingSignedToUnsigned)
    } else if inst & 0xffb3_0f90 == 0xf3b2_0280 {
        Some(if (inst >> 6) & 1 == 0 {
            NeonNarrowOp::SaturatingSigned
        } else {
            NeonNarrowOp::SaturatingUnsigned
        })
    } else {
        None
    };

    if let Some(op) = direct {
        let size = ((inst >> 18) & 0x3) as u8;
        if size == 3 || dm & 1 != 0 {
            return Some(A32Inst::Unimplemented(inst));
        }
        return Some(A32Inst::NeonNarrow {
            dd,
            dm,
            source_bits: 16u8 << size,
            mode: NeonNarrowMode::Move,
            op,
        });
    }

    let (mode, op) = if inst & 0xff80_0fd0 == 0xf280_0810 {
        (
            NeonNarrowMode::ShiftRight {
                amount: 0,
                rounding: false,
            },
            NeonNarrowOp::Truncate,
        )
    } else if inst & 0xff80_0fd0 == 0xf280_0850 {
        (
            NeonNarrowMode::ShiftRight {
                amount: 0,
                rounding: true,
            },
            NeonNarrowOp::Truncate,
        )
    } else if inst & 0xff80_0fd0 == 0xf380_0810 {
        (
            NeonNarrowMode::ShiftRight {
                amount: 0,
                rounding: false,
            },
            NeonNarrowOp::SaturatingSignedToUnsigned,
        )
    } else if inst & 0xff80_0fd0 == 0xf380_0850 {
        (
            NeonNarrowMode::ShiftRight {
                amount: 0,
                rounding: true,
            },
            NeonNarrowOp::SaturatingSignedToUnsigned,
        )
    } else if inst & 0xfe80_0fd0 == 0xf280_0910 {
        let unsigned = (inst >> 24) & 1 != 0;
        (
            NeonNarrowMode::ShiftRight {
                amount: 0,
                rounding: false,
            },
            if unsigned {
                NeonNarrowOp::SaturatingUnsigned
            } else {
                NeonNarrowOp::SaturatingSigned
            },
        )
    } else if inst & 0xfe80_0fd0 == 0xf280_0950 {
        let unsigned = (inst >> 24) & 1 != 0;
        (
            NeonNarrowMode::ShiftRight {
                amount: 0,
                rounding: true,
            },
            if unsigned {
                NeonNarrowOp::SaturatingUnsigned
            } else {
                NeonNarrowOp::SaturatingSigned
            },
        )
    } else {
        return None;
    };

    let imm6 = ((inst >> 16) & 0x3f) as u8;
    if imm6 & 0x38 == 0 || dm & 1 != 0 {
        return Some(A32Inst::Unimplemented(inst));
    }
    let source_bits = if imm6 < 16 {
        16
    } else if imm6 < 32 {
        32
    } else {
        64
    };
    let amount = source_bits - imm6;
    let mode = match mode {
        NeonNarrowMode::ShiftRight { rounding, .. } => {
            NeonNarrowMode::ShiftRight { amount, rounding }
        }
        NeonNarrowMode::Move => unreachable!(),
    };
    Some(A32Inst::NeonNarrow {
        dd,
        dm,
        source_bits,
        mode,
        op,
    })
}

/// Decode the Thumb-2 form of the same Advanced SIMD class.
///
/// T32 places the unconditional/U prefix in bits [31:24] as `111U1111`,
/// while fields [23:0] are identical to the A32 form.  Normalize only that
/// architectural prefix and reuse the class decoder so ARM and Thumb cannot
/// drift into separate lane/register semantics.
pub fn decode_thumb32(inst: u32) -> Option<Result<A32Inst>> {
    let canonical_a32 = if inst & 0xef00_0000 == 0xef00_0000 {
        let u = (inst >> 28) & 1;
        0xf200_0000 | (u << 24) | (inst & 0x00ff_ffff)
    } else if inst & 0xff00_0000 == 0xf900_0000 {
        0xf400_0000 | (inst & 0x00ff_ffff)
    } else {
        return None;
    };
    decode_a32(canonical_a32).map(|decoded| {
        decoded.map(|decoded| match decoded {
            A32Inst::Unimplemented(_) => A32Inst::Unimplemented(inst),
            decoded => decoded,
        })
    })
}

fn decode_load_store_multiple_structures(inst: u32) -> Option<A32Inst> {
    // Advanced SIMD element/structure load-store uses the unconditional 0100
    // class. Bit 23 and bit 20 are fixed zero; D and L remain variable.
    if inst & 0x0f90_0000 != 0x0400_0000 {
        return None;
    }

    let (structure_count, register_count, register_stride) = match (inst >> 8) & 0xf {
        0b0000 => (4, 4, 1),
        0b0001 => (4, 4, 2),
        0b0010 => (1, 4, 1),
        0b0011 => (2, 4, 1),
        0b0100 => (3, 3, 1),
        0b0101 => (3, 3, 2),
        0b0110 => (1, 3, 1),
        0b0111 => (1, 1, 1),
        0b1000 => (2, 2, 1),
        0b1001 => (2, 2, 2),
        0b1010 => (1, 2, 1),
        _ => return None,
    };
    let vd = simd_reg(inst, 12, 22);
    let rn = ((inst >> 16) & 0xf) as u8;
    let rm = (inst & 0xf) as u8;
    let size = ((inst >> 6) & 0x3) as u8;
    let align = ((inst >> 4) & 0x3) as u8;

    let max_align = match register_count {
        1 | 3 => 1,
        2 => 2,
        4 => 3,
        _ => unreachable!(),
    };
    let last_register = vd as u16 + (register_count as u16 - 1) * register_stride as u16;
    if align > max_align || rn == 15 || last_register >= 32 || (structure_count > 1 && size == 3) {
        return Some(A32Inst::Unimplemented(inst));
    }

    let post_index = match rm {
        15 => NeonPostIndex::None,
        13 => NeonPostIndex::Immediate,
        register => NeonPostIndex::Register(register),
    };
    let alignment_bits = if align == 0 {
        None
    } else {
        Some(64u16 << (align - 1))
    };

    Some(A32Inst::NeonLoadStoreStructures {
        mode: NeonStructureMode::Multiple {
            load: (inst >> 21) & 1 != 0,
        },
        vd,
        rn,
        structure_count,
        register_count,
        register_stride,
        element_bits: 8u8 << size,
        alignment_bits,
        post_index,
    })
}

fn decode_load_store_single_lane_structures(inst: u32) -> Option<A32Inst> {
    if inst & 0x0f90_0000 != 0x0480_0000 {
        return None;
    }

    let size = ((inst >> 10) & 0x3) as u8;
    // Size 11 loads were handled by the duplicate decoder. Stores are
    // unallocated and must not fall through to the generic Thumb decoder.
    if size == 3 {
        return Some(A32Inst::Unimplemented(inst));
    }
    let structure_count = ((inst >> 8) & 0x3) as u8 + 1;
    let index_align = ((inst >> 4) & 0xf) as u8;
    let lane = index_align >> (size + 1);
    let register_stride = if structure_count == 1 || size == 0 {
        1
    } else {
        1 + ((index_align >> size) & 1)
    };
    let aligned = index_align & 1 != 0;
    // The low index_align bits encode alignment and (for 16/32-bit lists)
    // register spacing. Reject reserved combinations before constructing IR.
    let alignment_bits = match (structure_count, size) {
        (1, 0) if !aligned => None,
        (1, 1) if index_align & 2 == 0 => aligned.then_some(16),
        (1, 2) if index_align & 7 == 0 => None,
        (1, 2) if index_align & 7 == 3 => Some(32),
        (2, 0) => aligned.then_some(16),
        (2, 1) => aligned.then_some(32),
        (2, 2) if index_align & 2 == 0 => aligned.then_some(64),
        (3, 0 | 1) if !aligned => None,
        (3, 2) if index_align & 3 == 0 => None,
        (4, 0) => aligned.then_some(32),
        (4, 1) => aligned.then_some(64),
        (4, 2) if index_align & 3 == 0 => None,
        (4, 2) if index_align & 3 == 1 => Some(64),
        (4, 2) if index_align & 3 == 2 => Some(128),
        _ => return Some(A32Inst::Unimplemented(inst)),
    };
    let vd = simd_reg(inst, 12, 22);
    let rn = ((inst >> 16) & 0xf) as u8;
    let last_register = vd as u16 + (structure_count as u16 - 1) * register_stride as u16;
    if rn == 15 || last_register >= 32 {
        return Some(A32Inst::Unimplemented(inst));
    }

    let post_index = match (inst & 0xf) as u8 {
        15 => NeonPostIndex::None,
        13 => NeonPostIndex::Immediate,
        register => NeonPostIndex::Register(register),
    };
    Some(A32Inst::NeonLoadStoreStructures {
        mode: NeonStructureMode::SingleLane {
            load: (inst >> 21) & 1 != 0,
            lane,
        },
        vd,
        rn,
        structure_count,
        register_count: structure_count,
        register_stride,
        element_bits: 8u8 << size,
        alignment_bits,
        post_index,
    })
}

fn decode_load_duplicate_structures(inst: u32) -> Option<A32Inst> {
    if inst & 0x0fb0_0000 != 0x04a0_0000 {
        return None;
    }

    let structure_count = match (inst >> 8) & 0xf {
        0b1100 => 1,
        0b1101 => 2,
        0b1110 => 3,
        0b1111 => 4,
        _ => return None,
    };
    let size = ((inst >> 6) & 0x3) as u8;
    let expand = (inst >> 5) & 1 != 0;
    let aligned = (inst >> 4) & 1 != 0;
    let vd = simd_reg(inst, 12, 22);
    let rn = ((inst >> 16) & 0xf) as u8;
    let rm = (inst & 0xf) as u8;
    let (register_count, register_stride) = if structure_count == 1 {
        (if expand { 2 } else { 1 }, 1)
    } else {
        (structure_count, if expand { 2 } else { 1 })
    };
    // In the all-lanes encoding `size=11` is not a 64-bit element. It is
    // the second VLD4.32 alignment encoding and is allocated only with A=1.
    // Other A=1 combinations carry the architectural alignment hint below;
    // VLD1.8 and every aligned VLD3 form are unallocated.
    let (element_bits, alignment_bits) = match (structure_count, size, aligned) {
        (1, 0, false) => (8, None),
        (1, 1, false) => (16, None),
        (1, 1, true) => (16, Some(16)),
        (1, 2, false) => (32, None),
        (1, 2, true) => (32, Some(32)),
        (2, 0, false) => (8, None),
        (2, 0, true) => (8, Some(16)),
        (2, 1, false) => (16, None),
        (2, 1, true) => (16, Some(32)),
        (2, 2, false) => (32, None),
        (2, 2, true) => (32, Some(64)),
        (3, 0, false) => (8, None),
        (3, 1, false) => (16, None),
        (3, 2, false) => (32, None),
        (4, 0, false) => (8, None),
        (4, 0, true) => (8, Some(32)),
        (4, 1, false) => (16, None),
        (4, 1, true) => (16, Some(64)),
        (4, 2, false) => (32, None),
        (4, 2, true) => (32, Some(64)),
        (4, 3, true) => (32, Some(128)),
        _ => return Some(A32Inst::Unimplemented(inst)),
    };
    let last_register = vd as u16 + (register_count as u16 - 1) * register_stride as u16;
    if rn == 15 || last_register >= 32 {
        return Some(A32Inst::Unimplemented(inst));
    }

    let post_index = match rm {
        15 => NeonPostIndex::None,
        13 => NeonPostIndex::Immediate,
        register => NeonPostIndex::Register(register),
    };
    Some(A32Inst::NeonLoadStoreStructures {
        mode: NeonStructureMode::Duplicate,
        vd,
        rn,
        structure_count,
        register_count,
        register_stride,
        element_bits,
        alignment_bits,
        post_index,
    })
}

fn simd_reg(inst: u32, low_shift: u32, high_bit: u32) -> u8 {
    (((inst >> low_shift) & 0xf) | (((inst >> high_bit) & 1) << 4)) as u8
}
