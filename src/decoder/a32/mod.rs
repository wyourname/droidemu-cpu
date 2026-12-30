mod branch;
mod dp;
mod load_store;
mod media;
mod multiply;
mod neon;
mod system;
pub mod thumb;
pub mod vfp;

use super::a32_inst::A32Inst;
use crate::error::Result;

pub use thumb::{decode_thumb16, decode_thumb16_in_it, decode_thumb32};

/// Decode a single ARM32 instruction.
///
/// Uses the standard A32 encoding based on bits `[27:25]` and condition field.
pub fn decode_a32(inst: u32) -> Result<A32Inst> {
    let cond = ((inst >> 28) & 0xF) as u8;

    // Check for unconditional instructions first (cond = 0xF)
    if cond == 0xF {
        return decode_unconditional(inst);
    }

    let decoded = decode_a32_inner(inst)?;

    // Wrap with condition code (skip if Always = 0xE for efficiency)
    if cond == 0xE {
        Ok(decoded)
    } else {
        Ok(A32Inst::WithCond {
            cond,
            inst: Box::new(decoded),
        })
    }
}

fn decode_a32_inner(inst: u32) -> Result<A32Inst> {
    // A32 MOVW/MOVT use the data-processing immediate major class but do not
    // encode a rotated Operand2. Decode the architectural classes before the
    // generic data-processing table.
    match inst & 0x0ff0_0000 {
        0x0300_0000 => {
            let rd = ((inst >> 12) & 0xf) as u8;
            let imm16 = ((((inst >> 16) & 0xf) << 12) | (inst & 0xfff)) as u16;
            return Ok(A32Inst::MovWide { rd, imm16 });
        }
        0x0340_0000 => {
            let rd = ((inst >> 12) & 0xf) as u8;
            let imm16 = ((((inst >> 16) & 0xf) << 12) | (inst & 0xfff)) as u16;
            return Ok(A32Inst::MovTop { rd, imm16 });
        }
        _ => {}
    }

    let op0 = (inst >> 25) & 0x7;
    let op2 = (inst >> 4) & 0xF;

    match op0 {
        0b000 => {
            if inst & 0x0f90_0090 == 0x0100_0080 {
                system::decode_misc(inst)
            } else if op2 == 0x9 {
                multiply::decode_multiply(inst)
            } else if (op2 & 0x9) == 0x9 {
                load_store::decode_extra_load_store(inst)
            } else if (op2 & 0x1) == 1 {
                // Register-controlled Operand2 shares bit 4 with misc ops.
                // Test/compare opcodes with S=0 select the misc encoding space.
                if inst & 0x0190_0000 == 0x0100_0000 {
                    system::decode_misc(inst)
                } else {
                    dp::decode_dp_reg(inst)
                }
            } else {
                let opcode = (inst >> 21) & 0xF;
                let rn = (inst >> 16) & 0xF;
                if opcode == 0b1000 && rn == 0xF && (inst & 0xFFF) == 0 {
                    system::decode_misc(inst)
                } else {
                    dp::decode_dp_reg(inst)
                }
            }
        }
        0b001 => dp::decode_dp_imm(inst),
        0b010 => load_store::decode_load_store_imm(inst),
        0b011 => {
            if (op2 & 0x1) == 0 {
                load_store::decode_load_store_reg(inst)
            } else {
                Ok(media::decode_media(inst))
            }
        }
        0b100 => load_store::decode_load_store_multiple(inst),
        0b101 => branch::decode_branch(inst),
        0b110 => {
            let cp = ((inst >> 8) & 0xF) as u8;
            if cp == 0b1010 || cp == 0b1011 {
                vfp::decode_vfp_load_store(inst)
            } else {
                Ok(A32Inst::Unimplemented(inst))
            }
        }
        0b111 => system::decode_system(inst),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

/// Decode unconditional instructions (condition = 0xF).
fn decode_unconditional(inst: u32) -> Result<A32Inst> {
    let bits_27_20 = (inst >> 20) & 0xFF;
    let bits_11_4 = (inst >> 4) & 0xFF;
    let bits_27_25 = (inst >> 25) & 0x7;

    // ARMv7 DSB/DMB/ISB A1 encodings. The low nibble is the barrier option.
    // These occupy the unconditional 0b010 major class.
    match inst & 0xffff_fff0 {
        0xf57f_f040 => return Ok(A32Inst::Dsb),
        0xf57f_f050 => return Ok(A32Inst::Dmb),
        0xf57f_f060 => return Ok(A32Inst::Isb),
        _ => {}
    }

    // ARMv7 Advanced SIMD uses the unconditional encoding space and must be
    // classified before generic preload/cache hints or VFP coprocessor paths.
    if let Some(decoded) = neon::decode_a32(inst) {
        return decoded;
    }

    // PLD/PLDW/PLI are non-faulting preload hints. Immediate/literal forms
    // occupy 0b010; register forms occupy 0b011 and require bit 4 to be zero.
    // Match the hint fields rather than treating the whole 0b011 class as NOP.
    let preload_immediate = inst & 0xff30_f000 == 0xf510_f000 || inst & 0xff70_f000 == 0xf450_f000;
    let preload_register = inst & 0xff30_f010 == 0xf710_f000 || inst & 0xff70_f010 == 0xf650_f000;
    if preload_immediate || preload_register {
        return Ok(A32Inst::Nop);
    }

    // BLX (immediate) — bits[27:25]=0b101, op1[7:5]=0b101
    if bits_27_25 == 0b101 && (bits_27_20 & 0xE0) == 0xA0 {
        let imm24 = (inst & 0xFFFFFF) as i32;
        let h = ((inst >> 24) & 1) != 0;
        let offset = if imm24 & (1 << 23) != 0 {
            imm24 | !0xFFFFFF
        } else {
            imm24
        };
        return Ok(A32Inst::BlxImm { imm24: offset, h });
    }

    // Cache maintenance and barriers (bits[27:25]=0b111, bit[24]=1)
    if bits_27_25 == 0b111 && (inst >> 24) & 1 == 1 {
        // DMB/DSB/ISB: bits[7:4]=0b1111
        if bits_11_4 == 0b1111_1111 {
            let _option = (inst & 0xF) as u8;
            let opc2 = (inst >> 4) & 0xF;
            return match opc2 {
                0b0101 => Ok(A32Inst::Dmb),
                0b0100 => Ok(A32Inst::Dsb),
                0b0110 => Ok(A32Inst::Isb),
                _ => Ok(A32Inst::Nop), // Other cache ops — treat as hint
            };
        }
        // Other cache maintenance (IC IALL, DC CIALL, etc.) — treat as NOP
        return Ok(A32Inst::Nop);
    }

    // Unconditional Advanced SIMD and VFP
    // VFP unconditional instructions: bits[27:24]=0b1110, bit[4]=0 or 1
    if bits_27_25 == 0b111 {
        let cp = ((inst >> 8) & 0xF) as u8;
        if cp == 0b1010 || cp == 0b1011 {
            return vfp::decode_vfp(inst);
        }
    }
    // VFP load/store unconditional: bits[27:25]=0b110
    if bits_27_25 == 0b110 {
        let cp = ((inst >> 8) & 0xF) as u8;
        if cp == 0b1010 || cp == 0b1011 {
            return vfp::decode_vfp_load_store(inst);
        }
    }
    Ok(A32Inst::Unimplemented(inst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{
        NeonAesOp, NeonNarrowMode, NeonNarrowOp, NeonPostIndex, NeonSha1ThreeOp, NeonSha1TwoOp,
        NeonSha256ThreeOp, NeonStructureMode, NeonThreeSameOp,
    };

    #[test]
    fn test_decode_mov_r0_42() {
        let inst = decode_a32(0xE3A0002A).unwrap();
        assert_eq!(
            inst,
            A32Inst::MovImm {
                rd: 0,
                imm: 42,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn decodes_armv7_unconditional_barriers() {
        assert_eq!(decode_a32(0xf57f_f04f).unwrap(), A32Inst::Dsb);
        assert_eq!(decode_a32(0xf57f_f05f).unwrap(), A32Inst::Dmb);
        assert_eq!(decode_a32(0xf57f_f06f).unwrap(), A32Inst::Isb);
    }

    #[test]
    fn decodes_armv7_preload_hints_with_immediate_literal_and_register_offsets() {
        for inst in [
            0xf5d1_f040, // pld [r1, #64], used by bionic's pthread setup
            0xf551_f040, // pld [r1, #-64]
            0xf5df_f040, // pld [pc, #64]
            0xf4d1_f040, // pli [r1, #64]
            0xf451_f040, // pli [r1, #-64]
            0xf591_f040, // pldw [r1, #64]
            0xf7d1_f002, // pld [r1, r2]
            0xf751_f102, // pld [r1, -r2, lsl #2]
            0xf6d1_f002, // pli [r1, r2]
            0xf791_f002, // pldw [r1, r2]
        ] {
            assert_eq!(decode_a32(inst).unwrap(), A32Inst::Nop, "0x{inst:08X}");
        }
    }

    #[test]
    fn preload_hint_decode_does_not_accept_unallocated_register_forms() {
        for inst in [0xf7d1_f012, 0xf6d1_f012, 0xf7d1_0002] {
            assert_eq!(decode_a32(inst).unwrap(), A32Inst::Unimplemented(inst));
        }
    }

    #[test]
    fn decodes_vfp_status_register_transfers_without_aliasing_s0() {
        assert_eq!(decode_a32(0xeef1_0a10).unwrap(), A32Inst::Vmrs { rt: 0 });
        assert_eq!(decode_a32(0xeee1_1a10).unwrap(), A32Inst::Vmsr { rt: 1 });
        assert_eq!(decode_a32(0xeef1_fa10).unwrap(), A32Inst::Vmrs { rt: 15 });
    }

    #[test]
    fn decodes_advanced_simd_three_register_integer_arithmetic() {
        assert_eq!(
            decode_a32(0xf201_0802).unwrap(), // vadd.i8 d0, d1, d2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 8,
                q: false,
                op: NeonThreeSameOp::Add,
            }
        );
        assert_eq!(
            decode_a32(0xf322_0844).unwrap(), // vsub.i32 q0, q1, q2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 2,
                dm: 4,
                element_bits: 32,
                q: true,
                op: NeonThreeSameOp::Sub,
            }
        );
        assert_eq!(
            decode_a32(0xf243_18a5).unwrap(), // vadd.i8 d17, d19, d21
            A32Inst::NeonThreeSame {
                dd: 17,
                dn: 19,
                dm: 21,
                element_bits: 8,
                q: false,
                op: NeonThreeSameOp::Add,
            }
        );
        assert_eq!(
            decode_a32(0xf212_0954).unwrap(), // vmul.i16 q0, q1, q2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 2,
                dm: 4,
                element_bits: 16,
                q: true,
                op: NeonThreeSameOp::Mul,
            }
        );
    }

    #[test]
    fn decodes_advanced_simd_three_register_logical_operations() {
        let cases = [
            (0xf201_0112, NeonThreeSameOp::And),
            (0xf211_0112, NeonThreeSameOp::Bic),
            (0xf221_0112, NeonThreeSameOp::Orr),
            (0xf231_0112, NeonThreeSameOp::Orn),
            (0xf301_0112, NeonThreeSameOp::Eor),
        ];

        for (encoding, op) in cases {
            assert_eq!(
                decode_a32(encoding).unwrap(),
                A32Inst::NeonThreeSame {
                    dd: 0,
                    dn: 1,
                    dm: 2,
                    element_bits: 64,
                    q: false,
                    op,
                }
            );
        }
    }

    #[test]
    fn decodes_advanced_simd_signed_and_unsigned_saturating_arithmetic() {
        assert_eq!(
            decode_a32(0xf201_0012).unwrap(), // vqadd.s8 d0, d1, d2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 8,
                q: false,
                op: NeonThreeSameOp::SaturatingAdd { unsigned: false },
            }
        );
        assert_eq!(
            decode_a32(0xf322_0254).unwrap(), // vqsub.u32 q0, q1, q2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 2,
                dm: 4,
                element_bits: 32,
                q: true,
                op: NeonThreeSameOp::SaturatingSub { unsigned: true },
            }
        );
    }

    #[test]
    fn decodes_advanced_simd_vld1_vst1_lists_and_post_index_modes() {
        assert_eq!(
            decode_a32(0xf420_070f).unwrap(), // vld1.8 {d0}, [r0]
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: true },
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 1,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::None,
            }
        );
        assert_eq!(
            decode_a32(0xf400_0a0d).unwrap(), // vst1.8 {d0,d1}, [r0]!
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: false },
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Immediate,
            }
        );
        assert_eq!(
            decode_a32(0xf467_0a01).unwrap(), // vld1.8 {d16,d17}, [r7], r1
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: true },
                vd: 16,
                rn: 7,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Register(1),
            }
        );
        assert_eq!(
            decode_a32(0xf404_2a6d).unwrap(), // vst1.16 {d2,d3}, [r4:128]!
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: false },
                vd: 2,
                rn: 4,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 16,
                alignment_bits: Some(128),
                post_index: NeonPostIndex::Immediate,
            }
        );
    }

    #[test]
    fn decodes_vld2_vld3_vld4_structure_counts_and_register_strides() {
        let cases = [
            (
                0xf420_080f,
                A32Inst::NeonLoadStoreStructures {
                    mode: NeonStructureMode::Multiple { load: true },
                    vd: 0,
                    rn: 0,
                    structure_count: 2,
                    register_count: 2,
                    register_stride: 1,
                    element_bits: 8,
                    alignment_bits: None,
                    post_index: NeonPostIndex::None,
                },
            ),
            (
                0xf420_030f,
                A32Inst::NeonLoadStoreStructures {
                    mode: NeonStructureMode::Multiple { load: true },
                    vd: 0,
                    rn: 0,
                    structure_count: 2,
                    register_count: 4,
                    register_stride: 1,
                    element_bits: 8,
                    alignment_bits: None,
                    post_index: NeonPostIndex::None,
                },
            ),
            (
                0xf420_040f,
                A32Inst::NeonLoadStoreStructures {
                    mode: NeonStructureMode::Multiple { load: true },
                    vd: 0,
                    rn: 0,
                    structure_count: 3,
                    register_count: 3,
                    register_stride: 1,
                    element_bits: 8,
                    alignment_bits: None,
                    post_index: NeonPostIndex::None,
                },
            ),
            (
                0xf420_000f,
                A32Inst::NeonLoadStoreStructures {
                    mode: NeonStructureMode::Multiple { load: true },
                    vd: 0,
                    rn: 0,
                    structure_count: 4,
                    register_count: 4,
                    register_stride: 1,
                    element_bits: 8,
                    alignment_bits: None,
                    post_index: NeonPostIndex::None,
                },
            ),
            (
                0xf420_090f,
                A32Inst::NeonLoadStoreStructures {
                    mode: NeonStructureMode::Multiple { load: true },
                    vd: 0,
                    rn: 0,
                    structure_count: 2,
                    register_count: 2,
                    register_stride: 2,
                    element_bits: 8,
                    alignment_bits: None,
                    post_index: NeonPostIndex::None,
                },
            ),
        ];
        for (encoding, expected) in cases {
            assert_eq!(decode_a32(encoding).unwrap(), expected);
        }
    }

    #[test]
    fn decodes_single_lane_structure_loads_and_stores() {
        // Assembled ARM encodings, including the last legal D register/lane.
        let cases = [
            (
                0xf4a1_030d,
                0xf481_030d,
                0,
                4,
                1,
                8,
                0,
                None,
                NeonPostIndex::Immediate,
            ),
            (
                0xf4e1_f0ef,
                0xf4c1_f0ef,
                31,
                1,
                1,
                8,
                7,
                None,
                NeonPostIndex::None,
            ),
            (
                0xf4e1_f4dd,
                0xf4c1_f4dd,
                31,
                1,
                1,
                16,
                3,
                Some(16),
                NeonPostIndex::Immediate,
            ),
            (
                0xf4e1_f8b2,
                0xf4c1_f8b2,
                31,
                1,
                1,
                32,
                1,
                Some(32),
                NeonPostIndex::Register(2),
            ),
            (
                0xf4e1_e1fd,
                0xf4c1_e1fd,
                30,
                2,
                1,
                8,
                7,
                Some(16),
                NeonPostIndex::Immediate,
            ),
            (
                0xf4e1_d5f2,
                0xf4c1_d5f2,
                29,
                2,
                2,
                16,
                3,
                Some(32),
                NeonPostIndex::Register(2),
            ),
            (
                0xf4e1_d9df,
                0xf4c1_d9df,
                29,
                2,
                2,
                32,
                1,
                Some(64),
                NeonPostIndex::None,
            ),
            (
                0xf4e1_d2e2,
                0xf4c1_d2e2,
                29,
                3,
                1,
                8,
                7,
                None,
                NeonPostIndex::Register(2),
            ),
            (
                0xf4e1_b6ed,
                0xf4c1_b6ed,
                27,
                3,
                2,
                16,
                3,
                None,
                NeonPostIndex::Immediate,
            ),
            (
                0xf4e1_bacf,
                0xf4c1_bacf,
                27,
                3,
                2,
                32,
                1,
                None,
                NeonPostIndex::None,
            ),
            (
                0xf4e1_c3ff,
                0xf4c1_c3ff,
                28,
                4,
                1,
                8,
                7,
                Some(32),
                NeonPostIndex::None,
            ),
            (
                0xf4e1_97f2,
                0xf4c1_97f2,
                25,
                4,
                2,
                16,
                3,
                Some(64),
                NeonPostIndex::Register(2),
            ),
            (
                0xf4e1_9bdd,
                0xf4c1_9bdd,
                25,
                4,
                2,
                32,
                1,
                Some(64),
                NeonPostIndex::Immediate,
            ),
            (
                0xf4e1_9bed,
                0xf4c1_9bed,
                25,
                4,
                2,
                32,
                1,
                Some(128),
                NeonPostIndex::Immediate,
            ),
        ];
        for (load_word, store_word, vd, count, stride, bits, lane, alignment_bits, post_index) in
            cases
        {
            for (encoding, load) in [(load_word, true), (store_word, false)] {
                assert_eq!(
                    decode_a32(encoding).unwrap(),
                    A32Inst::NeonLoadStoreStructures {
                        mode: NeonStructureMode::SingleLane { load, lane },
                        vd,
                        rn: 1,
                        structure_count: count,
                        register_count: count,
                        register_stride: stride,
                        element_bits: bits,
                        alignment_bits,
                        post_index,
                    },
                    "encoding={encoding:#010x}"
                );
            }
        }
    }

    #[test]
    fn rejects_reserved_single_lane_fields_and_register_list_overflow() {
        for load_word in [
            0xf4a1_001f, // VLD1.8: reserved alignment bit
            0xf4a1_042f, // VLD1.16: no register-spacing bit
            0xf4a1_081f, // VLD1.32: alignment must be 000 or 011
            0xf4a1_082f,
            0xf4a1_084f,
            0xf4a1_092f, // VLD2.32: index_align<1> is reserved
            0xf4a1_021f, // VLD3 does not encode explicit alignment
            0xf4a1_061f,
            0xf4a1_0a1f,
            0xf4a1_0a2f,
            0xf4a1_0b3f, // VLD4.32: alignment 11 is unallocated
            0xf4af_030d, // Rn = PC
            0xf4e1_f10f, // D31,D32
            0xf4e1_e52f, // D30,D32
            0xf4e1_e20f, // D30,D31,D32
            0xf4e1_c62f, // D28,D30,D32
            0xf4e1_d30f, // D29-D32
            0xf4e1_ab4f, // D26,D28,D30,D32
        ] {
            for encoding in [load_word, load_word & !(1 << 21)] {
                assert_eq!(
                    decode_a32(encoding).unwrap(),
                    A32Inst::Unimplemented(encoding)
                );
                let thumb = 0xf900_0000 | (encoding & 0x00ff_ffff);
                assert_eq!(
                    decode_thumb32(thumb).unwrap(),
                    A32Inst::Unimplemented(thumb)
                );
            }
        }
        // Size 11 is the load-duplicate class, never a 64-bit single-lane store.
        for encoding in [0xf481_0c0f, 0xf481_0d0f, 0xf481_0e0f, 0xf481_0f0f] {
            assert_eq!(
                decode_a32(encoding).unwrap(),
                A32Inst::Unimplemented(encoding)
            );
            let thumb = 0xf900_0000 | (encoding & 0x00ff_ffff);
            assert_eq!(
                decode_thumb32(thumb).unwrap(),
                A32Inst::Unimplemented(thumb)
            );
        }
    }

    #[test]
    fn decodes_a32_duplicate_structure_loads() {
        let cases = [
            (0xf4a0_0c0f, 1, 1, 1, 8, NeonPostIndex::None),
            (0xf4a0_0c2f, 1, 2, 1, 8, NeonPostIndex::None),
            (0xf4a0_0d2f, 2, 2, 2, 8, NeonPostIndex::None),
            (0xf4a0_0e0f, 3, 3, 1, 8, NeonPostIndex::None),
            (0xf4a0_0f2f, 4, 4, 2, 8, NeonPostIndex::None),
        ];

        for (
            encoding,
            structure_count,
            register_count,
            register_stride,
            element_bits,
            post_index,
        ) in cases
        {
            assert_eq!(
                decode_a32(encoding).unwrap(),
                A32Inst::NeonLoadStoreStructures {
                    mode: NeonStructureMode::Duplicate,
                    vd: 0,
                    rn: 0,
                    structure_count,
                    register_count,
                    register_stride,
                    element_bits,
                    alignment_bits: None,
                    post_index,
                }
            );
        }

        assert_eq!(
            decode_a32(0xf4a0_0c4f).unwrap(),
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 1,
                register_stride: 1,
                element_bits: 16,
                alignment_bits: None,
                post_index: NeonPostIndex::None,
            }
        );
        assert_eq!(
            decode_a32(0xf4a0_0c5f).unwrap(), // vld1.16 {d0[]}, [r0:16]
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 1,
                register_stride: 1,
                element_bits: 16,
                alignment_bits: Some(16),
                post_index: NeonPostIndex::None,
            }
        );
        assert_eq!(
            decode_a32(0xf4a0_0fdf).unwrap(), // vld4.32 {d0-d3[]}, [r0:128]
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 4,
                register_count: 4,
                register_stride: 1,
                element_bits: 32,
                alignment_bits: Some(128),
                post_index: NeonPostIndex::None,
            }
        );
        assert_eq!(
            decode_a32(0xf4a0_0e1f).unwrap(),
            A32Inst::Unimplemented(0xf4a0_0e1f)
        );
    }

    #[test]
    fn decodes_neon_narrowing_and_rounding_families() {
        let cases = [
            (
                0xf3b2_0202,
                A32Inst::NeonNarrow {
                    dd: 0,
                    dm: 2,
                    source_bits: 16,
                    mode: NeonNarrowMode::Move,
                    op: NeonNarrowOp::Truncate,
                },
            ),
            (
                0xf3b2_628e,
                A32Inst::NeonNarrow {
                    dd: 6,
                    dm: 14,
                    source_bits: 16,
                    mode: NeonNarrowMode::Move,
                    op: NeonNarrowOp::SaturatingSigned,
                },
            ),
            (
                0xf3b6_82e2,
                A32Inst::NeonNarrow {
                    dd: 8,
                    dm: 18,
                    source_bits: 32,
                    mode: NeonNarrowMode::Move,
                    op: NeonNarrowOp::SaturatingUnsigned,
                },
            ),
            (
                0xf3ba_a266,
                A32Inst::NeonNarrow {
                    dd: 10,
                    dm: 22,
                    source_bits: 64,
                    mode: NeonNarrowMode::Move,
                    op: NeonNarrowOp::SaturatingSignedToUnsigned,
                },
            ),
            (
                0xf28d_c83a,
                A32Inst::NeonNarrow {
                    dd: 12,
                    dm: 26,
                    source_bits: 16,
                    mode: NeonNarrowMode::ShiftRight {
                        amount: 3,
                        rounding: false,
                    },
                    op: NeonNarrowOp::Truncate,
                },
            ),
            (
                0xf294_e87e,
                A32Inst::NeonNarrow {
                    dd: 14,
                    dm: 30,
                    source_bits: 32,
                    mode: NeonNarrowMode::ShiftRight {
                        amount: 12,
                        rounding: true,
                    },
                    op: NeonNarrowOp::Truncate,
                },
            ),
            (
                0xf2cc_0912,
                A32Inst::NeonNarrow {
                    dd: 16,
                    dm: 2,
                    source_bits: 16,
                    mode: NeonNarrowMode::ShiftRight {
                        amount: 4,
                        rounding: false,
                    },
                    op: NeonNarrowOp::SaturatingSigned,
                },
            ),
            (
                0xf3d8_1914,
                A32Inst::NeonNarrow {
                    dd: 17,
                    dm: 4,
                    source_bits: 32,
                    mode: NeonNarrowMode::ShiftRight {
                        amount: 8,
                        rounding: false,
                    },
                    op: NeonNarrowOp::SaturatingUnsigned,
                },
            ),
            (
                0xf3f0_2816,
                A32Inst::NeonNarrow {
                    dd: 18,
                    dm: 6,
                    source_bits: 64,
                    mode: NeonNarrowMode::ShiftRight {
                        amount: 16,
                        rounding: false,
                    },
                    op: NeonNarrowOp::SaturatingSignedToUnsigned,
                },
            ),
            (
                0xf2e1_495a,
                A32Inst::NeonNarrow {
                    dd: 20,
                    dm: 10,
                    source_bits: 64,
                    mode: NeonNarrowMode::ShiftRight {
                        amount: 31,
                        rounding: true,
                    },
                    op: NeonNarrowOp::SaturatingSigned,
                },
            ),
        ];
        for (encoding, expected) in cases {
            assert_eq!(decode_a32(encoding).unwrap(), expected);
        }
    }

    #[test]
    fn decodes_armv8_aes_extension_in_a32_neon_space() {
        for (encoding, dd, dm, op) in [
            (0xf3b0_0302, 0, 2, NeonAesOp::EncryptRound),
            (0xf3b0_4346, 4, 6, NeonAesOp::DecryptRound),
            (0xf3b0_838a, 8, 10, NeonAesOp::MixColumns),
            (0xf3b0_c3ce, 12, 14, NeonAesOp::InverseMixColumns),
        ] {
            assert_eq!(
                decode_a32(encoding).unwrap(),
                A32Inst::NeonAes { dd, dm, op }
            );
        }
    }

    #[test]
    fn decodes_armv8_sha256_extension_and_rejects_invalid_q_forms() {
        for (encoding, expected) in [
            (
                0xf302_0c44,
                A32Inst::NeonSha256Three {
                    dd: 0,
                    dn: 2,
                    dm: 4,
                    op: NeonSha256ThreeOp::HashUpdate1,
                },
            ),
            (
                0xf318_6c4a,
                A32Inst::NeonSha256Three {
                    dd: 6,
                    dn: 8,
                    dm: 10,
                    op: NeonSha256ThreeOp::HashUpdate2,
                },
            ),
            (
                0xf362_0ce4,
                A32Inst::NeonSha256Three {
                    dd: 16,
                    dn: 18,
                    dm: 20,
                    op: NeonSha256ThreeOp::ScheduleUpdate1,
                },
            ),
            (0xf3ba_c3ce, A32Inst::NeonSha256Schedule0 { dd: 12, dm: 14 }),
        ] {
            assert_eq!(decode_a32(encoding).unwrap(), expected);
        }

        for encoding in [0xf302_0c04, 0xf302_1c44, 0xf332_0c44, 0xf3b2_c3ce] {
            assert_eq!(
                decode_a32(encoding).unwrap(),
                A32Inst::Unimplemented(encoding)
            );
        }
    }

    #[test]
    fn decodes_armv8_sha1_extension_and_rejects_invalid_q_forms() {
        for (encoding, expected) in [
            (
                0xf202_0c44,
                A32Inst::NeonSha1Three {
                    dd: 0,
                    dn: 2,
                    dm: 4,
                    op: NeonSha1ThreeOp::Choose,
                },
            ),
            (
                0xf218_6c4a,
                A32Inst::NeonSha1Three {
                    dd: 6,
                    dn: 8,
                    dm: 10,
                    op: NeonSha1ThreeOp::Parity,
                },
            ),
            (
                0xf22e_cc60,
                A32Inst::NeonSha1Three {
                    dd: 12,
                    dn: 14,
                    dm: 16,
                    op: NeonSha1ThreeOp::Majority,
                },
            ),
            (
                0xf274_2ce6,
                A32Inst::NeonSha1Three {
                    dd: 18,
                    dn: 20,
                    dm: 22,
                    op: NeonSha1ThreeOp::ScheduleUpdate0,
                },
            ),
            (
                0xf3fa_83aa,
                A32Inst::NeonSha1Two {
                    dd: 24,
                    dm: 26,
                    op: NeonSha1TwoOp::ScheduleUpdate1,
                },
            ),
            (
                0xf3f9_c2ee,
                A32Inst::NeonSha1Two {
                    dd: 28,
                    dm: 30,
                    op: NeonSha1TwoOp::FixedRotate,
                },
            ),
        ] {
            assert_eq!(decode_a32(encoding).unwrap(), expected);
        }

        for encoding in [0xf202_0c04, 0xf202_1c44, 0xf3f1_c2ee] {
            assert_eq!(
                decode_a32(encoding).unwrap(),
                A32Inst::Unimplemented(encoding)
            );
        }
    }

    #[test]
    fn decodes_movw_and_movt_immediates() {
        assert_eq!(
            decode_a32(0xE300_7152).unwrap(),
            A32Inst::MovWide {
                rd: 7,
                imm16: 0x0152
            }
        );
        assert_eq!(
            decode_a32(0xE34A_7BCD).unwrap(),
            A32Inst::MovTop {
                rd: 7,
                imm16: 0xABCD
            }
        );
    }

    #[test]
    fn test_decode_add_r0_r0_1() {
        let inst = decode_a32(0xE2800001).unwrap();
        assert_eq!(
            inst,
            A32Inst::AddImm {
                rd: 0,
                rn: 0,
                imm: 1,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_sub_imm() {
        let inst = decode_a32(0xE2410003).unwrap();
        assert_eq!(
            inst,
            A32Inst::SubImm {
                rd: 0,
                rn: 1,
                imm: 3,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_add_reg() {
        let inst = decode_a32(0xE0810002).unwrap();
        assert_eq!(
            inst,
            A32Inst::AddReg {
                rd: 0,
                rn: 1,
                rm: 2,
                shift_type: 0,
                shift_imm: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_sub_reg() {
        let inst = decode_a32(0xE0410002).unwrap();
        assert_eq!(
            inst,
            A32Inst::SubReg {
                rd: 0,
                rn: 1,
                rm: 2,
                shift_type: 0,
                shift_imm: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_cmp_imm() {
        let inst = decode_a32(0xE350002A).unwrap();
        assert_eq!(
            inst,
            A32Inst::CmpImm {
                rn: 0,
                imm: 42,
                rotate: 0
            }
        );
    }

    #[test]
    fn decodes_rotated_a32_immediate_once() {
        assert_eq!(
            decode_a32(0xE28C_CA62).unwrap(),
            A32Inst::AddImm {
                rd: 12,
                rn: 12,
                imm: 0x62,
                rotate: 10,
                s: false,
            }
        );
    }

    #[test]
    fn test_decode_b_forward() {
        let inst = decode_a32(0xEA000002).unwrap();
        assert_eq!(inst, A32Inst::B { imm24: 2 });
    }

    #[test]
    fn test_decode_bl() {
        let inst = decode_a32(0xEB000001).unwrap();
        assert_eq!(inst, A32Inst::Bl { imm24: 1 });
    }

    #[test]
    fn test_decode_bx_lr() {
        let inst = decode_a32(0xE12FFF1E).unwrap();
        assert_eq!(inst, A32Inst::Bx { rm: 14 });
    }

    #[test]
    fn test_decode_swi() {
        let inst = decode_a32(0xEF000000).unwrap();
        assert_eq!(inst, A32Inst::Swi { imm24: 0 });
    }

    #[test]
    fn test_decode_ldr_imm() {
        let inst = decode_a32(0xE5910004).unwrap();
        assert_eq!(
            inst,
            A32Inst::LdrImm {
                rt: 0,
                rn: 1,
                imm12: 4,
                p: true,
                u: true,
                w: false
            }
        );
    }

    #[test]
    fn test_decode_str_imm() {
        let inst = decode_a32(0xE58D0008).unwrap();
        assert_eq!(
            inst,
            A32Inst::StrImm {
                rt: 0,
                rn: 13,
                imm12: 8,
                p: true,
                u: true,
                w: false
            }
        );
    }

    #[test]
    fn test_decode_nop() {
        let inst = decode_a32(0xE1A00000).unwrap();
        assert_eq!(
            inst,
            A32Inst::MovReg {
                rd: 0,
                rm: 0,
                shift_type: 0,
                shift_imm: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_mul() {
        let inst = decode_a32(0xE0000291).unwrap();
        assert_eq!(
            inst,
            A32Inst::Mul {
                rd: 0,
                rm: 1,
                rs: 2,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_mla() {
        let inst = decode_a32(0xE0203291).unwrap();
        assert_eq!(
            inst,
            A32Inst::Mla {
                rd: 0,
                rm: 1,
                rs: 2,
                rn: 3,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_ldmia() {
        let inst = decode_a32(0xE8900006).unwrap();
        assert_eq!(
            inst,
            A32Inst::Ldm {
                rn: 0,
                register_list: 0x0006,
                p: false,
                u: true,
                s: false,
                w: false
            }
        );
    }

    #[test]
    fn test_decode_stmdb() {
        let inst = decode_a32(0xE92D4030).unwrap();
        assert_eq!(
            inst,
            A32Inst::Stm {
                rn: 13,
                register_list: 0x4030,
                p: true,
                u: false,
                s: false,
                w: true
            }
        );
    }

    #[test]
    fn test_decode_mrs() {
        let inst = decode_a32(0xE10F0000).unwrap();
        assert_eq!(inst, A32Inst::Mrs { rd: 0, r: false });
    }

    #[test]
    fn test_decode_orr_imm() {
        let inst = decode_a32(0xE38000FF).unwrap();
        assert_eq!(
            inst,
            A32Inst::OrrImm {
                rd: 0,
                rn: 0,
                imm: 0xFF,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_decode_and_imm() {
        let inst = decode_a32(0xE20000FF).unwrap();
        assert_eq!(
            inst,
            A32Inst::AndImm {
                rd: 0,
                rn: 0,
                imm: 0xFF,
                rotate: 0,
                s: false
            }
        );
    }
}
