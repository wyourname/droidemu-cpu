mod branch;
mod dp_imm;
mod dp_reg;
mod load_store;
pub mod simd_fp;

use super::a64_inst::A64Inst;
use crate::error::Result;

/// Decode a single AArch64 instruction.
///
/// Uses the standard A64 encoding groups based on bits `[28:25]`.
pub fn decode_a64(inst: u32) -> Result<A64Inst> {
    // Top-level classification based on bits [28:25]
    let op0 = (inst >> 25) & 0xF;

    match op0 {
        // Data processing (immediate)
        0b1000 | 0b1001 => dp_imm::decode(inst),
        // Branches, exception, system
        0b1010 | 0b1011 => branch::decode(inst),
        // Loads and stores (x100 and x110)
        0b0100 | 0b0110 | 0b1100 | 0b1110 => load_store::decode(inst),
        // Data processing (register) (x101)
        0b0101 | 0b1101 => dp_reg::decode(inst),
        // Data processing (floating point / SIMD) (x111)
        0b0111 | 0b1111 => simd_fp::decode(inst),
        _ => Ok(A64Inst::Unimplemented(inst)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{A64NarrowMode, A64NarrowOp};
    use crate::ir::Width;
    use crate::ir::transfer::{Addressing, Size, Transfer, TransferOp};

    #[test]
    fn test_decode_movz_x0_42() {
        let inst = decode_a64(0xD2800540).unwrap();
        assert_eq!(
            inst,
            A64Inst::Movz {
                rd: 0,
                imm16: 42,
                shift: 0
            }
        );
    }

    #[test]
    fn test_decode_add_imm_x0_x0_1() {
        let inst = decode_a64(0x91000400).unwrap();
        assert_eq!(
            inst,
            A64Inst::AddImm {
                rd: 0,
                rn: 0,
                imm12: 1,
                shift: false,
                is_64: true,
            }
        );
    }

    #[test]
    fn test_decode_brk_0() {
        let inst = decode_a64(0xD4200000).unwrap();
        assert_eq!(inst, A64Inst::Brk { imm16: 0 });
    }

    #[test]
    fn test_decode_sub_imm() {
        let inst = decode_a64(0xD1000C41).unwrap();
        assert_eq!(
            inst,
            A64Inst::SubImm {
                rd: 1,
                rn: 2,
                imm12: 3,
                shift: false,
                is_64: true,
            }
        );
    }

    #[test]
    fn test_decode_movk() {
        let inst = decode_a64(0xF2A24680).unwrap();
        assert_eq!(
            inst,
            A64Inst::Movk {
                rd: 0,
                imm16: 0x1234,
                shift: 16,
                is_64: true,
            }
        );
    }

    #[test]
    fn decodes_advanced_simd_three_same_by_architectural_class() {
        assert_eq!(
            decode_a64(0x6E21_1C02).unwrap(),
            A64Inst::SimdEor {
                rd: 2,
                rn: 0,
                rm: 1,
                q: 1,
            }
        );
        assert_eq!(
            decode_a64(0x4EE1_1C02).unwrap(),
            A64Inst::SimdOrn {
                rd: 2,
                rn: 0,
                rm: 1,
                q: 1,
            }
        );
        assert_eq!(
            decode_a64(0x4EA1_8403).unwrap(),
            A64Inst::SimdAdd {
                rd: 3,
                rn: 0,
                rm: 1,
                q: 1,
                size: 2,
            }
        );
        assert_eq!(
            decode_a64(0x4EA1_D403).unwrap(),
            A64Inst::SimdFsub {
                rd: 3,
                rn: 0,
                rm: 1,
                q: 1,
                size: 0,
            }
        );
    }

    #[test]
    fn decodes_advanced_simd_ext_and_two_register_misc_classes() {
        assert_eq!(
            decode_a64(0x6E01_4005).unwrap(),
            A64Inst::SimdExt {
                rd: 5,
                rn: 0,
                rm: 1,
                q: 1,
                imm4: 8,
            }
        );
        assert_eq!(
            decode_a64(0x4E20_0804).unwrap(),
            A64Inst::SimdRev {
                rd: 4,
                rn: 0,
                q: 1,
                size: 0,
                opc: 3,
            }
        );
        assert_eq!(
            decode_a64(0x4E01_7803).unwrap(),
            A64Inst::SimdZip {
                rd: 3,
                rn: 0,
                rm: 1,
                q: 1,
                size: 0,
                part: 2,
            }
        );
        assert_eq!(
            decode_a64(0x4E01_1804).unwrap(),
            A64Inst::SimdUzp {
                rd: 4,
                rn: 0,
                rm: 1,
                q: 1,
                size: 0,
                part: 1,
            }
        );
    }

    #[test]
    fn decodes_sha256_from_dedicated_crypto_classes() {
        assert_eq!(
            decode_a64(0x5e02_4020).unwrap(),
            A64Inst::Sha256H {
                rd: 0,
                rn: 1,
                rm: 2,
            }
        );
        assert_eq!(
            decode_a64(0x5e05_5083).unwrap(),
            A64Inst::Sha256H2 {
                rd: 3,
                rn: 4,
                rm: 5,
            }
        );
        assert_eq!(
            decode_a64(0x5e28_28e6).unwrap(),
            A64Inst::Sha256Su0 { rd: 6, rn: 7 }
        );
        assert_eq!(
            decode_a64(0x5e0a_6128).unwrap(),
            A64Inst::Sha256Su1 {
                rd: 8,
                rn: 9,
                rm: 10,
            }
        );
    }

    #[test]
    fn decodes_sha1_from_dedicated_crypto_classes() {
        assert_eq!(
            decode_a64(0x5e02_0020).unwrap(),
            A64Inst::Sha1C {
                rd: 0,
                rn: 1,
                rm: 2,
            }
        );
        assert_eq!(
            decode_a64(0x5e05_1083).unwrap(),
            A64Inst::Sha1P {
                rd: 3,
                rn: 4,
                rm: 5,
            }
        );
        assert_eq!(
            decode_a64(0x5e08_20e6).unwrap(),
            A64Inst::Sha1M {
                rd: 6,
                rn: 7,
                rm: 8,
            }
        );
        assert_eq!(
            decode_a64(0x5e0b_3149).unwrap(),
            A64Inst::Sha1Su0 {
                rd: 9,
                rn: 10,
                rm: 11,
            }
        );
        assert_eq!(
            decode_a64(0x5e28_19ac).unwrap(),
            A64Inst::Sha1Su1 { rd: 12, rn: 13 }
        );
        assert_eq!(
            decode_a64(0x5e28_09ee).unwrap(),
            A64Inst::Sha1H { rd: 14, rn: 15 }
        );
    }

    #[test]
    fn decodes_aes_from_dedicated_two_register_crypto_classes() {
        assert_eq!(
            decode_a64(0x4e28_4820).unwrap(),
            A64Inst::AesEncrypt { rd: 0, rn: 1 }
        );
        assert_eq!(
            decode_a64(0x4e28_5862).unwrap(),
            A64Inst::AesDecrypt { rd: 2, rn: 3 }
        );
        assert_eq!(
            decode_a64(0x4e28_68a4).unwrap(),
            A64Inst::AesMixColumns { rd: 4, rn: 5 }
        );
        assert_eq!(
            decode_a64(0x4e28_78e6).unwrap(),
            A64Inst::AesInverseMixColumns { rd: 6, rn: 7 }
        );
    }

    #[test]
    fn decodes_all_a64_narrowing_move_families() {
        let cases = [
            (
                0x0e21_2820,
                A64Inst::SimdNarrow {
                    rd: 0,
                    rn: 1,
                    q: 0,
                    source_bits: 16,
                    op: A64NarrowOp::Truncate,
                    mode: A64NarrowMode::Move,
                },
            ),
            (
                0x4e21_2820,
                A64Inst::SimdNarrow {
                    rd: 0,
                    rn: 1,
                    q: 1,
                    source_bits: 16,
                    op: A64NarrowOp::Truncate,
                    mode: A64NarrowMode::Move,
                },
            ),
            (
                0x0e21_4862,
                A64Inst::SimdNarrow {
                    rd: 2,
                    rn: 3,
                    q: 0,
                    source_bits: 16,
                    op: A64NarrowOp::SaturateSigned,
                    mode: A64NarrowMode::Move,
                },
            ),
            (
                0x2e61_48a4,
                A64Inst::SimdNarrow {
                    rd: 4,
                    rn: 5,
                    q: 0,
                    source_bits: 32,
                    op: A64NarrowOp::SaturateUnsigned,
                    mode: A64NarrowMode::Move,
                },
            ),
            (
                0x6ea1_28e6,
                A64Inst::SimdNarrow {
                    rd: 6,
                    rn: 7,
                    q: 1,
                    source_bits: 64,
                    op: A64NarrowOp::SaturateSignedToUnsigned,
                    mode: A64NarrowMode::Move,
                },
            ),
        ];

        for (encoding, expected) in cases {
            assert_eq!(decode_a64(encoding).unwrap(), expected);
        }
        assert_eq!(
            decode_a64(0x0ee1_2820).unwrap(),
            A64Inst::Unimplemented(0x0ee1_2820)
        );
    }

    #[test]
    fn decodes_all_a64_shift_right_narrowing_families() {
        let cases = [
            (0x0f0d_8528, 8, 9, 0, 16, A64NarrowOp::Truncate, 3, false),
            (0x4f0d_8528, 8, 9, 1, 16, A64NarrowOp::Truncate, 3, false),
            (0x0f14_8d6a, 10, 11, 0, 32, A64NarrowOp::Truncate, 12, true),
            (
                0x0f0c_95ac,
                12,
                13,
                0,
                16,
                A64NarrowOp::SaturateSigned,
                4,
                false,
            ),
            (
                0x4f0c_9dac,
                12,
                13,
                1,
                16,
                A64NarrowOp::SaturateSigned,
                4,
                true,
            ),
            (
                0x2f18_95ee,
                14,
                15,
                0,
                32,
                A64NarrowOp::SaturateUnsigned,
                8,
                false,
            ),
            (
                0x6f18_9dee,
                14,
                15,
                1,
                32,
                A64NarrowOp::SaturateUnsigned,
                8,
                true,
            ),
            (
                0x2f30_8630,
                16,
                17,
                0,
                64,
                A64NarrowOp::SaturateSignedToUnsigned,
                16,
                false,
            ),
            (
                0x6f30_8e30,
                16,
                17,
                1,
                64,
                A64NarrowOp::SaturateSignedToUnsigned,
                16,
                true,
            ),
        ];

        for (encoding, rd, rn, q, source_bits, op, amount, rounding) in cases {
            assert_eq!(
                decode_a64(encoding).unwrap(),
                A64Inst::SimdNarrow {
                    rd,
                    rn,
                    q,
                    source_bits,
                    op,
                    mode: A64NarrowMode::ShiftRight { amount, rounding },
                }
            );
        }
        assert_eq!(
            decode_a64(0x0f00_8400).unwrap(),
            A64Inst::Unimplemented(0x0f00_8400)
        );
    }

    #[test]
    fn decodes_q_load_store_offsets_in_bytes() {
        assert_eq!(
            decode_a64(0x3D80_0442).unwrap(),
            A64Inst::StrFpImm {
                rt: 2,
                rn: 2,
                imm12: 16,
                size: 16,
            }
        );
        assert_eq!(
            decode_a64(0x3DC0_0D07).unwrap(),
            A64Inst::LdrFpImm {
                rt: 7,
                rn: 8,
                imm12: 48,
                size: 16,
            }
        );
        assert_eq!(
            decode_a64(0x3CA3_7842).unwrap(),
            A64Inst::StrFpReg {
                rt: 2,
                rn: 2,
                rm: 3,
                extend: 3,
                amount: 4,
                size: 16,
            }
        );
    }

    #[test]
    fn test_decode_movn() {
        let inst = decode_a64(0x92800000).unwrap();
        assert_eq!(
            inst,
            A64Inst::Movn {
                rd: 0,
                imm16: 0,
                shift: 0,
                is_64: true,
            }
        );
    }

    #[test]
    fn test_decode_b_forward() {
        let inst = decode_a64(0x14000002).unwrap();
        assert_eq!(inst, A64Inst::B { imm26: 2 });
    }

    #[test]
    fn test_decode_bl() {
        let inst = decode_a64(0x94000001).unwrap();
        assert_eq!(inst, A64Inst::Bl { imm26: 1 });
    }

    #[test]
    fn test_decode_ret() {
        let inst = decode_a64(0xD65F03C0).unwrap();
        assert_eq!(inst, A64Inst::Ret { rn: 30 });
    }

    #[test]
    fn test_decode_svc() {
        let inst = decode_a64(0xD4000001).unwrap();
        assert_eq!(inst, A64Inst::Svc { imm16: 0 });
    }

    #[test]
    fn test_decode_nop() {
        let inst = decode_a64(0xD503201F).unwrap();
        assert_eq!(inst, A64Inst::Nop);
    }

    #[test]
    fn test_decode_ldr_imm() {
        let inst = decode_a64(0xF9400420).unwrap();
        assert_eq!(
            inst,
            A64Inst::Transfer(Transfer {
                op: TransferOp::Load,
                size: Size::Double,
                rt: 0,
                rt2: None,
                rn: 1,
                offset: 8,
                addressing: Addressing::Offset,
            })
        );
    }

    #[test]
    fn decodes_32bit_bitfield_and_halfword_exclusive_classes() {
        assert_eq!(
            decode_a64(0x5300_3C23).unwrap(),
            A64Inst::Ubfm {
                rd: 3,
                rn: 1,
                immr: 0,
                imms: 15,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x485F_FC04).unwrap(),
            A64Inst::Ldaxr {
                rt: 4,
                rn: 0,
                size: 2,
            }
        );
    }

    #[test]
    fn decodes_acquire_loads_and_release_stores() {
        assert_eq!(
            decode_a64(0xc8df_fc13).unwrap(),
            A64Inst::Ldar {
                rt: 19,
                rn: 0,
                size: 8,
            }
        );
        assert_eq!(
            decode_a64(0x489f_fc13).unwrap(),
            A64Inst::Stlr {
                rt: 19,
                rn: 0,
                size: 2,
            }
        );
    }

    #[test]
    fn test_decode_str_imm() {
        let inst = decode_a64(0xF90007E0).unwrap();
        assert_eq!(
            inst,
            A64Inst::Transfer(Transfer {
                op: TransferOp::Store,
                size: Size::Double,
                rt: 0,
                rt2: None,
                rn: 31,
                offset: 8,
                addressing: Addressing::Offset,
            })
        );
    }

    #[test]
    fn test_decode_ldxr_uses_byte_size() {
        let inst = decode_a64(0xC85F7C20).unwrap();
        assert_eq!(
            inst,
            A64Inst::Ldxr {
                rt: 0,
                rn: 1,
                size: 8
            }
        );
    }

    #[test]
    fn test_decode_lse_ldadd_uses_byte_size() {
        let inst = decode_a64(0xF8210040).unwrap();
        assert_eq!(
            inst,
            A64Inst::AtomicOp {
                op: 1,
                rs: 1,
                rt: 0,
                rn: 2,
                size: 8,
                aq: false,
                rl: false,
            }
        );
    }

    #[test]
    fn decodes_register_offset_loads_without_confusing_them_with_lse_atomics() {
        assert_eq!(
            decode_a64(0xF873_6A80).unwrap(),
            A64Inst::LdrReg {
                rt: 0,
                rn: 20,
                rm: 19,
                extend: 0b011,
                amount: 0,
                size: 8,
            }
        );

        assert_eq!(
            decode_a64(0xF873_7A80).unwrap(),
            A64Inst::LdrReg {
                rt: 0,
                rn: 20,
                rm: 19,
                extend: 0b011,
                amount: 3,
                size: 8,
            }
        );
    }

    #[test]
    fn decodes_indexed_scalar_transfer_sizes_and_sign_extension() {
        use Addressing::{Offset, Post, Pre};
        use TransferOp::{Load, LoadSigned, Store};

        for (word, op, size, offset, addressing) in [
            (0xf97f_fc41, Load, Size::Double, 32760, Offset),
            (0x39c0_0041, LoadSigned(Width::W32), Size::Byte, 0, Offset),
            (0x78df_c041, LoadSigned(Width::W32), Size::Half, -4, Offset),
            (0x38D0_0C41, LoadSigned(Width::W32), Size::Byte, -256, Pre),
            (0x388F_F441, LoadSigned(Width::W64), Size::Byte, 255, Post),
            (0x78DF_E441, LoadSigned(Width::W32), Size::Half, -2, Post),
            (0xB880_4C41, LoadSigned(Width::W64), Size::Word, 4, Pre),
            (0x3800_1441, Store, Size::Byte, 1, Post),
            (0xF85F_8441, Load, Size::Double, -8, Post),
        ] {
            assert_eq!(
                decode_a64(word).unwrap(),
                A64Inst::Transfer(Transfer {
                    op,
                    size,
                    rt: 1,
                    rt2: None,
                    rn: 2,
                    offset,
                    addressing,
                })
            );
        }
    }

    #[test]
    fn decodes_integer_pair_transfers_with_byte_offsets() {
        use Addressing::{Offset, Post, Pre};
        use TransferOp::{Load, LoadSigned, Store};

        for (word, op, size, offset, addressing) in [
            (0x69E0_0FE1, LoadSigned(Width::W64), Size::Word, -256, Pre),
            (0x28DF_8FE1, Load, Size::Word, 252, Post),
            (0xA920_0FE1, Store, Size::Double, -512, Offset),
            (0x2801_0FE1, Store, Size::Word, 8, Offset),
        ] {
            assert_eq!(
                decode_a64(word).unwrap(),
                A64Inst::Transfer(Transfer {
                    op,
                    size,
                    rt: 1,
                    rt2: Some(3),
                    rn: 31,
                    offset,
                    addressing,
                })
            );
        }
    }

    #[test]
    fn test_decode_stur_uses_signed_unscaled_offset() {
        let inst = decode_a64(0xF81A83A8).unwrap();
        assert_eq!(
            inst,
            A64Inst::Transfer(Transfer {
                op: TransferOp::Store,
                size: Size::Double,
                rt: 8,
                rt2: None,
                rn: 29,
                offset: -88,
                addressing: Addressing::Offset,
            })
        );
    }

    #[test]
    fn test_decode_ldur_and_ldursw_unscaled() {
        let ldur = decode_a64(0xF85A83AA).unwrap();
        assert_eq!(
            ldur,
            A64Inst::Transfer(Transfer {
                op: TransferOp::Load,
                size: Size::Double,
                rt: 10,
                rt2: None,
                rn: 29,
                offset: -88,
                addressing: Addressing::Offset,
            })
        );

        let ldursw = decode_a64(0xB880C083).unwrap();
        assert_eq!(
            ldursw,
            A64Inst::Transfer(Transfer {
                op: TransferOp::LoadSigned(Width::W64),
                size: Size::Word,
                rt: 3,
                rt2: None,
                rn: 4,
                offset: 12,
                addressing: Addressing::Offset,
            })
        );
    }

    #[test]
    fn test_decode_bic_logical_shifted_register() {
        let inst = decode_a64(0x8A2800E5).unwrap();
        assert_eq!(
            inst,
            A64Inst::LogicalReg {
                op: crate::ir::LogicalOp::Bic,
                width: Width::W64,
                rd: 5,
                rn: 7,
                rm: 8,
                shift: 0,
                amount: 0
            }
        );
    }

    #[test]
    fn test_decode_udiv_two_source_register() {
        let inst = decode_a64(0x9AC20820).unwrap();
        assert_eq!(
            inst,
            A64Inst::Udiv {
                rd: 0,
                rn: 1,
                rm: 2,
                is_64: true,
            }
        );
    }

    #[test]
    fn test_decode_ccmp_immediate() {
        let inst = decode_a64(0xFA4008A0).unwrap();
        assert_eq!(
            inst,
            A64Inst::CcmpImm {
                rn: 5,
                imm5: 0,
                nzcv: 0,
                cond: 0,
                sf: true
            }
        );
    }

    #[test]
    fn test_decode_ccmp_register() {
        let inst = decode_a64(0xFA4620A4).unwrap();
        assert_eq!(
            inst,
            A64Inst::CcmpReg {
                rn: 5,
                rm: 6,
                nzcv: 4,
                cond: 2,
                sf: true
            }
        );
    }

    #[test]
    fn test_decode_clz_one_source_register() {
        let inst = decode_a64(0xDAC010CC).unwrap();
        assert_eq!(
            inst,
            A64Inst::Clz {
                rd: 12,
                rn: 6,
                sf: true
            }
        );
    }

    #[test]
    fn test_decode_scalar_fp_data_processing() {
        assert_eq!(
            decode_a64(0x1e60_4128).unwrap(),
            A64Inst::FmovReg {
                rd: 8,
                rn: 9,
                is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e20_c0a4).unwrap(),
            A64Inst::Fabs {
                rd: 4,
                rn: 5,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e21_40a4).unwrap(),
            A64Inst::Fneg {
                rd: 4,
                rn: 5,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e21_c0a4).unwrap(),
            A64Inst::Fsqrt {
                rd: 4,
                rn: 5,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e64_40a4).unwrap(),
            A64Inst::Frintn {
                rd: 4,
                rn: 5,
                is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e61_2010).unwrap(),
            A64Inst::Fcmpe {
                rn: 0,
                rm: 1,
                is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e60_2008).unwrap(),
            A64Inst::FcmpImm {
                rn: 0,
                is_64: true,
                signaling: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e2e_3000).unwrap(),
            A64Inst::FmovImm {
                rd: 0,
                imm8: 0x71,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e20_2038).unwrap(),
            A64Inst::FcmpImm {
                rn: 1,
                is_64: false,
                signaling: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e26_1425).unwrap(),
            A64Inst::Fccmp {
                rn: 1,
                rm: 6,
                nzcv: 5,
                cond: 1,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e61_141a).unwrap(),
            A64Inst::Fccmpe {
                rn: 0,
                rm: 1,
                nzcv: 10,
                cond: 1,
                is_64: true,
            }
        );
    }

    #[test]
    fn scalar_fp_conversions_decode_integer_width_independently() {
        assert_eq!(
            decode_a64(0x1e38_0020).unwrap(),
            A64Inst::Fcvtzs {
                rd: 0,
                rn: 1,
                int_width: Width::W32,
                fp_is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x9e79_0020).unwrap(),
            A64Inst::Fcvtzu {
                rd: 0,
                rn: 1,
                int_width: Width::W64,
                fp_is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x9e62_0020).unwrap(),
            A64Inst::Scvtf {
                rd: 0,
                rn: 1,
                int_width: Width::W64,
                fp_is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x9e63_0020).unwrap(),
            A64Inst::Ucvtf {
                rd: 0,
                rn: 1,
                int_width: Width::W64,
                fp_is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x9e38_0020).unwrap(),
            A64Inst::Fcvtzs {
                rd: 0,
                rn: 1,
                int_width: Width::W64,
                fp_is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e78_0020).unwrap(),
            A64Inst::Fcvtzs {
                rd: 0,
                rn: 1,
                int_width: Width::W32,
                fp_is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e22_c0a4).unwrap(),
            A64Inst::Fcvt {
                rd: 4,
                rn: 5,
                src_is_64: false,
                dst_is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e62_40a4).unwrap(),
            A64Inst::Fcvt {
                rd: 4,
                rn: 5,
                src_is_64: true,
                dst_is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x9e24_0020).unwrap(),
            A64Inst::Fcvtas {
                rd: 0,
                rn: 1,
                int_width: Width::W64,
                fp_is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e65_0020).unwrap(),
            A64Inst::Fcvtau {
                rd: 0,
                rn: 1,
                int_width: Width::W32,
                fp_is_64: true,
            }
        );
    }

    #[test]
    fn scalar_fp_register_fields_do_not_alias_gp_moves() {
        assert_eq!(
            decode_a64(0x1e61_2802).unwrap(),
            A64Inst::Fadd {
                rd: 2,
                rn: 0,
                rm: 1,
                is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e24_3865).unwrap(),
            A64Inst::Fsub {
                rd: 5,
                rn: 3,
                rm: 4,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e24_08a6).unwrap(),
            A64Inst::Fmul {
                rd: 6,
                rn: 5,
                rm: 4,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e24_18c7).unwrap(),
            A64Inst::Fdiv {
                rd: 7,
                rn: 6,
                rm: 4,
                is_64: false,
            }
        );
        assert_eq!(
            decode_a64(0x1e63_1c47).unwrap(),
            A64Inst::Fcsel {
                rd: 7,
                rn: 2,
                rm: 3,
                cond: 1,
                is_64: true,
            }
        );
        assert_eq!(
            decode_a64(0x1e26_ac85).unwrap(),
            A64Inst::Fcsel {
                rd: 5,
                rn: 4,
                rm: 6,
                cond: 10,
                is_64: false,
            }
        );
        for rm in 0..32u8 {
            let word = 0x1e20_2820 | (u32::from(rm) << 16);
            assert_eq!(
                decode_a64(word).unwrap(),
                A64Inst::Fadd {
                    rd: 0,
                    rn: 1,
                    rm,
                    is_64: false
                }
            );
        }
        for rd in 0..32u8 {
            assert_eq!(
                decode_a64(0x1e26_ac80 | u32::from(rd)).unwrap(),
                A64Inst::Fcsel {
                    rd,
                    rn: 4,
                    rm: 6,
                    cond: 10,
                    is_64: false
                }
            );
        }
        assert_eq!(
            decode_a64(0x1e22_6820).unwrap(),
            A64Inst::Fmaxnm {
                rd: 0,
                rn: 1,
                rm: 2,
                is_64: false
            }
        );
        assert_eq!(
            decode_a64(0x1e62_7820).unwrap(),
            A64Inst::Fminnm {
                rd: 0,
                rn: 1,
                rm: 2,
                is_64: true
            }
        );
    }

    #[test]
    fn unsupported_scalar_fp_never_falls_through_to_simd() {
        for word in [
            0x1eee_1000, // fmov h0, #1.0
            0x1ee2_2820, // fadd h0, h1, h2
            0x1fc2_0c20, // fmadd h0, h1, h2, h3
            0x1ee1_2000, // fcmp h0, h1
            0x1ee2_1c20, // fcsel h0, h1, h2, ne
            0x1ee1_1405, // fccmp h0, h1, #5, ne
            0x1e23_c020, // fcvt h0, s1
            0x1ee2_4020, // fcvt s0, h1
            0x1ef8_0020, // fcvtzs w0, h1
            0x1ee6_0020, // fmov w0, h1
            0x9eae_0020, // fmov x0, v1.d[1]
            0x1e02_c020, // scvtf s0, w1, #16 (fixed point)
            0x1ea2_2820, // reserved type=10
            0x1e2e_3020, // FMOV immediate with nonzero bits 9:5
            0x1e21_2008, // FCMP zero with nonzero Rm
            0x1e21_2001, // FCMP with nonzero bits 2:0
            0x1e2e_0020, // FMOV with nonzero rmode
            0x9e26_0020, // mismatched X and S registers
            0x1e22_4020, // FCVT S to S
            0x1e62_c020, // FCVT D to D
        ] {
            assert_eq!(
                decode_a64(word).unwrap(),
                A64Inst::Unimplemented(word),
                "{word:#010x}"
            );
        }
    }

    #[test]
    fn test_decode_fmov_single_from_gp() {
        let inst = decode_a64(0x1E270048).unwrap();
        assert_eq!(
            inst,
            A64Inst::FmovFromGp {
                rd: 8,
                rn: 2,
                is_64: false
            }
        );
    }

    #[test]
    fn test_decode_fmov_single_to_gp() {
        let inst = decode_a64(0x1E260102).unwrap();
        assert_eq!(
            inst,
            A64Inst::FmovToGp {
                rd: 2,
                rn: 8,
                is_64: false
            }
        );
    }

    #[test]
    fn test_decode_rev_32bit_one_source_register() {
        let inst = decode_a64(0x5AC00820).unwrap();
        assert_eq!(
            inst,
            A64Inst::Rev32 {
                rd: 0,
                rn: 1,
                sf: false
            }
        );
    }

    #[test]
    fn test_decode_mrs_tpidr_el0_uses_full_op0() {
        let inst = decode_a64(0xD53BD05A).unwrap();
        assert_eq!(
            inst,
            A64Inst::Mrs {
                rt: 26,
                o0: 3,
                op1: 3,
                crn: 13,
                crm: 0,
                op2: 2
            }
        );
    }

    #[test]
    fn test_decode_ldp_q_signed_offset() {
        let inst = decode_a64(0xAD410520).unwrap();
        assert_eq!(
            inst,
            A64Inst::LdpFp {
                rt: 0,
                rt2: 1,
                rn: 9,
                simm7: 2,
                size: 16
            }
        );
    }

    #[test]
    fn test_decode_cbz() {
        let inst = decode_a64(0xB4000040).unwrap();
        assert_eq!(
            inst,
            A64Inst::Cbz {
                rt: 0,
                imm19: 2,
                is_64: true
            }
        );
    }

    #[test]
    fn test_decode_add_reg() {
        let inst = decode_a64(0x8B020020).unwrap();
        assert_eq!(
            inst,
            A64Inst::AddReg {
                rd: 0,
                rn: 1,
                rm: 2,
                shift: 0,
                amount: 0,
                is_64: true,
            }
        );
    }

    #[test]
    fn test_decode_sub_reg() {
        let inst = decode_a64(0xCB020020).unwrap();
        assert_eq!(
            inst,
            A64Inst::SubReg {
                rd: 0,
                rn: 1,
                rm: 2,
                shift: 0,
                amount: 0,
                is_64: true,
            }
        );
    }

    #[test]
    fn decodes_add_extended_register_with_signed_word_source() {
        assert_eq!(
            decode_a64(0x8B3E_C009).unwrap(),
            A64Inst::AddExt {
                rd: 9,
                rn: 0,
                rm: 30,
                extend: 0b110,
                amount: 0,
                is_64: true,
            }
        );
    }

    #[test]
    fn decodes_cmn_word_alias_as_32bit_adds() {
        assert_eq!(
            decode_a64(0x3100_1FDF).unwrap(),
            A64Inst::AddsImm {
                rd: 31,
                rn: 30,
                imm12: 7,
                shift: false,
                is_64: false,
            }
        );
    }

    #[test]
    fn decodes_cmp_word_extended_alias() {
        assert_eq!(
            decode_a64(0x6B25_201F).unwrap(),
            A64Inst::SubsExt {
                rd: 31,
                rn: 0,
                rm: 5,
                extend: 0b001,
                amount: 0,
                is_64: false,
            }
        );
    }
}
