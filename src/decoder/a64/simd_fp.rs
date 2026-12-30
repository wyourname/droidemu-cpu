use super::super::a64_inst::{A64Inst, A64NarrowMode, A64NarrowOp};
use crate::error::Result;
use crate::ir::Width;

/// In the SIMD/FP groups, bits 30 and 28 distinguish scalar FP from AdvSIMD.
/// An unsupported scalar encoding must never be retried as a vector operation.
pub fn decode(inst: u32) -> Result<A64Inst> {
    if inst & 0x5000_0000 == 0x1000_0000 {
        return Ok(decode_fp_data_proc(inst));
    }
    decode_simd(inst)
}

fn decode_fp_data_proc(inst: u32) -> A64Inst {
    // Only S and D are represented. In particular, type=11 is H, not S.
    let is_64 = match (inst >> 22) & 3 {
        0 => false,
        1 => true,
        _ => return A64Inst::Unimplemented(inst),
    };
    let rd = (inst & 31) as u8;
    let rn = ((inst >> 5) & 31) as u8;
    let rm = ((inst >> 16) & 31) as u8;

    if inst >> 24 == 0x1f {
        let ra = ((inst >> 10) & 31) as u8;
        return match (inst & (1 << 21) != 0, inst & (1 << 15) != 0) {
            (false, false) => A64Inst::Fmadd {
                rd,
                rn,
                rm,
                ra,
                is_64,
            },
            (false, true) => A64Inst::Fmsub {
                rd,
                rn,
                rm,
                ra,
                is_64,
            },
            (true, false) => A64Inst::Fnmadd {
                rd,
                rn,
                rm,
                ra,
                is_64,
            },
            (true, true) => A64Inst::Fnmsub {
                rd,
                rn,
                rm,
                ra,
                is_64,
            },
        };
    }

    // Only the integer conversion/move class permits sf=1. Bits 20:16
    // encode rmode:opcode here; in other classes they can be any Rm.
    if inst & 0x7F20_FC00 == 0x1E20_0000 {
        let int_width = if inst >> 31 == 0 {
            Width::W32
        } else {
            Width::W64
        };
        let fp_is_64 = is_64;
        let same_width = (int_width == Width::W64) == fp_is_64;
        return match (inst >> 16) & 31 {
            0b00_000 => A64Inst::Fcvtns {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b00_001 => A64Inst::Fcvtnu {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b00_010 => A64Inst::Scvtf {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b00_011 => A64Inst::Ucvtf {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b00_100 => A64Inst::Fcvtas {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b00_101 => A64Inst::Fcvtau {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b00_110 if same_width => A64Inst::FmovToGp { rd, rn, is_64 },
            0b00_111 if same_width => A64Inst::FmovFromGp { rd, rn, is_64 },
            0b01_000 => A64Inst::Fcvtps {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b01_001 => A64Inst::Fcvtpu {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b10_000 => A64Inst::Fcvtms {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b10_001 => A64Inst::Fcvtmu {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b11_000 => A64Inst::Fcvtzs {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            0b11_001 => A64Inst::Fcvtzu {
                rd,
                rn,
                int_width,
                fp_is_64,
            },
            _ => A64Inst::Unimplemented(inst),
        };
    }

    if inst & 0xFF20_0000 != 0x1E20_0000 {
        return A64Inst::Unimplemented(inst);
    }

    let cond = ((inst >> 12) & 15) as u8;
    let signaling = inst & 16 != 0;
    match (inst >> 10) & 3 {
        0b11 if inst & 0xFF20_0C00 == 0x1E20_0C00 => A64Inst::Fcsel {
            rd,
            rn,
            rm,
            cond,
            is_64,
        },
        0b01 if inst & 0xFF20_0C00 == 0x1E20_0400 => {
            let nzcv = (inst & 15) as u8;
            if signaling {
                A64Inst::Fccmpe {
                    rn,
                    rm,
                    cond,
                    nzcv,
                    is_64,
                }
            } else {
                A64Inst::Fccmp {
                    rn,
                    rm,
                    cond,
                    nzcv,
                    is_64,
                }
            }
        }
        0b10 if inst & 0xFF20_0C00 == 0x1E20_0800 => match (inst >> 12) & 15 {
            0 => A64Inst::Fmul { rd, rn, rm, is_64 },
            1 => A64Inst::Fdiv { rd, rn, rm, is_64 },
            2 => A64Inst::Fadd { rd, rn, rm, is_64 },
            3 => A64Inst::Fsub { rd, rn, rm, is_64 },
            4 => A64Inst::Fmax { rd, rn, rm, is_64 },
            5 => A64Inst::Fmin { rd, rn, rm, is_64 },
            6 => A64Inst::Fmaxnm { rd, rn, rm, is_64 },
            7 => A64Inst::Fminnm { rd, rn, rm, is_64 },
            8 => A64Inst::Fnmul { rd, rn, rm, is_64 },
            _ => A64Inst::Unimplemented(inst),
        },
        0b00 if inst & 0x1FE0 == 0x1000 => {
            let imm8 = ((inst >> 13) & 0xFF) as u8;
            A64Inst::FmovImm { rd, imm8, is_64 }
        }
        0b00 if inst & 0xFF20_FC07 == 0x1E20_2000 => match inst & 8 {
            0 if signaling => A64Inst::Fcmpe { rn, rm, is_64 },
            0 => A64Inst::Fcmp { rn, rm, is_64 },
            _ if rm == 0 => A64Inst::FcmpImm {
                rn,
                is_64,
                signaling,
            },
            _ => A64Inst::Unimplemented(inst),
        },
        0b00 if inst & 0xFF20_7C00 == 0x1E20_4000 => match (inst >> 15) & 63 {
            0 => A64Inst::FmovReg { rd, rn, is_64 },
            1 => A64Inst::Fabs { rd, rn, is_64 },
            2 => A64Inst::Fneg { rd, rn, is_64 },
            3 => A64Inst::Fsqrt { rd, rn, is_64 },
            4 if is_64 => A64Inst::Fcvt {
                rd,
                rn,
                src_is_64: true,
                dst_is_64: false,
            },
            5 if !is_64 => A64Inst::Fcvt {
                rd,
                rn,
                src_is_64: false,
                dst_is_64: true,
            },
            8 => A64Inst::Frintn { rd, rn, is_64 },
            9 => A64Inst::Frintp { rd, rn, is_64 },
            10 => A64Inst::Frintm { rd, rn, is_64 },
            11 => A64Inst::Frintz { rd, rn, is_64 },
            12 => A64Inst::Frinta { rd, rn, is_64 },
            14 => A64Inst::Frintx { rd, rn, is_64 },
            15 => A64Inst::Frinti { rd, rn, is_64 },
            _ => A64Inst::Unimplemented(inst),
        },
        _ => A64Inst::Unimplemented(inst),
    }
}

/// Decode Advanced SIMD narrowing moves and shift-right narrowing.
///
/// All forms consume a full 128-bit source and produce one packed 64-bit
/// destination half. Q chooses whether that half is written to Vd[63:0] or
/// Vd[127:64]; it never changes the source element count.
fn decode_narrowing(inst: u32, rd: u8, rn: u8, q: u8) -> Option<A64Inst> {
    let move_op = match inst & 0xBF3F_FC00 {
        0x0E21_2800 => Some(A64NarrowOp::Truncate),
        0x0E21_4800 => Some(A64NarrowOp::SaturateSigned),
        0x2E21_2800 => Some(A64NarrowOp::SaturateSignedToUnsigned),
        0x2E21_4800 => Some(A64NarrowOp::SaturateUnsigned),
        _ => None,
    };
    if let Some(op) = move_op {
        let size = ((inst >> 22) & 0x3) as u8;
        if size == 3 {
            return Some(A64Inst::Unimplemented(inst));
        }
        return Some(A64Inst::SimdNarrow {
            rd,
            rn,
            q,
            source_bits: 16u8 << size,
            op,
            mode: A64NarrowMode::Move,
        });
    }

    let (op, rounding) = match inst & 0xBF80_FC00 {
        0x0F00_8400 => (A64NarrowOp::Truncate, false), // SHRN
        0x0F00_8C00 => (A64NarrowOp::Truncate, true),  // RSHRN
        0x0F00_9400 => (A64NarrowOp::SaturateSigned, false), // SQSHRN
        0x0F00_9C00 => (A64NarrowOp::SaturateSigned, true), // SQRSHRN
        0x2F00_8400 => (A64NarrowOp::SaturateSignedToUnsigned, false), // SQSHRUN
        0x2F00_8C00 => (A64NarrowOp::SaturateSignedToUnsigned, true), // SQRSHRUN
        0x2F00_9400 => (A64NarrowOp::SaturateUnsigned, false), // UQSHRN
        0x2F00_9C00 => (A64NarrowOp::SaturateUnsigned, true), // UQRSHRN
        _ => return None,
    };

    let immh = ((inst >> 19) & 0xF) as u8;
    let immb = ((inst >> 16) & 0x7) as u8;
    if immh == 0 || immh & 0x8 != 0 {
        return Some(A64Inst::Unimplemented(inst));
    }

    let highest = 7u8 - immh.leading_zeros() as u8;
    let destination_bits = 8u8 << highest;
    let source_bits = destination_bits * 2;
    let encoded_amount = ((immh as u16) << 3) | immb as u16;
    let amount = source_bits as u16 - encoded_amount;
    if amount == 0 || amount > destination_bits as u16 {
        return Some(A64Inst::Unimplemented(inst));
    }

    Some(A64Inst::SimdNarrow {
        rd,
        rn,
        q,
        source_bits,
        op,
        mode: A64NarrowMode::ShiftRight {
            amount: amount as u8,
            rounding,
        },
    })
}

/// Decode Advanced SIMD (NEON) instructions.
fn decode_simd(inst: u32) -> Result<A64Inst> {
    let q = ((inst >> 30) & 1) as u8;
    let u = (inst >> 29) & 1;
    let bit_21 = (inst >> 21) & 1;
    let bit_10 = (inst >> 10) & 1;
    let bits_11_10 = (inst >> 10) & 0x3;
    let size = ((inst >> 22) & 0x3) as u8;

    let rd = (inst & 0x1F) as u8;
    let rn = ((inst >> 5) & 0x1F) as u8;
    let rm = ((inst >> 16) & 0x1F) as u8;

    match inst & 0xffff_fc00 {
        0x4e28_4800 => return Ok(A64Inst::AesEncrypt { rd, rn }),
        0x4e28_5800 => return Ok(A64Inst::AesDecrypt { rd, rn }),
        0x4e28_6800 => return Ok(A64Inst::AesMixColumns { rd, rn }),
        0x4e28_7800 => return Ok(A64Inst::AesInverseMixColumns { rd, rn }),
        _ => {}
    }

    // Narrowing moves and shift-right narrowing have dedicated encodings.
    // Decode them before the generic SIMD tables: the `size` field is a
    // destination selector for moves, while shift forms derive both element
    // width and shift amount from immh:immb.
    if let Some(decoded) = decode_narrowing(inst, rd, rn, q) {
        return Ok(decoded);
    }

    // Cryptographic SHA-1/SHA-256 instructions occupy dedicated three-register
    // and two-register classes. Decode their complete architectural masks
    // before the generic SIMD tables; routing them through three-same makes
    // valid opcodes collide with unrelated FP operation selectors.
    match inst & 0xffe0_fc00 {
        0x5e00_0000 => return Ok(A64Inst::Sha1C { rd, rn, rm }),
        0x5e00_1000 => return Ok(A64Inst::Sha1P { rd, rn, rm }),
        0x5e00_2000 => return Ok(A64Inst::Sha1M { rd, rn, rm }),
        0x5e00_3000 => return Ok(A64Inst::Sha1Su0 { rd, rn, rm }),
        0x5e00_4000 => return Ok(A64Inst::Sha256H { rd, rn, rm }),
        0x5e00_5000 => return Ok(A64Inst::Sha256H2 { rd, rn, rm }),
        0x5e00_6000 => return Ok(A64Inst::Sha256Su1 { rd, rn, rm }),
        _ => {}
    }
    match inst & 0xffff_fc00 {
        0x5e28_0800 => return Ok(A64Inst::Sha1H { rd, rn }),
        0x5e28_1800 => return Ok(A64Inst::Sha1Su1 { rd, rn }),
        0x5e28_2800 => return Ok(A64Inst::Sha256Su0 { rd, rn }),
        _ => {}
    }

    // Advanced SIMD three-same. The class is identified by bit[21]=1
    // and bit[10]=1; older decoding incorrectly routed these encodings
    // through the bit[21:10]=00 table/permutation space.
    if inst & 0x9F20_0400 == 0x0E20_0400 {
        return Ok(decode_simd_three_same(inst, q, u, size, rd, rn, rm));
    }

    // TBL/TBX always read full 128-bit table registers. Q only selects the
    // number of index/result bytes; len is bits[14:13] and op is bit[12].
    if inst & 0xBF20_8C00 == 0x0E00_0000 {
        if size != 0 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        return Ok(A64Inst::SimdTbl {
            rd,
            rn,
            rm,
            q,
            len: ((inst >> 13) & 3) as u8,
            is_tbx: inst & (1 << 12) != 0,
        });
    }

    // EXT (extract from the concatenation of two vector registers).
    if inst & 0xBF20_0400 == 0x2E00_0000 {
        let imm4 = ((inst >> 11) & 0xF) as u8;
        if size != 0 || inst & (1 << 15) != 0 || (q == 0 && imm4 >= 8) {
            return Ok(A64Inst::Unimplemented(inst));
        }
        return Ok(A64Inst::SimdExt {
            rd,
            rn,
            rm,
            q,
            imm4,
        });
    }

    // ZIP/UZP/TRN vector permutations. bits[14:12] encode both the
    // operation and whether the lower or upper half is selected.
    if inst & 0xBF20_8C00 == 0x0E00_0800 {
        if size == 3 && q == 0 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        let op = ((inst >> 12) & 0x7) as u8;
        let part = if op & 0b100 == 0 { 1 } else { 2 };
        return Ok(match op & 0b011 {
            0b001 => A64Inst::SimdUzp {
                rd,
                rn,
                rm,
                q,
                size,
                part,
            },
            0b010 => A64Inst::SimdTrn {
                rd,
                rn,
                rm,
                q,
                size,
                part,
            },
            0b011 => A64Inst::SimdZip {
                rd,
                rn,
                rm,
                q,
                size,
                part,
            },
            _ => A64Inst::Unimplemented(inst),
        });
    }

    // Only table lookup, EXT and permutations occupy this class. Do not let
    // its unallocated encodings reach the legacy broad integer fallback tables.
    if inst & 0x9F20_0400 == 0x0E00_0000 {
        return Ok(A64Inst::Unimplemented(inst));
    }

    // Advanced SIMD scalar SCVTF/UCVTF: 0 1 U 11110 0 sz 10000 11101 10 Rn Rd
    if inst & 0xDFBF_FC00 == 0x5E21_D800 {
        return Ok(A64Inst::ScalarSimdCvtf {
            rd,
            rn,
            is_64: ((inst >> 22) & 1) != 0,
            unsigned: u != 0,
        });
    }

    // Advanced SIMD scalar FABD: 0 1 1 11110 1 sz 1 Rm 11010 1 Rn Rd
    if inst & 0xFFA0_FC00 == 0x7EA0_D400 {
        return Ok(A64Inst::ScalarSimdFabd {
            rd,
            rn,
            rm,
            is_64: ((inst >> 22) & 1) != 0,
        });
    }

    // Integer across-lane reductions share one class, with bit[16] part of
    // the opcode rather than an integer/FP selector. Keep FP opcodes separate.
    if inst & 0x9F3E_0C00 == 0x0E30_0800 {
        let opcode = ((inst >> 12) & 31) as u8;
        if matches!(opcode, 0b00011 | 0b01010 | 0b11010 | 0b11011) {
            if size == 3 || (size == 2 && q == 0) {
                return Ok(A64Inst::Unimplemented(inst));
            }
            return Ok(match (u, opcode) {
                (_, 0b00011) => A64Inst::SimdAddlv {
                    rd,
                    rn,
                    q,
                    size,
                    unsigned: u != 0,
                },
                (0, 0b01010) => A64Inst::SimdSmaxv { rd, rn, q, size },
                (1, 0b01010) => A64Inst::SimdUmaxv { rd, rn, q, size },
                (0, 0b11010) => A64Inst::SimdSminv { rd, rn, q, size },
                (1, 0b11010) => A64Inst::SimdUminv { rd, rn, q, size },
                (0, 0b11011) => A64Inst::SimdAddv { rd, rn, q, size },
                _ => A64Inst::Unimplemented(inst),
            });
        }
    }

    // Scalar integer ADDP consumes both D lanes of Vn and clears Vd[127:64].
    if inst & 0xFF3F_FC00 == 0x5E31_B800 {
        if size != 3 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        return Ok(A64Inst::SimdAddpScalar { rd, rn });
    }

    // Advanced SIMD two-register miscellaneous operations: bits[21:17]=10000,
    // bits[11:10]=10, and bits[16:12] form the 5-bit opcode (bit 16 is opcode[4]).
    if inst & 0x9F3E_0C00 == 0x0E20_0800 {
        return Ok(decode_simd_two_reg_misc(inst, q, u, size, rd, rn));
    }

    // Advanced SIMD modified immediate: 0 Q op 0111100000 a:b:c cmode 0 1 d:e:f:g:h Rd
    if inst & 0x9FF8_0C00 == 0x0F00_0400 {
        let cmode = ((inst >> 12) & 0xF) as u8;
        let imm8 = ((((inst >> 16) & 0x7) << 5) | ((inst >> 5) & 0x1F)) as u8;

        if cmode == 0b1111 {
            if u == 1 && q == 0 {
                return Ok(A64Inst::Unimplemented(inst));
            }
            return Ok(A64Inst::SimdFmovImm {
                rd,
                q,
                imm8,
                is_64: u == 1,
            });
        }
        return Ok(A64Inst::SimdMovi {
            rd,
            q,
            op: u as u8,
            cmode,
            imm8,
        });
    }

    // Advanced SIMD scalar copy: DUP Vd, Vn.Ts[idx] (0101_1110_000_imm5_0_0000_1_Rn_Rd)
    if inst & 0xFFE0_FC00 == 0x5E00_0400 {
        let imm5 = ((inst >> 16) & 0x1F) as u8;
        let tz = imm5.trailing_zeros();
        if imm5 == 0 || tz > 3 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        let elem_size = tz as u8;
        let idx = imm5 >> (elem_size + 1);
        return Ok(A64Inst::SimdDupElem {
            rd,
            rn,
            q: 0,
            size: elem_size,
            idx,
            scalar: true,
        });
    }

    // Advanced SIMD copy: 0 Q op 01110000 imm5 0 imm4 1 Rn Rd
    if inst & 0x9FE0_8400 == 0x0E00_0400 {
        let imm5 = ((inst >> 16) & 0x1F) as u8;
        let imm4 = ((inst >> 11) & 0xF) as u8;
        let tz = imm5.trailing_zeros();
        if imm5 == 0 || tz > 3 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        let elem_size = tz as u8;
        let idx = imm5 >> (elem_size + 1);
        return Ok(match (u, imm4) {
            // DUP (element)
            (0, 0b0000) if !(q == 0 && elem_size == 3) => A64Inst::SimdDupElem {
                rd,
                rn,
                q,
                size: elem_size,
                idx,
                scalar: false,
            },
            // DUP (general)
            (0, 0b0001) if !(q == 0 && elem_size == 3) => A64Inst::SimdDup {
                rd,
                rn,
                q,
                size: elem_size,
            },
            // INS (general)
            (0, 0b0011) if q == 1 => A64Inst::SimdIns {
                rd,
                rn,
                q,
                size: elem_size,
                idx,
            },
            // SMOV
            (0, 0b0101) if (q == 0 && elem_size <= 1) || (q == 1 && elem_size <= 2) => {
                A64Inst::SimdSmov {
                    rd,
                    rn,
                    q,
                    size: elem_size,
                    idx,
                }
            }
            // UMOV
            (0, 0b0111) if (q == 0 && elem_size <= 2) || (q == 1 && elem_size == 3) => {
                A64Inst::SimdUmov {
                    rd,
                    rn,
                    q,
                    size: elem_size,
                    idx,
                }
            }
            // INS (element)
            (1, _) if q == 1 => A64Inst::SimdInsElem {
                rd,
                rn,
                size: elem_size,
                dst_idx: idx,
                src_idx: imm4 >> elem_size,
            },
            _ => A64Inst::Unimplemented(inst),
        });
    }

    // Advanced SIMD shift by immediate (vector: 0 Q U 011110 immh immb opcode 1 Rn Rd;
    // scalar: 0 1 U 11110 immh immb opcode 1 Rn Rd). Narrowing shifts (0b100xx) were
    // already decoded by decode_narrowing above.
    let is_vec_shift_imm = inst & 0x9F80_0400 == 0x0F00_0400;
    let is_scalar_shift_imm = inst & 0xDF80_0400 == 0x5F00_0400;
    if is_vec_shift_imm || is_scalar_shift_imm {
        let immh = ((inst >> 19) & 0xF) as u8;
        if immh != 0 {
            let immb = ((inst >> 16) & 0x7) as u8;
            let opcode = ((inst >> 11) & 0x1F) as u8;
            let elem_size = 7u8 - immh.leading_zeros() as u8; // 0=B, 1=H, 2=S, 3=D
            let esize = 8u16 << elem_size;
            let imm7 = ((immh as u16) << 3) | (immb as u16);
            let rshift = (2 * esize - imm7) as u8;
            let lshift = (imm7 - esize) as u8;
            let out_q = if is_scalar_shift_imm { 0 } else { q };

            return match (u, opcode) {
                // SSHR / USHR (0b00000) and SRSHR / URSHR (0b00100)
                (0, 0b00000 | 0b00100)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdSshrImm {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: rshift,
                        rounding: opcode == 0b00100,
                    })
                }
                (1, 0b00000 | 0b00100)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdUshrImm {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: rshift,
                        rounding: opcode == 0b00100,
                    })
                }
                // SSRA / USRA (0b00010) and SRSRA / URSRA (0b00110)
                (0, 0b00010 | 0b00110)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdSsra {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: rshift,
                        rounding: opcode == 0b00110,
                    })
                }
                (1, 0b00010 | 0b00110)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdUsra {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: rshift,
                        rounding: opcode == 0b00110,
                    })
                }
                // SRI (U=1, opcode=0b01000)
                (1, 0b01000)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdSri {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: rshift,
                    })
                }
                // SHL (U=0, opcode=0b01010)
                (0, 0b01010)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdShlImm {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: lshift,
                    })
                }
                // SLI (U=1, opcode=0b01010)
                (1, 0b01010)
                    if !(is_vec_shift_imm && q == 0 && elem_size == 3)
                        && !(is_scalar_shift_imm && elem_size != 3) =>
                {
                    Ok(A64Inst::SimdSli {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: lshift,
                    })
                }
                // SQSHLU (U=1, opcode=0b01100)
                (1, 0b01100) if !(is_vec_shift_imm && q == 0 && elem_size == 3) => {
                    Ok(A64Inst::SimdSqshlu {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: lshift,
                        scalar: is_scalar_shift_imm,
                    })
                }
                // SQSHL / UQSHL (opcode=0b01110)
                (0, 0b01110) if !(is_vec_shift_imm && q == 0 && elem_size == 3) => {
                    Ok(A64Inst::SimdSqshl {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: lshift,
                        scalar: is_scalar_shift_imm,
                    })
                }
                (1, 0b01110) if !(is_vec_shift_imm && q == 0 && elem_size == 3) => {
                    Ok(A64Inst::SimdUqshl {
                        rd,
                        rn,
                        q: out_q,
                        size: elem_size,
                        imm: lshift,
                        scalar: is_scalar_shift_imm,
                    })
                }
                // SSHLL / USHLL (vector only, opcode=0b10100, elem_size <= 2)
                (0, 0b10100) if is_vec_shift_imm && elem_size <= 2 => Ok(A64Inst::SimdSshll {
                    rd,
                    rn,
                    q,
                    size: elem_size,
                    imm: lshift,
                }),
                (1, 0b10100) if is_vec_shift_imm && elem_size <= 2 => Ok(A64Inst::SimdUshll {
                    rd,
                    rn,
                    q,
                    size: elem_size,
                    imm: lshift,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }
    }

    // Three-same: bit[21]=0, bit[10]=0
    if bit_21 == 0 && bit_10 == 0 {
        let opcode = ((inst >> 11) & 0x1F) as u8;
        // Full opcode with U: u << 5 | opcode (6 bits total)
        let full_op = (u << 5) | (opcode as u32);
        let bit4 = (inst >> 4) & 1;

        // FP three-same (size=00 or 01)
        if size <= 1 {
            return match (u, opcode) {
                // U=0
                (0, 0b11010) => Ok(A64Inst::SimdFadd {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b11110) => Ok(A64Inst::SimdFsub {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b11011) => Ok(A64Inst::SimdFmul {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b11111) => Ok(A64Inst::SimdFdiv {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b01100) => Ok(A64Inst::SimdFmax {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b01101) => Ok(A64Inst::SimdFmin {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b11001) => Ok(A64Inst::SimdFmla {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b11100) => Ok(A64Inst::SimdFmls {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                // U=1
                (1, 0b01100) => Ok(A64Inst::SimdFmaxnm {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b01101) => Ok(A64Inst::SimdFminnm {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11010) => Ok(A64Inst::SimdFabd {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11000) => Ok(A64Inst::SimdFcmgtReg {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11101) => Ok(A64Inst::SimdFcmgeReg {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11011) => Ok(A64Inst::SimdFmulx {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11100) => Ok(A64Inst::SimdFcmeqReg {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11110) => Ok(A64Inst::SimdFrecps {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11111) => Ok(A64Inst::SimdFrsqrts {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        // Integer three-same: use full_op for clean matching
        return match full_op {
            // ADD (U=0, opcode=10011) vs ZIP1/UZP1/TRN1 (same full_op, bit4=1)
            0b010011 => {
                if bit4 == 0 {
                    Ok(A64Inst::SimdAdd {
                        rd,
                        rn,
                        rm,
                        q,
                        size,
                    })
                } else {
                    let perm_op = ((inst >> 12) & 0x7) as u8;
                    match perm_op {
                        0b100 => Ok(A64Inst::SimdUzp {
                            rd,
                            rn,
                            rm,
                            q,
                            size,
                            part: 1,
                        }),
                        0b101 => Ok(A64Inst::SimdTrn {
                            rd,
                            rn,
                            rm,
                            q,
                            size,
                            part: 1,
                        }),
                        0b110 => Ok(A64Inst::SimdZip {
                            rd,
                            rn,
                            rm,
                            q,
                            size,
                            part: 1,
                        }),
                        _ => Ok(A64Inst::Unimplemented(inst)),
                    }
                }
            }
            // SUB (U=1, opcode=00111)
            0b100111 => Ok(A64Inst::SimdSub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // AND (register) — U=0, opcode=00000
            0b000000 => Ok(A64Inst::SimdAnd { rd, rn, rm, q }),
            // BIC (register) — U=0, opcode=00001
            0b000001 => Ok(A64Inst::SimdBic { rd, rn, rm, q }),
            // ORR (register) — U=0, opcode=00010
            0b000010 => Ok(A64Inst::SimdOrr { rd, rn, rm, q }),
            // EOR — U=0, opcode=00011
            0b000011 => Ok(A64Inst::SimdEor { rd, rn, rm, q }),
            // MUL — U=0, opcode=01011
            0b001011 => Ok(A64Inst::SimdMul {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SMAX — U=0, opcode=01100
            0b001100 => Ok(A64Inst::SimdSmax {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SMIN — U=0, opcode=01101
            0b001101 => Ok(A64Inst::SimdSmin {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // UMAX — U=1, opcode=01100
            0b101100 => Ok(A64Inst::SimdUmax {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // UMIN — U=1, opcode=01101
            0b101101 => Ok(A64Inst::SimdUmin {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SSHL — U=0, opcode=01000
            0b001000 => Ok(A64Inst::SimdSshl {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // USHL — U=1, opcode=01000
            0b101000 => Ok(A64Inst::SimdUshl {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SRSHL — U=0, opcode=01001 (rounding shift left)
            0b001001 => Ok(A64Inst::SimdSrshl {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // URSHL — U=1, opcode=01001 (rounding shift left)
            0b101001 => Ok(A64Inst::SimdUrshl {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // BSL — U=1, opcode=00001 (bitwise select)
            0b100001 => Ok(A64Inst::SimdBsl { rd, rn, rm, q }),
            // BIT — U=1, opcode=00010 (bitwise insert if true)
            0b100010 => Ok(A64Inst::SimdBit { rd, rn, rm, q }),
            // BIF — U=1, opcode=00011 (bitwise insert if false)
            0b100011 => Ok(A64Inst::SimdBif { rd, rn, rm, q }),
            // MLA — U=0, opcode=10010 (multiply-accumulate)
            0b010010 => Ok(A64Inst::SimdMla {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // MLS — U=1, opcode=10010 (multiply-subtract)
            0b110010 => Ok(A64Inst::SimdMls {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // PMUL — U=1, opcode=10011 (polynomial multiply)
            0b110011 => Ok(A64Inst::SimdPmul { rd, rn, rm, q }),
            // EXT (extract and concatenate) — U=0, opcode=10100
            0b010100 => Ok(A64Inst::SimdExt {
                rd,
                rn,
                rm,
                q,
                imm4: ((inst >> 11) & 0xF) as u8,
            }),
            // ZIP2 — U=1, opcode=00110, bit4=1
            0b100110 => {
                if bit4 == 1 {
                    Ok(A64Inst::SimdZip {
                        rd,
                        rn,
                        rm,
                        q,
                        size,
                        part: 2,
                    })
                } else {
                    Ok(A64Inst::Unimplemented(inst))
                }
            }
            // UZP2 — U=1, opcode=00100, bit4=1
            0b100100 => {
                if bit4 == 1 {
                    Ok(A64Inst::SimdUzp {
                        rd,
                        rn,
                        rm,
                        q,
                        size,
                        part: 2,
                    })
                } else {
                    Ok(A64Inst::Unimplemented(inst))
                }
            }
            // TRN2 — U=1, opcode=00101, bit4=1
            0b100101 => {
                if bit4 == 1 {
                    Ok(A64Inst::SimdTrn {
                        rd,
                        rn,
                        rm,
                        q,
                        size,
                        part: 2,
                    })
                } else {
                    Ok(A64Inst::Unimplemented(inst))
                }
            }
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    // Two-reg misc: bits[11:10]=10
    if bits_11_10 == 0b10 {
        let fp_opcode = ((inst >> 16) & 0x3F) as u8;
        let opcode = ((inst >> 12) & 0x3F) as u8;
        let bit16 = (inst >> 16) & 1;

        // Across-lane reductions: bit[16]=1, 5-bit opcode at [16:12]
        if bit16 == 1 {
            let op5 = ((inst >> 12) & 0x1F) as u8;
            let full5 = ((u << 5) | op5 as u32) as u8;
            if size <= 1 {
                // FP reductions
                return match full5 {
                    0b0011000 => Ok(A64Inst::SimdFmaxv { rd, rn, q, size }),
                    0b0011001 => Ok(A64Inst::SimdFminv { rd, rn, q, size }),
                    0b0011110 => Ok(A64Inst::SimdFmaxnmv { rd, rn, q, size }),
                    0b0011111 => Ok(A64Inst::SimdFminnmv { rd, rn, q, size }),
                    _ => Ok(A64Inst::Unimplemented(inst)),
                };
            }
            // Integer reductions were decoded with their complete class above.
            return Ok(A64Inst::Unimplemented(inst));
        }

        // FP two-reg misc (bit[16]=0, fp_opcode at [21:16])
        match (u, fp_opcode) {
            (0, 0b001110) => return Ok(A64Inst::SimdFneg { rd, rn, q, size }),
            (0, 0b001100) => return Ok(A64Inst::SimdFabs { rd, rn, q, size }),
            (0, 0b011100) => return Ok(A64Inst::SimdFsqrt { rd, rn, q, size }),
            (0, 0b011000) => return Ok(A64Inst::SimdFcmgtZero { rd, rn, q, size }),
            (0, 0b011001) => return Ok(A64Inst::SimdFcmgeZero { rd, rn, q, size }),
            (0, 0b011010) => return Ok(A64Inst::SimdFcmeqZero { rd, rn, q, size }),
            (1, 0b011100) => return Ok(A64Inst::SimdFcmleZero { rd, rn, q, size }),
            (1, 0b011101) => return Ok(A64Inst::SimdFcmltZero { rd, rn, q, size }),
            (0, 0b011110) => return Ok(A64Inst::SimdFrsqrte { rd, rn, q, size }),
            (0, 0b011111) => return Ok(A64Inst::SimdFrecpe { rd, rn, q, size }),
            _ => {} // fall through to integer section
        }

        // Integer two-reg misc
        return match (u, opcode) {
            (0, 0b001011) => Ok(A64Inst::SimdCmeq {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            (0, 0b001111) => Ok(A64Inst::SimdCmge {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            (1, 0b001111) => Ok(A64Inst::SimdCmgt {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            // NEG (size=0) vs REV64 (size>0): same opcode, distinguished by element size
            (0, 0b010111) => {
                if size == 0 {
                    Ok(A64Inst::SimdNeg { rd, rn, q, size })
                } else {
                    Ok(A64Inst::SimdRev {
                        rd,
                        rn,
                        q,
                        size,
                        opc: 0b11,
                    })
                }
            }
            (1, 0b010111) => Ok(A64Inst::SimdAbs { rd, rn, q, size }),
            (0, 0b001001) => Ok(A64Inst::SimdCls { rd, rn, q, size }),
            (1, 0b001001) => Ok(A64Inst::SimdClz { rd, rn, q, size }),
            (0, 0b000111) => Ok(A64Inst::SimdNot { rd, rn, q }),
            (0, 0b000101) => Ok(A64Inst::SimdCnt { rd, rn, q }),
            // REV32: reverse elements within each word
            (0, 0b010010) => Ok(A64Inst::SimdRev {
                rd,
                rn,
                q,
                size,
                opc: 0b10,
            }),
            // REV16: reverse elements within each halfword
            (0, 0b000010) => Ok(A64Inst::SimdRev {
                rd,
                rn,
                q,
                size,
                opc: 0b01,
            }),
            // SUQADD: signed saturating accumulate unsigned
            (0, 0b001000) => Ok(A64Inst::SimdSqadd {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            // USQADD: unsigned saturating accumulate signed
            (1, 0b001000) => Ok(A64Inst::SimdUqadd {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            // CMLT: compare less than zero
            (0, 0b010110) => Ok(A64Inst::SimdCmgt {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            // CMLE: compare less or equal zero
            (1, 0b010110) => Ok(A64Inst::SimdCmge {
                rd,
                rn,
                rm: 0,
                q,
                size,
            }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    // Three-same extra: bit[21]=1, bit[10]=0
    if bit_21 == 1 && bit_10 == 0 {
        let opcode = ((inst >> 11) & 0x1F) as u8;
        let opcode4 = ((inst >> 12) & 0xF) as u8;
        let bit16 = (inst >> 16) & 1;

        // Widening/narrowing: bit[16]=0, 4-bit opcode at [15:12]
        if bit16 == 0 {
            let widened = match (u, opcode4) {
                (0, 0b0000) | (1, 0b0000) => Some(A64Inst::SimdAdd {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b0001) | (1, 0b0001) => Some(A64Inst::SimdAdd {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b0010) | (1, 0b0010) => Some(A64Inst::SimdSub {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b0011) | (1, 0b0011) => Some(A64Inst::SimdSub {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b0100) => Some(A64Inst::SimdAdd {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b0110) => Some(A64Inst::SimdSub {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b0100) => Some(A64Inst::SimdAdd {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b0110) => Some(A64Inst::SimdSub {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b1010) => Some(A64Inst::SimdSub {
                    rd,
                    rn,
                    rm: 0,
                    q,
                    size,
                }),
                _ => None,
            };
            if let Some(w) = widened {
                return Ok(w);
            }
        }

        // FP pairwise operations (size=00 single, size=01 double)
        if size <= 1 {
            return match (u, opcode) {
                (0, 0b11010) => Ok(A64Inst::SimdFaddp {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b01110) => Ok(A64Inst::SimdFmaxp {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b01111) => Ok(A64Inst::SimdFminp {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b01100) => Ok(A64Inst::SimdFmaxnmp {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (0, 0b01101) => Ok(A64Inst::SimdFminnmp {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                // FP three-same extra: absolute compare (U=1)
                (1, 0b11100) => Ok(A64Inst::SimdFacgt {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                (1, 0b11101) => Ok(A64Inst::SimdFacge {
                    rd,
                    rn,
                    rm,
                    q,
                    size,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        // Integer pairwise operations and saturating arithmetic (bit[16]=1)
        let full_op = (u << 5) | (opcode as u32);
        return match full_op {
            // SQADD
            0b000000 => Ok(A64Inst::SimdSqadd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // UQADD
            0b100000 => Ok(A64Inst::SimdUqadd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SQSUB
            0b001000 => Ok(A64Inst::SimdSqsub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // UQSUB
            0b101000 => Ok(A64Inst::SimdUqsub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SHSUB
            0b000010 => Ok(A64Inst::SimdShsub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // UHSUB
            0b100010 => Ok(A64Inst::SimdUhsub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SQDMULH
            0b010100 => Ok(A64Inst::SimdSqdmulh {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SQRDMULH
            0b110100 => Ok(A64Inst::SimdSqrdmulh {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // Comparisons (bit[16]=1)
            0b1001100 => Ok(A64Inst::SimdCmeq {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            0b0001100 => Ok(A64Inst::SimdCmgt {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            0b0001101 => Ok(A64Inst::SimdCmge {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SMAX/SMIN/UMAX/UMIN (three-same extra)
            0b000110 => Ok(A64Inst::SimdSmax {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            0b000111 => Ok(A64Inst::SimdSmin {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            0b100110 => Ok(A64Inst::SimdUmax {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            0b100111 => Ok(A64Inst::SimdUmin {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SRHADD: signed rounding halving add
            0b000100 => Ok(A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // URHADD: unsigned rounding halving add
            0b100100 => Ok(A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // USRA: unsigned shift right and accumulate
            0b100001 => Ok(A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SRSRA: signed rounding shift right and accumulate
            0b000101 => Ok(A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // URSRA: unsigned rounding shift right and accumulate
            0b100101 => Ok(A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // RADDHN/RADDHN2: rounding add and narrow
            0b001001 => Ok(A64Inst::SimdAdd {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // SUBHN/SUBHN2: subtract and narrow
            0b001010 => Ok(A64Inst::SimdSub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            // RSUBHN/RSUBHN2: rounding subtract and narrow
            0b001011 => Ok(A64Inst::SimdSub {
                rd,
                rn,
                rm,
                q,
                size,
            }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    Ok(A64Inst::Unimplemented(inst))
}

fn decode_simd_two_reg_misc(inst: u32, q: u8, u: u32, size: u8, rd: u8, rn: u8) -> A64Inst {
    let opcode = ((inst >> 12) & 0x1F) as u8;
    match (u, opcode) {
        (_, 0b00010 | 0b00110) if size <= 2 => A64Inst::SimdAddlp {
            rd,
            rn,
            q,
            size,
            unsigned: u != 0,
            accumulate: opcode == 0b00110,
        },
        (0, 0b00000) => A64Inst::SimdRev {
            rd,
            rn,
            q,
            size,
            opc: 0b11,
        },
        (1, 0b00000) => A64Inst::SimdRev {
            rd,
            rn,
            q,
            size,
            opc: 0b10,
        },
        (0, 0b00001) => A64Inst::SimdRev {
            rd,
            rn,
            q,
            size,
            opc: 0b01,
        },
        (0, 0b00100) => A64Inst::SimdCls { rd, rn, q, size },
        (1, 0b00100) => A64Inst::SimdClz { rd, rn, q, size },
        (0, 0b00101) => A64Inst::SimdCnt { rd, rn, q },
        (1, 0b00101) => A64Inst::SimdNot { rd, rn, q },
        (0, 0b01000) => A64Inst::SimdCmZero {
            rd,
            rn,
            q,
            size,
            op: 0, // CMGT #0
        },
        (1, 0b01000) => A64Inst::SimdCmZero {
            rd,
            rn,
            q,
            size,
            op: 1, // CMGE #0
        },
        (0, 0b01001) => A64Inst::SimdCmZero {
            rd,
            rn,
            q,
            size,
            op: 2, // CMEQ #0
        },
        (1, 0b01001) => A64Inst::SimdCmZero {
            rd,
            rn,
            q,
            size,
            op: 3, // CMLE #0
        },
        (0, 0b01010) => A64Inst::SimdCmZero {
            rd,
            rn,
            q,
            size,
            op: 4, // CMLT #0
        },
        (0, 0b01011) => A64Inst::SimdAbs { rd, rn, q, size },
        (1, 0b01011) => A64Inst::SimdNeg { rd, rn, q, size },
        (1, 0b10011) if size <= 2 => A64Inst::SimdUshll {
            rd,
            rn,
            q,
            size,
            imm: 8 << size,
        },
        _ => A64Inst::Unimplemented(inst),
    }
}

fn decode_simd_three_same(inst: u32, q: u8, u: u32, size: u8, rd: u8, rn: u8, rm: u8) -> A64Inst {
    let opcode = ((inst >> 11) & 0x1F) as u8;

    // Logical operations share opcode 00011; U:size selects the operation.
    if opcode == 0b00011 {
        return match (u, size) {
            (0, 0) => A64Inst::SimdAnd { rd, rn, rm, q },
            (0, 1) => A64Inst::SimdBic { rd, rn, rm, q },
            (0, 2) => A64Inst::SimdOrr { rd, rn, rm, q },
            (0, 3) => A64Inst::SimdOrn { rd, rn, rm, q },
            (1, 0) => A64Inst::SimdEor { rd, rn, rm, q },
            (1, 1) => A64Inst::SimdBsl { rd, rn, rm, q },
            (1, 2) => A64Inst::SimdBit { rd, rn, rm, q },
            (1, 3) => A64Inst::SimdBif { rd, rn, rm, q },
            _ => unreachable!(),
        };
    }

    let fp_size = size & 1;
    let fp_op = size >> 1;
    match (u, opcode) {
        (0, 0b10111) if size != 3 || q == 1 => A64Inst::SimdAddp {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (_, 0b10100 | 0b10101) if size <= 2 => A64Inst::SimdMinmaxp {
            rd,
            rn,
            rm,
            q,
            size,
            unsigned: u != 0,
            is_max: opcode == 0b10100,
        },
        (0, 0b00110) => A64Inst::SimdCmgt {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b00111) => A64Inst::SimdCmge {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b00110) => A64Inst::SimdCmhi {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b00111) => A64Inst::SimdCmhs {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b10001) => A64Inst::SimdCmtst {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b10001) => A64Inst::SimdCmeq {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b10000) => A64Inst::SimdAdd {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b10000) => A64Inst::SimdSub {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b10011) => A64Inst::SimdMul {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b10011) if size == 0 => A64Inst::SimdPmul { rd, rn, rm, q },
        (0, 0b01100) => A64Inst::SimdSmax {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b01101) => A64Inst::SimdSmin {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b01100) => A64Inst::SimdUmax {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b01101) => A64Inst::SimdUmin {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b01000) => A64Inst::SimdSshl {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b01000) => A64Inst::SimdUshl {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b01010) => A64Inst::SimdSrshl {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b01010) => A64Inst::SimdUrshl {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b10010) => A64Inst::SimdMla {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (1, 0b10010) => A64Inst::SimdMls {
            rd,
            rn,
            rm,
            q,
            size,
        },
        (0, 0b11010) if fp_op == 0 => A64Inst::SimdFadd {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (0, 0b11010) => A64Inst::SimdFsub {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (1, 0b11011) => A64Inst::SimdFmul {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (1, 0b11111) => A64Inst::SimdFdiv {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (0, 0b11110) if fp_op == 0 => A64Inst::SimdFmax {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (0, 0b11110) => A64Inst::SimdFmin {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (0, 0b11001) if fp_op == 0 => A64Inst::SimdFmla {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        (0, 0b11001) => A64Inst::SimdFmls {
            rd,
            rn,
            rm,
            q,
            size: fp_size,
        },
        _ => A64Inst::Unimplemented(inst),
    }
}
