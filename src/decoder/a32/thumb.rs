use super::super::a32_inst::{A32Inst, DataOperand, DataProcessingOp, ShiftAmount};
use crate::error::Result;

/// Decode a Thumb (16-bit) instruction.
pub fn decode_thumb16(inst: u16) -> Result<A32Inst> {
    decode_thumb16_in_it(inst, false)
}

pub fn decode_thumb16_in_it(inst: u16, in_it_block: bool) -> Result<A32Inst> {
    let opcode = (inst >> 13) & 0x7;
    let setflags = !in_it_block;

    match opcode {
        0b000 => decode_thumb_shift_add_sub(inst, setflags),
        0b001 => decode_thumb_imm_op(inst, setflags),
        0b010 => decode_thumb_data_or_register_load_store(inst, setflags),
        0b011 => decode_thumb_immediate_load_store(inst),
        0b100 => decode_thumb_halfword_or_sp_load_store(inst),
        0b101 => decode_thumb_adr_add_sp_or_misc(inst),
        0b110 => decode_thumb_multiple_or_conditional(inst),
        0b111 => decode_thumb_unconditional_branch(inst),
        _ => Ok(A32Inst::Unimplemented(inst as u32)),
    }
}

fn decode_thumb_shift_add_sub(inst: u16, setflags: bool) -> Result<A32Inst> {
    let op = (inst >> 11) & 0x3;
    let rd = (inst & 0x7) as u8;
    let rn = ((inst >> 3) & 0x7) as u8;

    match op {
        0b00..=0b10 => Ok(A32Inst::MovReg {
            rd,
            // Shift/add/sub's shift forms use Rm in bits [5:3] and a
            // five-bit immediate in bits [10:6].  The add/sub register form
            // below uses a different layout and must not share these fields.
            rm: ((inst >> 3) & 0x7) as u8,
            shift_type: op as u8,
            shift_imm: ((inst >> 6) & 0x1f) as u8,
            s: setflags,
        }),
        0b11 => {
            let sub_op = (inst >> 9) & 0x3;
            let rm = ((inst >> 6) & 0x7) as u8;
            let imm3 = ((inst >> 6) & 0x7) as u8;
            match sub_op {
                0b00 => Ok(A32Inst::AddReg {
                    rd,
                    rn,
                    rm,
                    shift_type: 0,
                    shift_imm: 0,
                    s: setflags,
                }),
                0b01 => Ok(A32Inst::SubReg {
                    rd,
                    rn,
                    rm,
                    shift_type: 0,
                    shift_imm: 0,
                    s: setflags,
                }),
                0b10 => Ok(A32Inst::AddImm {
                    rd,
                    rn,
                    imm: imm3 as u32,
                    rotate: 0,
                    s: setflags,
                }),
                0b11 => Ok(A32Inst::SubImm {
                    rd,
                    rn,
                    imm: imm3 as u32,
                    rotate: 0,
                    s: setflags,
                }),
                _ => Ok(A32Inst::Unimplemented(inst as u32)),
            }
        }
        _ => Ok(A32Inst::Unimplemented(inst as u32)),
    }
}

fn decode_thumb_imm_op(inst: u16, setflags: bool) -> Result<A32Inst> {
    let opcode = (inst >> 11) & 0x3;
    let rd = ((inst >> 8) & 0x7) as u8;
    let imm8 = (inst & 0xFF) as u32;

    match opcode {
        0b00 => Ok(A32Inst::MovImm {
            rd,
            imm: imm8,
            rotate: 0,
            s: setflags,
        }),
        0b01 => Ok(A32Inst::CmpImm {
            rn: rd,
            imm: imm8,
            rotate: 0,
        }),
        0b10 => Ok(A32Inst::AddImm {
            rd,
            rn: rd,
            imm: imm8,
            rotate: 0,
            s: setflags,
        }),
        0b11 => Ok(A32Inst::SubImm {
            rd,
            rn: rd,
            imm: imm8,
            rotate: 0,
            s: setflags,
        }),
        _ => Ok(A32Inst::Unimplemented(inst as u32)),
    }
}

fn decode_thumb_data_or_register_load_store(inst: u16, setflags: bool) -> Result<A32Inst> {
    if inst & 0xfc00 == 0x4000 {
        return decode_thumb_alu_register(inst, setflags);
    }
    if inst & 0xfc00 == 0x4400 {
        return decode_thumb_special_data(inst);
    }
    if inst & 0xf800 == 0x4800 {
        return Ok(A32Inst::LdrImm {
            rt: ((inst >> 8) & 0x7) as u8,
            rn: 15,
            imm12: ((inst & 0xff) as i32) * 4,
            p: true,
            u: true,
            w: false,
        });
    }

    let op = (inst >> 9) & 0x7;
    let rm = ((inst >> 6) & 0x7) as u8;
    let rn = ((inst >> 3) & 0x7) as u8;
    let rt = (inst & 0x7) as u8;
    match op {
        0 => Ok(A32Inst::StrReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            p: true,
            u: true,
            w: false,
        }),
        1 => Ok(A32Inst::StrhReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        }),
        2 => Ok(A32Inst::StrbReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            p: true,
            u: true,
            w: false,
        }),
        3 => Ok(A32Inst::LdrsbReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        }),
        4 => Ok(A32Inst::LdrReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            p: true,
            u: true,
            w: false,
        }),
        5 => Ok(A32Inst::LdrhReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        }),
        6 => Ok(A32Inst::LdrbReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            p: true,
            u: true,
            w: false,
        }),
        7 => Ok(A32Inst::LdrshReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        }),
        _ => unreachable!(),
    }
}

fn decode_thumb_alu_register(inst: u16, setflags: bool) -> Result<A32Inst> {
    let op = (inst >> 6) & 0xf;
    let rm = ((inst >> 3) & 0x7) as u8;
    let rdn = (inst & 0x7) as u8;
    match op {
        0 => Ok(A32Inst::AndReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        1 => Ok(A32Inst::EorReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        2 | 3 | 4 | 7 => Ok(A32Inst::DataProcessing {
            op: DataProcessingOp::Mov,
            rd: rdn,
            rn: 0,
            operand: DataOperand::ShiftedRegister {
                rm: rdn,
                shift_type: match op {
                    2 => 0,
                    3 => 1,
                    4 => 2,
                    _ => 3,
                },
                amount: ShiftAmount::Register(rm),
            },
            s: setflags,
        }),
        5 => Ok(A32Inst::AdcReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        6 => Ok(A32Inst::SbcReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        8 => Ok(A32Inst::TstReg {
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
        }),
        9 => Ok(A32Inst::RsbImm {
            rd: rdn,
            rn: rm,
            imm: 0,
            rotate: 0,
            s: setflags,
        }),
        10 => Ok(A32Inst::CmpReg {
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
        }),
        11 => Ok(A32Inst::CmnReg {
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
        }),
        12 => Ok(A32Inst::OrrReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        13 => Ok(A32Inst::Mul {
            rd: rdn,
            rm: rdn,
            rs: rm,
            s: setflags,
        }),
        14 => Ok(A32Inst::BicReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        15 => Ok(A32Inst::MvnReg {
            rd: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: setflags,
        }),
        _ => Ok(A32Inst::Unimplemented(inst as u32)),
    }
}

fn decode_thumb_special_data(inst: u16) -> Result<A32Inst> {
    let op = (inst >> 8) & 0x3;
    let rdn = (((inst >> 4) & 0x8) | (inst & 0x7)) as u8;
    let rm = ((inst >> 3) & 0xf) as u8;
    match op {
        0 => Ok(A32Inst::AddReg {
            rd: rdn,
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: false,
        }),
        1 => Ok(A32Inst::CmpReg {
            rn: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
        }),
        2 => Ok(A32Inst::MovReg {
            rd: rdn,
            rm,
            shift_type: 0,
            shift_imm: 0,
            s: false,
        }),
        3 if inst & 0x0080 != 0 => Ok(A32Inst::Blx { rm }),
        3 => Ok(A32Inst::Bx { rm }),
        _ => unreachable!(),
    }
}

fn decode_thumb_immediate_load_store(inst: u16) -> Result<A32Inst> {
    let byte = inst & 0x1000 != 0;
    let load = inst & 0x0800 != 0;
    let imm5 = ((inst >> 6) & 0x1f) as i32;
    let rn = ((inst >> 3) & 0x7) as u8;
    let rt = (inst & 0x7) as u8;
    match (load, byte) {
        (false, false) => Ok(A32Inst::StrImm {
            rt,
            rn,
            imm12: imm5 * 4,
            p: true,
            u: true,
            w: false,
        }),
        (true, false) => Ok(A32Inst::LdrImm {
            rt,
            rn,
            imm12: imm5 * 4,
            p: true,
            u: true,
            w: false,
        }),
        (false, true) => Ok(A32Inst::StrbImm {
            rt,
            rn,
            imm12: imm5,
            p: true,
            u: true,
            w: false,
        }),
        (true, true) => Ok(A32Inst::LdrbImm {
            rt,
            rn,
            imm12: imm5,
            p: true,
            u: true,
            w: false,
        }),
    }
}

fn decode_thumb_halfword_or_sp_load_store(inst: u16) -> Result<A32Inst> {
    if inst & 0x1000 != 0 {
        let rt = ((inst >> 8) & 0x7) as u8;
        let imm12 = ((inst & 0xff) as i32) * 4;
        return if inst & 0x0800 != 0 {
            Ok(A32Inst::LdrImm {
                rt,
                rn: 13,
                imm12,
                p: true,
                u: true,
                w: false,
            })
        } else {
            Ok(A32Inst::StrImm {
                rt,
                rn: 13,
                imm12,
                p: true,
                u: true,
                w: false,
            })
        };
    }

    let l = (inst >> 11) & 1;
    let imm5 = ((inst >> 6) & 0x1F) as i32 * 2;
    let rd = (inst & 0x7) as u8;
    let rn = ((inst >> 3) & 0x7) as u8;

    if l == 1 {
        Ok(A32Inst::LdrhImm {
            rt: rd,
            rn,
            imm8: imm5,
            p: true,
            u: true,
            w: false,
        })
    } else {
        Ok(A32Inst::StrhImm {
            rt: rd,
            rn,
            imm8: imm5,
            p: true,
            u: true,
            w: false,
        })
    }
}

fn decode_thumb_adr_add_sp_or_misc(inst: u16) -> Result<A32Inst> {
    if inst & 0x1000 == 0 {
        let rd = ((inst >> 8) & 0x7) as u8;
        let rn = if inst & 0x0800 == 0 { 15 } else { 13 };
        return Ok(A32Inst::AddImm {
            rd,
            rn,
            imm: ((inst & 0xff) as u32) * 4,
            rotate: 0,
            s: false,
        });
    }

    if inst & 0xff00 == 0xb200 {
        let rd = (inst & 0x7) as u8;
        let rm = ((inst >> 3) & 0x7) as u8;
        return match (inst >> 6) & 0x3 {
            0 => Ok(A32Inst::Sxth { rd, rm, rotate: 0 }),
            1 => Ok(A32Inst::Sxtb { rd, rm, rotate: 0 }),
            2 => Ok(A32Inst::Uxth { rd, rm, rotate: 0 }),
            3 => Ok(A32Inst::Uxtb { rd, rm, rotate: 0 }),
            _ => unreachable!(),
        };
    }
    if inst & 0xff00 == 0xba00 {
        let rd = (inst & 7) as u8;
        let rn = ((inst >> 3) & 7) as u8;
        return Ok(match (inst >> 6) & 3 {
            0 => A32Inst::Rev { rd, rn },
            1 => A32Inst::Rev16 { rd, rn },
            3 => A32Inst::Revsh { rd, rn },
            _ => A32Inst::Unimplemented(u32::from(inst)),
        });
    }
    if inst & 0xfe00 == 0xb400 {
        let register_list = (inst & 0xff) | if inst & 0x0100 != 0 { 1 << 14 } else { 0 };
        return Ok(A32Inst::Stmdb {
            rn: 13,
            register_list,
            w: true,
        });
    }
    if inst & 0xfe00 == 0xbc00 {
        let register_list = (inst & 0xff) | if inst & 0x0100 != 0 { 1 << 15 } else { 0 };
        return Ok(A32Inst::Ldmia {
            rn: 13,
            register_list,
            w: true,
        });
    }
    if inst & 0xff00 == 0xb000 {
        let imm = ((inst & 0x7f) as u32) * 4;
        return if inst & 0x0080 == 0 {
            Ok(A32Inst::AddImm {
                rd: 13,
                rn: 13,
                imm,
                rotate: 0,
                s: false,
            })
        } else {
            Ok(A32Inst::SubImm {
                rd: 13,
                rn: 13,
                imm,
                rotate: 0,
                s: false,
            })
        };
    }
    if inst & 0xf500 == 0xb100 {
        let rn = (inst & 0x7) as u8;
        let imm = ((((inst >> 9) & 1) << 6) | (((inst >> 3) & 0x1f) << 1)) as i16;
        return if inst & 0x0800 == 0 {
            Ok(A32Inst::Cbz { rn, imm })
        } else {
            Ok(A32Inst::Cbnz { rn, imm })
        };
    }
    if inst & 0xff00 == 0xbe00 {
        return Ok(A32Inst::Bkpt { imm: (inst & 0xFF) });
    }
    if inst & 0xff00 == 0xbf00 {
        let mask = (inst & 0xf) as u8;
        let first_cond = ((inst >> 4) & 0xf) as u8;
        if mask != 0 {
            return Ok(A32Inst::It { first_cond, mask });
        }
        return match first_cond {
            0 => Ok(A32Inst::Nop),
            1 => Ok(A32Inst::Yield),
            2 => Ok(A32Inst::Wfe),
            3 => Ok(A32Inst::Wfi),
            _ => Ok(A32Inst::Nop),
        };
    }
    Ok(A32Inst::Unimplemented(inst as u32))
}

fn decode_thumb_multiple_or_conditional(inst: u16) -> Result<A32Inst> {
    if inst & 0x1000 == 0 {
        let rn = ((inst >> 8) & 0x7) as u8;
        let register_list = inst & 0xff;
        return if inst & 0x0800 == 0 {
            Ok(A32Inst::Stmia {
                rn,
                register_list,
                w: true,
            })
        } else {
            Ok(A32Inst::Ldmia {
                rn,
                register_list,
                w: (register_list & (1 << rn)) == 0,
            })
        };
    }

    let cond = ((inst >> 8) & 0xf) as u8;
    if cond == 0xf {
        return Ok(A32Inst::Swi {
            imm24: (inst & 0xff) as u32,
        });
    }
    if cond == 0xe {
        return Ok(A32Inst::Unimplemented(inst as u32));
    }
    Ok(A32Inst::Bcond {
        cond,
        imm8: (inst & 0xff) as u8 as i8,
    })
}

fn decode_thumb_unconditional_branch(inst: u16) -> Result<A32Inst> {
    let imm11 = (inst & 0x7ff) as i32;
    let imm = (imm11 << 21) >> 20;
    Ok(A32Inst::BThumb { imm })
}

// ============================================================================
// Thumb-2 (32-bit) decoder
// ============================================================================

/// Decode a Thumb-2 (32-bit) instruction.
pub fn decode_thumb32(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;
    if hw1 & 0xff00 == 0xfb00 {
        return Ok(decode_thumb32_mul_div(inst, hw1, hw2));
    }
    // FAxx is register data processing, not an F8/F9 load or store.
    if hw1 & 0xff00 == 0xfa00 {
        if let Some(decoded) = decode_thumb32_extend(inst) {
            return decoded;
        }
        if hw1 & 0xff80 == 0xfa00 && hw2 & 0xf0f0 == 0xf000 {
            let rm = (hw1 & 15) as u8;
            let rd = ((hw2 >> 8) & 15) as u8;
            let rs = (hw2 & 15) as u8;
            if [rd, rm, rs].contains(&15) {
                return Ok(A32Inst::Unimplemented(inst));
            }
            return Ok(A32Inst::DataProcessing {
                op: DataProcessingOp::Mov,
                rd,
                rn: 0,
                operand: DataOperand::ShiftedRegister {
                    rm,
                    shift_type: ((hw1 >> 5) & 3) as u8,
                    amount: ShiftAmount::Register(rs),
                },
                s: hw1 & 0x10 != 0,
            });
        }
        return Ok(super::media::decode_thumb_media(inst));
    }
    if let Some(decoded) = super::neon::decode_thumb32(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_neon_shift_right_imm(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_add_sub_wide(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_mov_wide(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_single_imm12(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_single_imm8(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_single_reg(inst) {
        return decoded;
    }
    if let Some(decoded) = decode_thumb32_word_exclusive(inst) {
        return decoded;
    }
    // Thumb-2 coprocessor register-transfer instructions use the same field
    // layout as their A32 counterparts once the two halfwords are assembled.
    if inst & 0x0f00_0010 == 0x0e00_0010 {
        return super::system::decode_system(inst);
    }
    if hw1 == 0xf3bf && hw2 & 0xff0f == 0x8f0f {
        return match (hw2 >> 4) & 0xf {
            4 => Ok(A32Inst::Dsb),
            5 => Ok(A32Inst::Dmb),
            6 => Ok(A32Inst::Isb),
            _ => Ok(A32Inst::Unimplemented(inst)),
        };
    }
    let top5 = (hw1 >> 11) & 0x1F;

    // T32 LDRD/STRD immediate uses the same major prefix as shifted-register
    // data processing.  Route its distinct E9C/E9D encoding before the
    // generic top5=11101 decoder; otherwise a dual store is decoded as an
    // unrelated register operation and silently corrupts the second source
    // register.
    if matches!(hw1 & 0xffd0, 0xe9c0 | 0xe9d0) {
        return decode_thumb32_branch_load_misc(inst);
    }

    match top5 {
        // 0b11101: load/store multiple, dual/exclusive, or shifted-register DP.
        0b11101 => {
            if let Some(decoded) = decode_thumb32_narrow_exclusive(inst) {
                decoded
            } else if matches!(hw1 & 0xffd0, 0xe880 | 0xe890 | 0xe900 | 0xe910) {
                decode_thumb32_ldm_stm(inst)
            } else {
                decode_thumb32_dp_reg(inst)
            }
        }

        // 0b11110: Modified DP / branches / load-store multiple
        0b11110 => decode_thumb32_hw1_11110(inst),

        // 0b11111: Plain DP / branches / load-store single
        0b11111 => decode_thumb32_hw1_11111(inst),

        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_thumb32_neon_shift_right_imm(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;

    // Advanced SIMD VSHR (immediate). U is hw1[12], L is hw2[7], and
    // imm6 is hw1[5:0]. The opcode field hw2[11:8] is zero for VSHR.
    if hw1 & 0xef80 != 0xef80 || hw2 & 0x0f10 != 0x0010 {
        return None;
    }

    let imm7 = ((((hw2 >> 7) & 1) as u8) << 6) | (hw1 & 0x3f) as u8;
    let element_bits = match imm7 {
        8..=15 => 8,
        16..=31 => 16,
        32..=63 => 32,
        64..=127 => 64,
        _ => return Some(Ok(A32Inst::Unimplemented(inst))),
    };
    let shift = element_bits * 2 - imm7;
    if shift == 0 || shift > element_bits {
        return Some(Ok(A32Inst::Unimplemented(inst)));
    }

    let dd = ((((hw1 >> 6) & 1) as u8) << 4) | ((hw2 >> 12) & 0xf) as u8;
    let dm = ((((hw2 >> 5) & 1) as u8) << 4) | (hw2 & 0xf) as u8;
    let q = hw2 & 0x40 != 0;
    if q && (dd & 1 != 0 || dm & 1 != 0) {
        return Some(Ok(A32Inst::Unimplemented(inst)));
    }

    Some(Ok(A32Inst::NeonShrImm {
        dd,
        dm,
        element_bits,
        shift,
        unsigned: hw1 & 0x1000 != 0,
        q,
    }))
}

/// Decode Thumb-2 ADDW/SUBW (plain 12-bit immediate).
///
/// These encodings share the `11110` major class with modified-immediate
/// data-processing instructions, but their second halfword has bit 15 clear.
/// They must be recognized before that generic decoder; treating the encoded
/// immediate as a rotated Operand2 produces arbitrary register values.
fn decode_thumb32_add_sub_wide(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;

    let (is_add, matches_encoding) = match hw1 & 0xfbe0 {
        0xf200 => (true, true),
        0xf2a0 => (false, true),
        _ => (false, false),
    };
    if !matches_encoding {
        return None;
    }

    let rn = (hw1 & 0xf) as u8;
    let rd = ((hw2 >> 8) & 0xf) as u8;
    let imm12 = ((((hw1 >> 10) & 1) as u32) << 11)
        | ((((hw2 >> 12) & 0x7) as u32) << 8)
        | (hw2 & 0xff) as u32;

    Some(if is_add {
        Ok(A32Inst::AddImm {
            rd,
            rn,
            imm: imm12,
            rotate: 0,
            s: false,
        })
    } else {
        Ok(A32Inst::SubImm {
            rd,
            rn,
            imm: imm12,
            rotate: 0,
            s: false,
        })
    })
}

fn decode_thumb32_mov_wide(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    if !matches!(hw1 & 0xfbf0, 0xf240 | 0xf2c0) {
        return None;
    }

    let imm4 = (hw1 & 0xf) as u32;
    let i = ((hw1 >> 10) & 1) as u32;
    let imm3 = ((hw2 >> 12) & 0x7) as u32;
    let imm8 = (hw2 & 0xff) as u32;
    let imm16 = ((imm4 << 12) | (i << 11) | (imm3 << 8) | imm8) as u16;
    let rd = ((hw2 >> 8) & 0xf) as u8;
    Some(if hw1 & 0xfbf0 == 0xf240 {
        Ok(A32Inst::MovWide { rd, imm16 })
    } else {
        Ok(A32Inst::MovTop { rd, imm16 })
    })
}

fn decode_thumb32_single_reg(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    let rn = (hw1 & 0xf) as u8;
    let rt = ((hw2 >> 12) & 0xf) as u8;
    let rm = (hw2 & 0xf) as u8;
    if hw2 & 0xc000 == 0xc000 {
        return None;
    }
    if hw2 & 0x00c0 != 0 {
        return None;
    }
    let shift_imm = ((hw2 >> 4) & 0x3) as u8;
    let decoded = match hw1 & 0xfff0 {
        0xf850 => A32Inst::LdrReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm,
            p: true,
            u: true,
            w: false,
        },
        0xf840 => A32Inst::StrReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm,
            p: true,
            u: true,
            w: false,
        },
        0xf810 => A32Inst::LdrbReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm,
            p: true,
            u: true,
            w: false,
        },
        0xf800 => A32Inst::StrbReg {
            rt,
            rn,
            rm,
            shift_type: 0,
            shift_imm,
            p: true,
            u: true,
            w: false,
        },
        0xf830 => A32Inst::LdrhReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        },
        0xf820 => A32Inst::StrhReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        },
        0xf910 => A32Inst::LdrsbReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        },
        0xf930 => A32Inst::LdrshReg {
            rt,
            rn,
            rm,
            p: true,
            u: true,
            w: false,
        },
        _ => return None,
    };
    Some(Ok(decoded))
}

fn decode_thumb32_word_exclusive(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    let rn = (hw1 & 0xf) as u8;
    let rt = ((hw2 >> 12) & 0xf) as u8;
    let imm = (hw2 & 0xff) * 4;

    match hw1 & 0xfff0 {
        0xe850 if hw2 & 0x0f00 == 0x0f00 => Some(Ok(A32Inst::Ldrex { rt, rn, imm })),
        0xe840 => Some(Ok(A32Inst::Strex {
            rd: ((hw2 >> 8) & 0xf) as u8,
            rt,
            rn,
            imm,
        })),
        _ => None,
    }
}

/// Decode T32 pre/post-indexed 8-bit immediate single-data transfers. P/U/W
/// are carried in hw2[10:8], not in the opcode bits of hw1.
fn decode_thumb32_single_imm8(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    if hw2 & 0x0800 == 0 {
        return None;
    }

    let rn = (hw1 & 0xf) as u8;
    let rt = ((hw2 >> 12) & 0xf) as u8;
    let imm8 = (hw2 & 0xff) as i32;
    let p = hw2 & 0x0400 != 0;
    let u = hw2 & 0x0200 != 0;
    let w = hw2 & 0x0100 != 0;
    let decoded = match hw1 & 0xfff0 {
        0xf800 => A32Inst::StrbImm {
            rt,
            rn,
            imm12: imm8,
            p,
            u,
            w,
        },
        0xf810 => A32Inst::LdrbImm {
            rt,
            rn,
            imm12: imm8,
            p,
            u,
            w,
        },
        0xf820 => A32Inst::StrhImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        },
        0xf830 => A32Inst::LdrhImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        },
        0xf840 => A32Inst::StrImm {
            rt,
            rn,
            imm12: imm8,
            p,
            u,
            w,
        },
        0xf850 => A32Inst::LdrImm {
            rt,
            rn,
            imm12: imm8,
            p,
            u,
            w,
        },
        0xf910 => A32Inst::LdrsbImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        },
        0xf930 => A32Inst::LdrshImm {
            rt,
            rn,
            imm8,
            p,
            u,
            w,
        },
        _ => return None,
    };
    Some(Ok(decoded))
}

/// Decode the T32 unsigned 12-bit immediate single-data-transfer encodings.
/// The opcode lives in hw1[7:4]; none of these forms writes back to Rn.
fn decode_thumb32_single_imm12(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    let rn = (hw1 & 0xf) as u8;
    let rt = ((hw2 >> 12) & 0xf) as u8;
    let imm12 = (hw2 & 0xfff) as i32;

    let decoded = match hw1 & 0xfff0 {
        0xf880 => A32Inst::StrbImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf890 => A32Inst::LdrbImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf8a0 => A32Inst::StrhImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf8b0 => A32Inst::LdrhImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf8c0 => A32Inst::StrImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf8d0 => A32Inst::LdrImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf990 => A32Inst::LdrsbImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        },
        0xf9b0 => A32Inst::LdrshImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        },
        _ => return None,
    };
    Some(Ok(decoded))
}

fn decode_thumb32_narrow_exclusive(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    let rn = (hw1 & 0xf) as u8;

    // TBB / TBH: 11101 00 0110 1 Rn | 1111 0000 000 H Rm
    if hw1 & 0xfff0 == 0xe8d0 && hw2 & 0xffe0 == 0xf000 {
        let rm = (hw2 & 0xf) as u8;
        return Some(Ok(if hw2 & 0x0010 != 0 {
            A32Inst::Tbh { rn, rm }
        } else {
            A32Inst::Tbb { rn, rm }
        }));
    }
    if hw1 & 0xfff0 == 0xe8d0 && hw2 & 0x0ff0 == 0x0f50 && hw2 & 0xf == 0xf {
        return Some(Ok(A32Inst::Ldrexh {
            rt: ((hw2 >> 12) & 0xf) as u8,
            rn,
        }));
    }
    if hw1 & 0xfff0 == 0xe8c0 && hw2 & 0x0ff0 == 0x0f50 {
        return Some(Ok(A32Inst::Strexh {
            rd: (hw2 & 0xf) as u8,
            rt: ((hw2 >> 12) & 0xf) as u8,
            rn,
        }));
    }
    None
}

fn decode_thumb32_extend(inst: u32) -> Option<Result<A32Inst>> {
    let hw1 = ((inst >> 16) & 0xffff) as u16;
    let hw2 = (inst & 0xffff) as u16;
    if hw1 & 0xff8f != 0xfa0f || hw2 & 0xf0c0 != 0xf080 {
        return None;
    }

    let rd = ((hw2 >> 8) & 0xf) as u8;
    let rm = (hw2 & 0xf) as u8;
    if rd == 15 || rm == 15 {
        return Some(Ok(A32Inst::Unimplemented(inst)));
    }
    let rotate = ((hw2 >> 4) & 0x3) as u8;
    Some(match (hw1 >> 4) & 0x7 {
        0 => Ok(A32Inst::Sxth { rd, rm, rotate }),
        1 => Ok(A32Inst::Uxth { rd, rm, rotate }),
        2 => Ok(A32Inst::Sxtb16 { rd, rm, rotate }),
        3 => Ok(A32Inst::Uxtb16 { rd, rm, rotate }),
        4 => Ok(A32Inst::Sxtb { rd, rm, rotate }),
        5 => Ok(A32Inst::Uxtb { rd, rm, rotate }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    })
}

// --- Top-level dispatch helpers ---

/// hw1[15:11] = 11110: Data processing (modified immediate), branches, load/store multiple
fn decode_thumb32_hw1_11110(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    if hw2 >> 15 == 0 {
        if hw1 & 0xff00 == 0xf300 {
            return Ok(super::media::decode_thumb_media_imm(inst));
        }
        decode_thumb32_dp_mod_imm(inst)
    } else if hw2 & 0x4000 != 0 {
        // Branch with link encodings have second-halfword bits[15:14] = 11.
        decode_thumb32_bl_blx(inst)
    } else if hw2 & 0x1000 == 0 {
        // Conditional B.W: second-halfword bits[15:14] = 10, bit[12] = 0.
        decode_thumb32_bcond(inst)
    } else {
        // Unconditional B.W: second-halfword bits[15:14] = 10, bit[12] = 1.
        decode_thumb32_b_uncond(inst)
    }
}

/// hw1[15:11] = 11111: Data processing (plain binary immediate), branches, load/store
fn decode_thumb32_hw1_11111(inst: u32) -> Result<A32Inst> {
    let hw2 = (inst & 0xFFFF) as u16;

    if hw2 >> 15 == 0 {
        // hw2[15] = 0: Data processing (plain binary immediate)
        decode_thumb32_dp_plain_imm(inst)
    } else if (hw2 >> 14) & 1 == 1 {
        // hw2[15:14] = 11: Load/store, misc
        decode_thumb32_load_store(inst)
    } else {
        // hw2[15:14] = 10: Branches, load word, misc
        decode_thumb32_branch_load_misc(inst)
    }
}

// ============================================================================
// Data processing (register / shifted register) — hw1[15:11] = 11101
// ============================================================================

fn decode_thumb32_dp_reg(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let rn = (hw1 & 0xF) as u8;
    let s = ((hw1 >> 4) & 1) != 0;
    let opcode = ((hw1 >> 5) & 0xF) as u8;

    let rd = ((hw2 >> 8) & 0xF) as u8;
    let rm = (hw2 & 0xF) as u8;
    let shift_type = ((hw2 >> 4) & 0x3) as u8;
    let imm3 = ((hw2 >> 12) & 0x7) as u8;
    let imm2 = ((hw2 >> 6) & 0x3) as u8;
    let shift_imm = (imm3 << 2) | imm2;

    if hw1 & 0xfff0 == 0xeac0 {
        if hw2 & 0x8010 != 0 || [rd, rn, rm].contains(&15) {
            return Ok(A32Inst::Unimplemented(inst));
        }
        let imm5 = shift_imm;
        return Ok(if shift_type == 0 {
            A32Inst::Pkhbt { rd, rn, rm, imm5 }
        } else {
            A32Inst::Pkhtb { rd, rn, rm, imm5 }
        });
    }
    match (opcode, rd, rn, s) {
        (0b0000, 15, _, true) => Ok(A32Inst::TstReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        (0b0100, 15, _, true) => Ok(A32Inst::TeqReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        (0b1000, 15, _, true) => Ok(A32Inst::CmnReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        (0b1101, 15, _, true) => Ok(A32Inst::CmpReg {
            rn,
            rm,
            shift_type,
            shift_imm,
        }),
        (0b0010, _, 15, _) => Ok(A32Inst::MovReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b0011, _, 15, _) => Ok(A32Inst::MvnReg {
            rd,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b0011, 0..=14, 0..=14, _) if rm != 15 => Ok(A32Inst::DataProcessing {
            op: DataProcessingOp::Orn,
            rd,
            rn,
            operand: DataOperand::ShiftedRegister {
                rm,
                shift_type,
                amount: ShiftAmount::Immediate(shift_imm),
            },
            s,
        }),
        (0b0000, _, _, _) => Ok(A32Inst::AndReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b0001, _, _, _) => Ok(A32Inst::BicReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b0010, _, _, _) => Ok(A32Inst::OrrReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b0100, _, _, _) => Ok(A32Inst::EorReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b1000, _, _, _) => Ok(A32Inst::AddReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b1010, _, _, _) => Ok(A32Inst::AdcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b1011, _, _, _) => Ok(A32Inst::SbcReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b1101, _, _, _) => Ok(A32Inst::SubReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        (0b1110, _, _, _) => Ok(A32Inst::RsbReg {
            rd,
            rn,
            rm,
            shift_type,
            shift_imm,
            s,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

// ============================================================================
// Data processing (modified immediate) — hw1[15:11] = 11110, hw2[15] = 0
// ============================================================================

fn decode_thumb32_dp_mod_imm(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let rn = (hw1 & 0xF) as u8;
    let opcode = ((hw1 >> 5) & 0xF) as u8;
    let s = ((hw1 >> 4) & 1) != 0;
    let rd = ((hw2 >> 8) & 0xF) as u8;
    let imm8 = (hw2 & 0xFF) as u32;

    // Modified immediate: pattern = hw1[10] : hw2[14:12]
    let pattern = (((hw1 >> 10) & 1) << 3) | ((hw2 >> 12) & 0x7);
    if (matches!(pattern, 1..=3) && imm8 == 0)
        || (rd == 15 && !(s && matches!(opcode, 0 | 4 | 8 | 13)))
        || (rn == 15 && !matches!(opcode, 2 | 3))
    {
        return Ok(A32Inst::Unimplemented(inst));
    }
    let value = t32_expand_mod_imm(pattern, imm8);
    // ARM immediate re-encoding preserves the value, not always Thumb's Carry.
    // Keep expansion metadata for flag-setting rotated literals and ORN.
    if (s && pattern & 0xc != 0 && matches!(opcode, 0..=4)) || (opcode == 3 && rn != 15) {
        let op = match (opcode, rd, rn) {
            (0, 15, _) => DataProcessingOp::Tst,
            (4, 15, _) => DataProcessingOp::Teq,
            (2, _, 15) => DataProcessingOp::Mov,
            (3, _, 15) => DataProcessingOp::Mvn,
            (0, _, _) => DataProcessingOp::And,
            (1, _, _) => DataProcessingOp::Bic,
            (2, _, _) => DataProcessingOp::Orr,
            (3, _, _) => DataProcessingOp::Orn,
            (4, _, _) => DataProcessingOp::Eor,
            _ => unreachable!("logical modified-immediate opcode"),
        };
        return Ok(A32Inst::DataProcessing {
            op,
            rd: if rd == 15 { 0 } else { rd },
            rn,
            operand: DataOperand::Immediate {
                value,
                carry: (pattern & 0xc != 0).then_some(value >> 31 != 0),
            },
            s,
        });
    }
    let (imm, rotate) = t32_encode_imm(value);

    match (opcode, rd, rn, s) {
        (0b0000, 15, _, true) => Ok(A32Inst::TstImm { rn, imm, rotate }),
        (0b0100, 15, _, true) => Ok(A32Inst::TeqImm { rn, imm, rotate }),
        (0b1000, 15, _, true) => Ok(A32Inst::CmnImm { rn, imm, rotate }),
        (0b1101, 15, _, true) => Ok(A32Inst::CmpImm { rn, imm, rotate }),
        (0b0010, _, 15, _) => Ok(A32Inst::MovImm { rd, imm, rotate, s }),
        (0b0011, _, 15, _) => Ok(A32Inst::MvnImm { rd, imm, rotate, s }),
        (0b0000, _, _, _) => Ok(A32Inst::AndImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b0001, _, _, _) => Ok(A32Inst::BicImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b0010, _, _, _) => Ok(A32Inst::OrrImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b0100, _, _, _) => Ok(A32Inst::EorImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b1000, _, _, _) => Ok(A32Inst::AddImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b1010, _, _, _) => Ok(A32Inst::AdcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b1011, _, _, _) => Ok(A32Inst::SbcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b1101, _, _, _) => Ok(A32Inst::SubImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        (0b1110, _, _, _) => Ok(A32Inst::RsbImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

// ============================================================================
// Data processing (plain binary immediate) — hw1[15:11] = 11111, hw2[15] = 0
// ============================================================================

fn decode_thumb32_dp_plain_imm(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let rn = (hw1 & 0xF) as u8;
    let opcode = ((hw1 >> 4) & 0xF) as u8;
    let s = ((hw1 >> 8) & 1) != 0;
    let rd = ((hw2 >> 8) & 0xF) as u8;

    // Plain binary immediate: 12-bit value = hw1[10] : hw2[14:12] : hw2[7:0]
    let i = ((hw1 >> 10) & 1) as u32;
    let imm3 = ((hw2 >> 12) & 0x7) as u32;
    let imm8 = (hw2 & 0xFF) as u32;
    let imm12 = (i << 11) | (imm3 << 8) | imm8;

    let (imm, rotate) = t32_encode_imm(imm12);

    match opcode {
        0b0000 => Ok(A32Inst::AndImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0001 => Ok(A32Inst::EorImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0010 => Ok(A32Inst::SubImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0011 => Ok(A32Inst::RsbImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0100 => Ok(A32Inst::AddImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0101 => Ok(A32Inst::AdcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b0110 => Ok(A32Inst::SbcImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b1000 => Ok(A32Inst::TstImm { rn, imm, rotate }),
        0b1001 => Ok(A32Inst::TeqImm { rn, imm, rotate }),
        0b1010 => Ok(A32Inst::CmpImm { rn, imm, rotate }),
        0b1011 => Ok(A32Inst::CmnImm { rn, imm, rotate }),
        0b1100 => Ok(A32Inst::OrrImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b1101 => Ok(A32Inst::MovImm { rd, imm, rotate, s }),
        0b1110 => Ok(A32Inst::BicImm {
            rd,
            rn,
            imm,
            rotate,
            s,
        }),
        0b1111 => Ok(A32Inst::MvnImm { rd, imm, rotate, s }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

// ============================================================================
// Branches
// ============================================================================

/// Decode unconditional B.W.
/// hw1[10] = S (sign bit for 21-bit offset)
fn decode_thumb32_b_uncond(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let s = ((hw1 >> 10) & 1) as i32;
    let j2 = ((hw2 >> 11) & 1) as i32;
    let j1 = ((hw2 >> 13) & 1) as i32;
    let i1 = (!(j1 ^ s)) & 1;
    let i2 = (!(j2 ^ s)) & 1;
    let imm10 = (hw1 & 0x3ff) as i32;
    let imm11 = (hw2 & 0x7FF) as i32;

    let offset = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);

    Ok(A32Inst::BThumb {
        imm: (offset << 7) >> 7,
    })
}

/// Decode conditional B<c>.W.
/// hw1[11:8] = condition code
fn decode_thumb32_bcond(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let cond = ((hw1 >> 8) & 0xF) as u8;
    let s = ((hw1 >> 10) & 1) as i32;
    let j2 = ((hw2 >> 11) & 1) as i32;
    let j1 = ((hw2 >> 13) & 1) as i32;
    let imm6 = (hw1 & 0x3F) as i32;
    let imm11 = (hw2 & 0x7FF) as i32;

    let offset = (s << 20) | (j2 << 19) | (j1 << 18) | (imm6 << 12) | (imm11 << 1);
    let offset = (offset << 11) >> 11; // sign-extend 21 bits

    Ok(A32Inst::Bcond32 {
        cond,
        imm32: offset,
    })
}

/// Decode BL and BLX (immediate).
fn decode_thumb32_bl_blx(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let s = ((hw1 >> 10) & 1) as i32;
    let j2 = ((hw2 >> 11) & 1) as i32;
    let j1 = ((hw2 >> 13) & 1) as i32;
    let imm10 = (hw1 & 0x3FF) as i32;
    let imm11 = (hw2 & 0x7FF) as i32;

    let i1 = (!(j1 ^ s)) & 1;
    let i2 = (!(j2 ^ s)) & 1;

    if (hw2 >> 12) & 1 == 1 {
        // BL: hw2[12] = 1
        let offset = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
        Ok(A32Inst::BlThumb {
            imm: (offset << 7) >> 7,
            exchange: false,
        })
    } else {
        // BLX: hw2[12] = 0
        let imm10_low = ((hw2 >> 1) & 0x3ff) as i32;
        let offset = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm10_low << 2);
        Ok(A32Inst::BlThumb {
            imm: (offset << 7) >> 7,
            exchange: true,
        })
    }
}

// ============================================================================
// Load/Store
// ============================================================================

/// Decode T32 load/store multiple (STMDB, STMIA, LDMDB, LDMIA).
fn decode_thumb32_ldm_stm(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let rn = (hw1 & 0xF) as u8;
    let w = ((hw1 >> 5) & 1) != 0;
    let register_list = hw2;

    match hw1 & 0xffd0 {
        0xe880 => Ok(A32Inst::Stmia {
            rn,
            register_list,
            w,
        }),
        0xe890 => Ok(A32Inst::Ldmia {
            rn,
            register_list,
            w,
        }),
        0xe900 => Ok(A32Inst::Stmdb {
            rn,
            register_list,
            w,
        }),
        0xe910 => Ok(A32Inst::Ldmdb {
            rn,
            register_list,
            w,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

/// Decode T32 load/store single with 12-bit immediate.
/// Format: hw1[15:11]=11111, hw2[15:14]=11, hw1[7:4] encodes size/type.
fn decode_thumb32_load_store(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let rn = (hw1 & 0xF) as u8;
    let rt = ((hw2 >> 12) & 0xF) as u8;
    let imm12 = (hw2 & 0xFFF) as i32;
    let is_load = ((hw1 >> 4) & 1) != 0;
    let size = (hw1 >> 5) & 0x3; // hw1[6:5]

    match (is_load, size) {
        // LDR (immediate T3/T4, register T2) — word load
        (true, 0b00) => Ok(A32Inst::LdrImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        }),
        // STR (immediate T3/T4, register T2) — word store
        (false, 0b00) => Ok(A32Inst::StrImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        }),
        // LDRB (immediate T2/T3, register T2) — byte load
        (true, 0b01) => Ok(A32Inst::LdrbImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        }),
        // STRB (immediate T2/T3, register T2) — byte store
        (false, 0b01) => Ok(A32Inst::StrbImm {
            rt,
            rn,
            imm12,
            p: true,
            u: true,
            w: false,
        }),
        // LDRH (immediate T3, register T2) — halfword load
        (true, 0b10) => Ok(A32Inst::LdrhImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        }),
        // STRH (immediate T3, register T2) — halfword store
        (false, 0b10) => Ok(A32Inst::StrhImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        }),
        // LDRSB (immediate T2, register T2) — signed byte load
        (true, 0b11) => Ok(A32Inst::LdrsbImm {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        }),
        // STRD (immediate T1) — dual store (check hw1[7:4] for this case)
        (false, 0b11) => Ok(A32Inst::Strd {
            rt,
            rn,
            imm8: imm12,
            p: true,
            u: true,
            w: false,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

/// Decode T32 load/store with 8-bit immediate, exclusive, and other variants.
fn decode_thumb32_branch_load_misc(inst: u32) -> Result<A32Inst> {
    let hw1 = ((inst >> 16) & 0xFFFF) as u16;
    let hw2 = (inst & 0xFFFF) as u16;

    let rn = (hw1 & 0xF) as u8;
    let rt = ((hw2 >> 12) & 0xF) as u8;
    let rm = (hw2 & 0xF) as u8;
    let u = ((hw1 >> 7) & 1) != 0; // add/subtract offset
    let w = ((hw1 >> 5) & 1) != 0; // writeback
    let is_load = ((hw1 >> 4) & 1) != 0;
    let imm8 = (hw2 & 0xFF) as i32;

    // Check for exclusive load/store
    if (hw2 >> 14) & 0x3 == 0b00 {
        return decode_thumb32_exclusive(inst, hw1, hw2);
    }

    // Check for TBB/TBH (table branch)
    if (hw2 >> 14) & 0x3 == 0b01 && (hw1 >> 4) & 0xF == 0b1110 && (hw2 >> 12) & 0xF == 0 {
        let is_tbh = (hw1 >> 5) & 1;
        if is_tbh == 1 {
            return Ok(A32Inst::Tbh { rn, rm });
        } else {
            return Ok(A32Inst::Tbb { rn, rm });
        }
    }

    // Check for LDRD/STRD
    if (hw2 >> 14) & 0x3 == 0b01 {
        let is_ldrd = (hw1 >> 4) & 1;
        let sign = ((hw1 >> 7) & 1) != 0;
        // Thumb-2 dual transfers encode the byte offset divided by four.
        let offset = if sign { imm8 * 4 } else { -imm8 * 4 };
        if is_ldrd == 1 {
            return Ok(A32Inst::Ldrd {
                rt,
                rn,
                imm8: offset,
                p: true,
                u: sign,
                w: false,
            });
        } else {
            return Ok(A32Inst::Strd {
                rt,
                rn,
                imm8: offset,
                p: true,
                u: sign,
                w: false,
            });
        }
    }

    // Load/store with 8-bit immediate offset
    match (is_load, ((hw1 >> 5) & 0x3)) {
        // LDR (immediate T4)
        (true, 0b00) => Ok(A32Inst::LdrImm {
            rt,
            rn,
            imm12: imm8,
            p: true,
            u,
            w,
        }),
        // STR (immediate T4)
        (false, 0b00) => Ok(A32Inst::StrImm {
            rt,
            rn,
            imm12: imm8,
            p: true,
            u,
            w,
        }),
        // LDRB (immediate T3)
        (true, 0b01) => Ok(A32Inst::LdrbImm {
            rt,
            rn,
            imm12: imm8,
            p: true,
            u,
            w,
        }),
        // STRB (immediate T3)
        (false, 0b01) => Ok(A32Inst::StrbImm {
            rt,
            rn,
            imm12: imm8,
            p: true,
            u,
            w,
        }),
        // LDRH (immediate T4)
        (true, 0b10) => Ok(A32Inst::LdrhImm {
            rt,
            rn,
            imm8,
            p: true,
            u,
            w,
        }),
        // STRH (immediate T4)
        (false, 0b10) => Ok(A32Inst::StrhImm {
            rt,
            rn,
            imm8,
            p: true,
            u,
            w,
        }),
        // LDRSH (immediate T2)
        (true, 0b11) => Ok(A32Inst::LdrshImm {
            rt,
            rn,
            imm8,
            p: true,
            u,
            w,
        }),
        // STRD (immediate T1)
        (false, 0b11) => Ok(A32Inst::Strd {
            rt,
            rn,
            imm8,
            p: true,
            u,
            w,
        }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_thumb32_mul_div(inst: u32, hw1: u16, hw2: u16) -> A32Inst {
    use A32Inst::*;
    let rn = (hw1 & 15) as u8;
    let rm = (hw2 & 15) as u8;
    let rd = ((hw2 >> 8) & 15) as u8;
    let ra = (hw2 >> 12) as u8;
    let op = (hw1 >> 4) & 15;
    let sub_op = (hw2 >> 4) & 15;
    // ARMv7 T32 multiply operands cannot name SP or PC; Ra=15 is an alias.
    if [rn, rm, rd].iter().any(|&reg| reg == 13 || reg == 15) || ra == 13 {
        return Unimplemented(inst);
    }
    match (op, sub_op, ra) {
        (0, 0, 15) => Mul {
            rd,
            rm: rn,
            rs: rm,
            s: false,
        },
        (0, 0, _) => Mla {
            rd,
            rm: rn,
            rs: rm,
            rn: ra,
            s: false,
        },
        (0, 1, 0..=14) => Mls { rd, rn, rm, ra },
        (1, 0..=3, 15) => SmulHalf {
            rd,
            rn,
            rm,
            n_high: sub_op & 2 != 0,
            m_high: sub_op & 1 != 0,
        },
        (1, 0..=3, _) => SmlaHalf {
            rd,
            rn,
            rm,
            ra,
            n_high: sub_op & 2 != 0,
            m_high: sub_op & 1 != 0,
        },
        (2, 0, 15) => Smuad { rd, rn, rm },
        (2, 1, 15) => Smuadx { rd, rn, rm },
        (2, 0 | 1, _) => Smlad {
            rd,
            rn,
            rm,
            ra,
            exchange: sub_op != 0,
        },
        (3, 0 | 1, 15) => Smulw {
            rd,
            rn,
            rm,
            m_high: sub_op != 0,
        },
        (3, 0 | 1, _) => Smlaw {
            rd,
            rn,
            rm,
            ra,
            m_high: sub_op != 0,
        },
        (4, 0, 15) => Smusd { rd, rn, rm },
        (4, 1, 15) => Smusdx { rd, rn, rm },
        (4, 0 | 1, _) => Smlsd {
            rd,
            rn,
            rm,
            ra,
            exchange: sub_op != 0,
        },
        (5, 0, 15) => Smmul { rd, rn, rm },
        (5, 1, 15) => Smmulr { rd, rn, rm },
        (5, 0 | 1, _) => Smmla {
            rd,
            rn,
            rm,
            ra,
            round: sub_op != 0,
        },
        (6, 0 | 1, 0..=14) => Smmls {
            rd,
            rn,
            rm,
            ra,
            round: sub_op != 0,
        },
        (7, 0, 15) => Usad8 { rd, rn, rm },
        (7, 0, _) => Usada8 { rd, rn, rm, ra },
        (9, 15, 15) => Sdiv { rd, rn, rm },
        (11, 15, 15) => Udiv { rd, rn, rm },
        (12, 8..=11, 0..=14) if ra != rd => SmlalHalf {
            rd_lo: ra,
            rd_hi: rd,
            rn,
            rm,
            n_high: sub_op & 2 != 0,
            m_high: sub_op & 1 != 0,
        },
        (12, 12 | 13, 0..=14) if ra != rd => Smlald {
            rd_lo: ra,
            rd_hi: rd,
            rn,
            rm,
            exchange: sub_op & 1 != 0,
        },
        (13, 12 | 13, 0..=14) if ra != rd => Smlsld {
            rd_lo: ra,
            rd_hi: rd,
            rn,
            rm,
            exchange: sub_op & 1 != 0,
        },
        (8 | 10 | 12 | 14, 0, 0..=14) if ra != rd => {
            let (rd_lo, rd_hi) = (ra, rd);
            match op {
                8 => Smull {
                    rd_lo,
                    rd_hi,
                    rm: rn,
                    rs: rm,
                    s: false,
                },
                10 => Umull {
                    rd_lo,
                    rd_hi,
                    rm: rn,
                    rs: rm,
                    s: false,
                },
                12 => Smlal {
                    rd_lo,
                    rd_hi,
                    rm: rn,
                    rs: rm,
                    s: false,
                },
                14 => Umlal {
                    rd_lo,
                    rd_hi,
                    rm: rn,
                    rs: rm,
                    s: false,
                },
                _ => unreachable!(),
            }
        }
        _ => Unimplemented(inst),
    }
}

fn decode_thumb32_exclusive(inst: u32, hw1: u16, hw2: u16) -> Result<A32Inst> {
    let rn = (hw1 & 0xF) as u8;
    let rt = ((hw2 >> 12) & 0xF) as u8;
    let rt2 = ((hw2 >> 8) & 0xF) as u8;
    let rd = (hw2 & 0xF) as u8;
    let sub_op = (hw1 >> 4) & 0xF;

    match sub_op {
        0b0000 => Ok(A32Inst::Strex { rd, rt, rn, imm: 0 }),
        0b0100 => Ok(A32Inst::Ldrex { rt, rn, imm: 0 }),
        0b0101 => Ok(A32Inst::Strexd { rd, rt, rt2, rn }),
        0b0111 => Ok(A32Inst::Ldrexd { rt, rt2, rn }),
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

// ============================================================================
// Modified immediate expansion
// ============================================================================

/// Expand a Thumb32 modified immediate (4-bit pattern + 8-bit value) to 32 bits.
fn t32_expand_mod_imm(pattern: u16, imm8: u32) -> u32 {
    let pattern = pattern & 0xf;
    let imm8 = imm8 & 0xff;
    if pattern & 0xc == 0 {
        match pattern & 0x3 {
            0 => imm8,
            1 => (imm8 << 16) | imm8,
            2 => (imm8 << 24) | (imm8 << 8),
            3 => imm8 * 0x0101_0101,
            _ => unreachable!(),
        }
    } else {
        let imm12 = ((pattern as u32) << 8) | imm8;
        let unrotated = 0x80 | (imm8 & 0x7f);
        unrotated.rotate_right((imm12 >> 7) & 0x1f)
    }
}

/// Encode a 32-bit value into ARM32 immediate format (imm: u32, rotate: u8).
/// Returns (imm, rotate) where imm.rotate_right(rotate * 2) == value.
fn t32_encode_imm(value: u32) -> (u32, u8) {
    if value == 0 {
        return (0, 0);
    }
    // Try to find a rotation that produces a value with only low 8 bits set
    for rot in 0..16u8 {
        let shifted = value.rotate_left(rot as u32 * 2);
        if shifted <= 0xFF {
            return (shifted, rot);
        }
    }
    // If no rotation works, store raw value with rotate=0
    (value, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::a32_inst::A32Inst;
    use crate::decoder::{
        NeonAesOp, NeonNarrowMode, NeonNarrowOp, NeonPostIndex, NeonSha1ThreeOp, NeonSha1TwoOp,
        NeonSha256ThreeOp, NeonStructureMode, NeonThreeSameOp,
    };

    #[test]
    fn test_thumb_it_and_contextual_implicit_flags() {
        assert_eq!(
            decode_thumb16(0xbf94).unwrap(),
            A32Inst::It {
                first_cond: 0x9,
                mask: 0x4
            }
        );
        assert_eq!(
            decode_thumb16(0x2001).unwrap(),
            A32Inst::MovImm {
                rd: 0,
                imm: 1,
                rotate: 0,
                s: true
            }
        );
        assert_eq!(
            decode_thumb16_in_it(0x2001, true).unwrap(),
            A32Inst::MovImm {
                rd: 0,
                imm: 1,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn decodes_thumb32_addw_and_subw_as_plain_immediates() {
        assert_eq!(
            decode_thumb32(0xf20d_4113).unwrap(),
            A32Inst::AddImm {
                rd: 1,
                rn: 13,
                imm: 0x413,
                rotate: 0,
                s: false,
            }
        );
        assert_eq!(
            decode_thumb32(0xf2ad_4113).unwrap(),
            A32Inst::SubImm {
                rd: 1,
                rn: 13,
                imm: 0x413,
                rotate: 0,
                s: false,
            }
        );
    }

    #[test]
    fn decodes_thumb16_shift_source_and_full_immediate_fields() {
        // asrs r5, r4, #31
        assert_eq!(
            decode_thumb16(0x17e5).unwrap(),
            A32Inst::MovReg {
                rd: 5,
                rm: 4,
                shift_type: 2,
                shift_imm: 31,
                s: true,
            }
        );
    }

    #[test]
    fn decodes_thumb32_strd_immediate_before_register_dp() {
        // strd r4, r5, [sp, #8]
        assert_eq!(
            decode_thumb32(0xe9cd_4502).unwrap(),
            A32Inst::Strd {
                rt: 4,
                rn: 13,
                imm8: 8,
                p: true,
                u: true,
                w: false,
            }
        );
    }

    #[test]
    fn decodes_thumb32_neon_shift_right_immediate() {
        assert_eq!(
            decode_thumb32(0xeff4_00b1).unwrap(),
            A32Inst::NeonShrImm {
                dd: 16,
                dm: 17,
                element_bits: 64,
                shift: 12,
                unsigned: false,
                q: false,
            }
        );
        assert_eq!(
            decode_thumb32(0xff99_4015).unwrap(),
            A32Inst::NeonShrImm {
                dd: 4,
                dm: 5,
                element_bits: 16,
                shift: 7,
                unsigned: true,
                q: false,
            }
        );
    }

    #[test]
    fn decodes_thumb32_neon_three_register_same_via_shared_class() {
        assert_eq!(
            decode_thumb32(0xef01_0802).unwrap(), // vadd.i8 d0, d1, d2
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
            decode_thumb32(0xff22_0844).unwrap(), // vsub.i32 q0, q1, q2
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
            decode_thumb32(0xff01_0112).unwrap(), // veor d0, d1, d2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 64,
                q: false,
                op: NeonThreeSameOp::Eor,
            }
        );
        assert_eq!(
            decode_thumb32(0xef01_0012).unwrap(), // vqadd.s8 d0, d1, d2
            A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 8,
                q: false,
                op: NeonThreeSameOp::SaturatingAdd { unsigned: false },
            }
        );
    }

    #[test]
    fn decodes_thumb32_neon_vld1_vst1_through_shared_payload_decoder() {
        assert_eq!(
            decode_thumb32(0xf920_070f).unwrap(), // vld1.8 {d0}, [r0]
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
            decode_thumb32(0xf900_028f).unwrap(), // vst1.32 {d0-d3}, [r0]
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: false },
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 4,
                register_stride: 1,
                element_bits: 32,
                alignment_bits: None,
                post_index: NeonPostIndex::None,
            }
        );
        assert_eq!(
            decode_thumb32(0xf920_0a01).unwrap(), // vld1.8 {d0,d1}, [r0], r1
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: true },
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Register(1),
            }
        );
        assert_eq!(
            decode_thumb32(0xf920_080f).unwrap(), // vld2.8 {d0,d1}, [r0]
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
            }
        );
        assert_eq!(
            decode_thumb32(0xf920_050f).unwrap(), // vld3.8 {d0,d2,d4}, [r0]
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: true },
                vd: 0,
                rn: 0,
                structure_count: 3,
                register_count: 3,
                register_stride: 2,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::None,
            }
        );
    }

    #[test]
    fn decodes_thumb32_single_lane_structures_with_architectural_fields() {
        let cases = [
            (
                0xf9a1_030d,
                true,
                0,
                4,
                1,
                8,
                0,
                None,
                NeonPostIndex::Immediate,
            ),
            (0xf9e1_f0ef, true, 31, 1, 1, 8, 7, None, NeonPostIndex::None),
            (
                0xf9c1_f8b2,
                false,
                31,
                1,
                1,
                32,
                1,
                Some(32),
                NeonPostIndex::Register(2),
            ),
            (
                0xf9c1_d5f2,
                false,
                29,
                2,
                2,
                16,
                3,
                Some(32),
                NeonPostIndex::Register(2),
            ),
            (
                0xf9c1_bacf,
                false,
                27,
                3,
                2,
                32,
                1,
                None,
                NeonPostIndex::None,
            ),
            (
                0xf9e1_9bed,
                true,
                25,
                4,
                2,
                32,
                1,
                Some(128),
                NeonPostIndex::Immediate,
            ),
        ];
        for (encoding, load, vd, count, stride, bits, lane, alignment_bits, post_index) in cases {
            assert_eq!(
                decode_thumb32(encoding).unwrap(),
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

    #[test]
    fn decodes_thumb32_duplicate_structure_loads_through_shared_payload_decoder() {
        assert_eq!(
            decode_thumb32(0xf9a0_0c0f).unwrap(),
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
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
            decode_thumb32(0xf9a0_0d01).unwrap(),
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 2,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Register(1),
            }
        );
        assert_eq!(
            decode_thumb32(0xf9a0_0e8f).unwrap(),
            A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 3,
                register_count: 3,
                register_stride: 1,
                element_bits: 32,
                alignment_bits: None,
                post_index: NeonPostIndex::None,
            }
        );
    }

    #[test]
    fn decodes_thumb32_neon_narrowing_through_shared_decoder() {
        assert_eq!(
            decode_thumb32(0xffb2_0202).unwrap(),
            A32Inst::NeonNarrow {
                dd: 0,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::Move,
                op: NeonNarrowOp::Truncate,
            }
        );
        assert_eq!(
            decode_thumb32(0xffb2_0202).unwrap(),
            crate::decoder::decode_a32(0xf3b2_0202).unwrap()
        );
        assert_eq!(
            decode_thumb32(0xfff0_2816).unwrap(),
            A32Inst::NeonNarrow {
                dd: 18,
                dm: 6,
                source_bits: 64,
                mode: NeonNarrowMode::ShiftRight {
                    amount: 16,
                    rounding: false,
                },
                op: NeonNarrowOp::SaturatingSignedToUnsigned,
            }
        );
    }

    #[test]
    fn decodes_thumb32_aes_through_shared_neon_decoder() {
        assert_eq!(
            decode_thumb32(0xffb0_0302).unwrap(),
            A32Inst::NeonAes {
                dd: 0,
                dm: 2,
                op: NeonAesOp::EncryptRound,
            }
        );
        assert_eq!(
            decode_thumb32(0xffb0_838a).unwrap(),
            A32Inst::NeonAes {
                dd: 8,
                dm: 10,
                op: NeonAesOp::MixColumns,
            }
        );
    }

    #[test]
    fn decodes_thumb32_sha256_through_shared_neon_decoder() {
        assert_eq!(
            decode_thumb32(0xff02_0c44).unwrap(),
            A32Inst::NeonSha256Three {
                dd: 0,
                dn: 2,
                dm: 4,
                op: NeonSha256ThreeOp::HashUpdate1,
            }
        );
        assert_eq!(
            decode_thumb32(0xffba_c3ce).unwrap(),
            A32Inst::NeonSha256Schedule0 { dd: 12, dm: 14 }
        );
    }

    #[test]
    fn decodes_thumb32_sha1_through_shared_neon_decoder() {
        assert_eq!(
            decode_thumb32(0xef02_0c44).unwrap(),
            A32Inst::NeonSha1Three {
                dd: 0,
                dn: 2,
                dm: 4,
                op: NeonSha1ThreeOp::Choose,
            }
        );
        assert_eq!(
            decode_thumb32(0xfffa_83aa).unwrap(),
            A32Inst::NeonSha1Two {
                dd: 24,
                dm: 26,
                op: NeonSha1TwoOp::ScheduleUpdate1,
            }
        );
    }

    #[test]
    fn test_thumb32_mrc_tpidruro_uses_coprocessor_decoder() {
        assert_eq!(
            decode_thumb32(0xee1d_2f70).unwrap(),
            A32Inst::Mrc {
                cp: 15,
                opc1: 0,
                rt: 2,
                crn: 13,
                crm: 0,
                opc2: 3
            }
        );
    }

    #[test]
    fn test_thumb32_unsigned_imm12_load_store_does_not_write_back() {
        assert_eq!(
            decode_thumb32(0xf8b4_a002).unwrap(),
            A32Inst::LdrhImm {
                rt: 10,
                rn: 4,
                imm8: 2,
                p: true,
                u: true,
                w: false
            }
        );
        assert_eq!(
            decode_thumb32(0xf8ad_0026).unwrap(),
            A32Inst::StrhImm {
                rt: 0,
                rn: 13,
                imm8: 0x26,
                p: true,
                u: true,
                w: false
            }
        );
        assert_eq!(
            decode_thumb32(0xf8d1_8008).unwrap(),
            A32Inst::LdrImm {
                rt: 8,
                rn: 1,
                imm12: 8,
                p: true,
                u: true,
                w: false
            }
        );
    }

    #[test]
    fn test_thumb32_movw_movt_preserve_all_immediate_fields() {
        assert_eq!(
            decode_thumb32(0xf641_76fc).unwrap(),
            A32Inst::MovWide {
                rd: 6,
                imm16: 0x1ffc
            }
        );
        assert_eq!(
            decode_thumb32(0xf2c1_2034).unwrap(),
            A32Inst::MovTop {
                rd: 0,
                imm16: 0x1234
            }
        );
    }

    #[test]
    fn test_thumb32_word_exclusive_register_fields_and_offset() {
        assert_eq!(
            decode_thumb32(0xe854_3f00).unwrap(),
            A32Inst::Ldrex {
                rt: 3,
                rn: 4,
                imm: 0
            }
        );
        assert_eq!(
            decode_thumb32(0xe844_3201).unwrap(),
            A32Inst::Strex {
                rd: 2,
                rt: 3,
                rn: 4,
                imm: 4
            }
        );
    }

    #[test]
    fn test_thumb32_post_indexed_load_uses_hw2_puw_bits() {
        assert_eq!(
            decode_thumb32(0xf85d_fb04).unwrap(),
            A32Inst::LdrImm {
                rt: 15,
                rn: 13,
                imm12: 4,
                p: false,
                u: true,
                w: true
            }
        );
        assert_eq!(
            decode_thumb32(0xf822_1d03).unwrap(),
            A32Inst::StrhImm {
                rt: 1,
                rn: 2,
                imm8: 3,
                p: true,
                u: false,
                w: true
            }
        );
    }

    // ---- Thumb32 Data Processing (modified immediate) ----
    //
    // T32 modified immediate format:
    //   hw1: [15:11]=11110, [10]=i(pattern_hi), [9]=X, [8]=S, [7:4]=opcode, [3:0]=Rn
    //   hw2: [15]=0, [14:12]=imm3(pattern_lo), [11:8]=Rd, [7:0]=imm8

    #[test]
    fn test_t32_add_imm_modified() {
        // ADD.W R0, R0, #0
        let inst = decode_thumb32(0xF100_0000).unwrap();
        assert_eq!(
            inst,
            A32Inst::AddImm {
                rd: 0,
                rn: 0,
                imm: 0,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_t32_sub_imm_modified() {
        // SUB.W R1, R1, #1
        let inst = decode_thumb32(0xF1A1_0101).unwrap();
        assert_eq!(
            inst,
            A32Inst::SubImm {
                rd: 1,
                rn: 1,
                imm: 1,
                rotate: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_t32_mov_imm_modified() {
        // MOV.W R0, #42
        let inst = decode_thumb32(0xF04F_002A).unwrap();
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
    fn test_t32_cmp_imm_modified() {
        // CMP.W R0, #0
        let inst = decode_thumb32(0xF1B0_0F00).unwrap();
        assert_eq!(
            inst,
            A32Inst::CmpImm {
                rn: 0,
                imm: 0,
                rotate: 0
            }
        );
    }

    // ---- Thumb32 Data Processing (register) ----
    //
    // T32 DP register format:
    //   hw1: [15:11]=11101, [10:9]=XX, [8]=S, [7:4]=opcode, [3:0]=Rn
    //   hw2: [14:12]=imm3, [11:8]=Rd, [7:6]=imm2, [5:4]=shift_type, [3:0]=Rm

    #[test]
    fn test_t32_add_reg() {
        // ADD.W R0, R0, R0 (S=1)
        let inst = decode_thumb32(0xEB10_0000).unwrap();
        assert_eq!(
            inst,
            A32Inst::AddReg {
                rd: 0,
                rn: 0,
                rm: 0,
                shift_type: 0,
                shift_imm: 0,
                s: true
            }
        );
    }

    #[test]
    fn test_t32_sub_reg() {
        // SUB.W R0, R0, R0 (S=1)
        let inst = decode_thumb32(0xEBB0_0000).unwrap();
        assert_eq!(
            inst,
            A32Inst::SubReg {
                rd: 0,
                rn: 0,
                rm: 0,
                shift_type: 0,
                shift_imm: 0,
                s: true
            }
        );
    }

    #[test]
    fn test_t32_orr_reg() {
        // ORR.W R0, R0, R0 (S=0)
        let inst = decode_thumb32(0xEA40_0000).unwrap();
        assert_eq!(
            inst,
            A32Inst::OrrReg {
                rd: 0,
                rn: 0,
                rm: 0,
                shift_type: 0,
                shift_imm: 0,
                s: false
            }
        );
    }

    #[test]
    fn test_t32_mov_reg() {
        // MOV.W R0, R0 (S=0)
        let inst = decode_thumb32(0xEA4F_0000).unwrap();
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

    // ---- Thumb32 Branches ----
    //
    // B<c>.W format:
    //   hw1: [15:11]=11110, [10]=S, [9:8]=cond[1:0], [7:4]=X, [3:0]=imm6(4-bit)
    //   hw2: [15:14]=11, [13]=J1, [12]=1, [11]=J2, [10:8]=X, [7:0]=imm11(8-bit)
    //   cond = hw1[11:8], but hw1[11] is forced 0 by top5=11110 dispatch.
    //   Note: S=hw1[10] overlaps with cond[2], so conditions 0-3 always have S=0
    //   and conditions 4-7 always have S=1.
    //
    // BL format:
    //   hw1: [15:11]=11110, [10]=S, [9:0]=imm10
    //   hw2: [15:14]=10, [13]=J1, [12]=1(BL)/0(BLX), [11]=J2, [10:0]=imm11

    #[test]
    fn test_t32_bcond_forward() {
        // B.EQ #4  (conditional forward branch)
        // hw1 = 11110_0_00_0000_0000 = 0xF000  (cond=0000=EQ, S=0, imm6=0)
        // hw2 = 10_0_0_0_00000000010 = 0x8002  (J1=0, J2=0, imm11=2)
        // offset = (0<<20)|(0<<19)|(0<<18)|(0<<12)|(2<<1) = 4
        let inst = decode_thumb32(0xF000_8002).unwrap();
        assert_eq!(inst, A32Inst::Bcond32 { cond: 0, imm32: 4 });
    }

    #[test]
    fn test_t32_bcond_backward() {
        // B.EQ.W #-4.
        let inst = decode_thumb32(0xF43F_AFFE).unwrap();
        assert_eq!(inst, A32Inst::Bcond32 { cond: 4, imm32: -4 });
    }

    #[test]
    fn test_t32_bl() {
        // BL #0 (branch with link, offset=0)
        // For BL: I1 = NOT(J1 XOR S), I2 = NOT(J2 XOR S), so zero
        // offset with S=0 requires J1=J2=1.
        // hw1 = 11110_0_0000000000 = 0xF000  (S=0, imm10=0)
        // hw2 = 11_1_1_1_00000000000 = 0xF800.
        let inst = decode_thumb32(0xF000_F800).unwrap();
        assert_eq!(
            inst,
            A32Inst::BlThumb {
                imm: 0,
                exchange: false
            }
        );
    }

    #[test]
    fn test_t32_blx_backward() {
        // `blx 0x13a54` at 0x401ca in Android 23 ARM libc.
        let inst = decode_thumb32(0xF7D3_EC44).unwrap();
        assert_eq!(
            inst,
            A32Inst::BlThumb {
                imm: -0x2c778,
                exchange: true
            }
        );
    }

    #[test]
    fn test_t32_unconditional_branch_forward() {
        // `b.w 0x62764` at 0x403ea in Android 23 ARM libc.
        assert_eq!(
            decode_thumb32(0xF022_B9BB).unwrap(),
            A32Inst::BThumb { imm: 0x22376 }
        );
    }

    #[test]
    fn test_t16_special_stack_and_control_flow() {
        assert_eq!(
            decode_thumb16(0x4605).unwrap(),
            A32Inst::MovReg {
                rd: 5,
                rm: 0,
                shift_type: 0,
                shift_imm: 0,
                s: false
            }
        );
        assert_eq!(
            decode_thumb16(0xB538).unwrap(),
            A32Inst::Stmdb {
                rn: 13,
                register_list: (1 << 3) | (1 << 4) | (1 << 5) | (1 << 14),
                w: true
            }
        );
        assert_eq!(
            decode_thumb16(0xBD38).unwrap(),
            A32Inst::Ldmia {
                rn: 13,
                register_list: (1 << 3) | (1 << 4) | (1 << 5) | (1 << 15),
                w: true
            }
        );
        assert_eq!(
            decode_thumb16(0xB914).unwrap(),
            A32Inst::Cbnz { rn: 4, imm: 4 }
        );
        assert_eq!(
            decode_thumb16(0xD003).unwrap(),
            A32Inst::Bcond { cond: 0, imm8: 3 }
        );
    }

    #[test]
    fn test_t16_ldmia_writeback_depends_on_base_membership() {
        assert_eq!(
            decode_thumb16(0xC803).unwrap(),
            A32Inst::Ldmia {
                rn: 0,
                register_list: (1 << 0) | (1 << 1),
                w: false,
            }
        );
        assert_eq!(
            decode_thumb16(0xC806).unwrap(),
            A32Inst::Ldmia {
                rn: 0,
                register_list: (1 << 1) | (1 << 2),
                w: true,
            }
        );
        assert_eq!(
            decode_thumb16(0xCB29).unwrap(),
            A32Inst::Ldmia {
                rn: 3,
                register_list: (1 << 0) | (1 << 3) | (1 << 5),
                w: false,
            }
        );
        assert_eq!(
            decode_thumb16(0xC003).unwrap(),
            A32Inst::Stmia {
                rn: 0,
                register_list: (1 << 0) | (1 << 1),
                w: true,
            }
        );
    }

    // ---- Thumb32 Load/Store ----
    //
    // T32 load/store single format:
    //   hw1: [15:11]=11111, [10:7]=X, [6:5]=size, [4]=is_load, [3:0]=Rn
    //   hw2: [15:14]=11(dispatch), [13:12]=X, [11:8]=Rt, [7:0]=imm8_lo
    //   imm12 = hw2[11:0]
    //
    // Note: rt = (hw2 >> 12) & 0xF, which includes dispatch bits [15:14]=11.
    // This means Rt is always 12-15 in the load/store path. This is a known
    // limitation of the decoder — the real encoding has Rt in hw2[11:8].

    #[test]
    fn test_t32_ldr_imm() {
        // LDR.W R12, [R0, #4] — size=00, is_load=1
        // hw1 = 11111_0000_00_1_0000 = 0xF810  (Rn=0, is_load=1, size=00)
        // hw2 = 11_00_1100_00000100 = 0xC004     (Rt=hw2[15:12]=0xC=12, imm12=4)
        let inst = decode_thumb32(0xF810_C004).unwrap();
        assert_eq!(
            inst,
            A32Inst::LdrImm {
                rt: 12,
                rn: 0,
                imm12: 4,
                p: true,
                u: true,
                w: false
            }
        );
    }

    #[test]
    fn test_t32_str_imm() {
        // STR.W R12, [SP, #8] — size=00, is_load=0
        // hw1 = 11111_0000_00_0_1101 = 0xF80D  (Rn=13=SP, is_load=0, size=00)
        // hw2 = 0xC008                            (Rt=12, imm12=8)
        let inst = decode_thumb32(0xF80D_C008).unwrap();
        assert_eq!(
            inst,
            A32Inst::StrImm {
                rt: 12,
                rn: 13,
                imm12: 8,
                p: true,
                u: true,
                w: false
            }
        );
    }

    #[test]
    fn test_t32_ldrb_imm() {
        // LDRB.W R12, [R0, #1] — size=01, is_load=1
        // hw1 = 11111_0000_01_1_0000 = 0xF830  (Rn=0, is_load=1, size=01)
        // hw2 = 0xC001                            (Rt=12, imm12=1)
        let inst = decode_thumb32(0xF830_C001).unwrap();
        assert_eq!(
            inst,
            A32Inst::LdrbImm {
                rt: 12,
                rn: 0,
                imm12: 1,
                p: true,
                u: true,
                w: false
            }
        );
    }

    #[test]
    fn test_t32_ldrh_imm() {
        // LDRH.W R12, [R0, #2] — size=10, is_load=1
        // hw1 = 11111_0000_10_1_0000 = 0xF850  (Rn=0, is_load=1, size=10)
        // hw2 = 0xC002                            (Rt=12, imm12=2)
        let inst = decode_thumb32(0xF850_C002).unwrap();
        assert_eq!(
            inst,
            A32Inst::LdrhImm {
                rt: 12,
                rn: 0,
                imm8: 2,
                p: true,
                u: true,
                w: false
            }
        );
    }

    // ---- Thumb32 LDM/STM ----
    //
    // T32 LDM/STM format:
    //   hw1: [15:11]=11110, [10:6]=X, [5]=W(writeback), [4]=L(load/store), [3:0]=Rn
    //   hw2: [15:14]=11(dispatch), [13]=X, [12]=0(dispatch), [11:0]=register_list
    //
    // Note: The decoder conflates W(hw1[5]) with DB/IA selection.
    // hw1[5]=1 → DB with writeback, hw1[5]=0 → IA without writeback.

    #[test]
    fn test_t32_stmdb() {
        // STMDB SP!, {R4, R5}
        let inst = decode_thumb32(0xE92D_0030).unwrap();
        assert_eq!(
            inst,
            A32Inst::Stmdb {
                rn: 13,
                register_list: 0x0030,
                w: true
            }
        );
    }

    #[test]
    fn test_t32_ldmia() {
        // LDMIA R0!, {R1}
        let inst = decode_thumb32(0xE8B0_0002).unwrap();
        assert_eq!(
            inst,
            A32Inst::Ldmia {
                rn: 0,
                register_list: 0x0002,
                w: true
            }
        );
    }

    // ---- Thumb32 Multiply / Divide ----

    #[test]
    fn thumb32_multiply_and_divide_use_both_source_fields() {
        // llvm-mc --triple=thumbv7-linux-android --mattr=+hwdiv --show-encoding
        use A32Inst::*;
        for (word, expected) in [
            (
                0xfb02_f40b,
                Mul {
                    rd: 4,
                    rm: 2,
                    rs: 11,
                    s: false,
                },
            ),
            (
                0xfb02_640b,
                Mla {
                    rd: 4,
                    rm: 2,
                    rs: 11,
                    rn: 6,
                    s: false,
                },
            ),
            (
                0xfb02_641b,
                Mls {
                    rd: 4,
                    rn: 2,
                    rm: 11,
                    ra: 6,
                },
            ),
            (
                0xfb92_f4fb,
                Sdiv {
                    rd: 4,
                    rn: 2,
                    rm: 11,
                },
            ),
            (
                0xfbb2_f4fb,
                Udiv {
                    rd: 4,
                    rn: 2,
                    rm: 11,
                },
            ),
            (
                0xfb82_460b,
                Smull {
                    rd_lo: 4,
                    rd_hi: 6,
                    rm: 2,
                    rs: 11,
                    s: false,
                },
            ),
            (
                0xfba2_460b,
                Umull {
                    rd_lo: 4,
                    rd_hi: 6,
                    rm: 2,
                    rs: 11,
                    s: false,
                },
            ),
            (
                0xfbc2_460b,
                Smlal {
                    rd_lo: 4,
                    rd_hi: 6,
                    rm: 2,
                    rs: 11,
                    s: false,
                },
            ),
            (
                0xfbe2_460b,
                Umlal {
                    rd_lo: 4,
                    rd_hi: 6,
                    rm: 2,
                    rs: 11,
                    s: false,
                },
            ),
        ] {
            assert_eq!(decode_thumb32(word).unwrap(), expected, "{word:#x}");
        }
    }

    #[test]
    fn decodes_thumb32_register_offset_scalar_transfers() {
        use A32Inst::{LdrReg, LdrhReg, LdrsbReg, StrbReg};
        for (word, expected) in [
            (
                0xf851_0022,
                LdrReg {
                    rt: 0,
                    rn: 1,
                    rm: 2,
                    shift_type: 0,
                    shift_imm: 2,
                    p: true,
                    u: true,
                    w: false,
                },
            ),
            (
                0xf804_3015,
                StrbReg {
                    rt: 3,
                    rn: 4,
                    rm: 5,
                    shift_type: 0,
                    shift_imm: 1,
                    p: true,
                    u: true,
                    w: false,
                },
            ),
            (
                0xf837_6008,
                LdrhReg {
                    rt: 6,
                    rn: 7,
                    rm: 8,
                    p: true,
                    u: true,
                    w: false,
                },
            ),
            (
                0xf91a_900b,
                LdrsbReg {
                    rt: 9,
                    rn: 10,
                    rm: 11,
                    p: true,
                    u: true,
                    w: false,
                },
            ),
        ] {
            assert_eq!(decode_thumb32(word).unwrap(), expected, "{word:#x}");
        }
    }

    #[test]
    fn test_t32_expand_mod_imm() {
        // ThumbExpandImm replication forms.
        assert_eq!(t32_expand_mod_imm(0, 0x42), 0x42);
        assert_eq!(t32_expand_mod_imm(0, 0xFF), 0xFF);
        assert_eq!(t32_expand_mod_imm(1, 0x42), 0x0042_0042);
        assert_eq!(t32_expand_mod_imm(2, 0x42), 0x4200_4200);
        assert_eq!(t32_expand_mod_imm(3, 0x42), 0x4242_4242);
        // `ands.w r3, r1, #0xc000` in Android 23 ARM libc.
        assert_eq!(t32_expand_mod_imm(0xC, 0x40), 0x0000_C000);
    }

    #[test]
    fn test_t32_encode_imm() {
        // Zero
        assert_eq!(t32_encode_imm(0), (0, 0));
        // Values that fit in 8 bits: no rotation needed
        assert_eq!(t32_encode_imm(0x42), (0x42, 0));
        assert_eq!(t32_encode_imm(0xFF), (0xFF, 0));
        // 0x01000000 = 1 rotated right by 24 → imm=1, rotate=12
        let (imm, rot) = t32_encode_imm(0x01000000);
        assert_eq!(imm.rotate_right(rot as u32 * 2), 0x01000000);
    }
}
