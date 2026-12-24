use super::super::a64_inst::A64Inst;
use crate::error::Result;
use crate::ir::Width;
use crate::ir::transfer::{Addressing, Size, Transfer, TransferOp};

fn size_bits_to_bytes(size_bits: u8) -> u8 {
    1u8 << size_bits
}

fn fp_simd_mem_size(size_bits: u32, opc: u32) -> Option<u8> {
    if opc & 0b10 != 0 {
        (size_bits == 0).then_some(16)
    } else {
        Some(1u8 << size_bits)
    }
}

// The LSE atomic and register-offset load/store encodings share the same
// high-level load/store group and both have bit[21] set.  Bits[11:10] are the
// architectural discriminator: 00 for LSE atomics and 10 for register
// offsets.  Keep the complete fixed-field masks here so neither class can
// consume an instruction belonging to the other one.
const LSE_ATOMIC_MASK: u32 = 0x3f20_0c00;
const LSE_ATOMIC_VALUE: u32 = 0x3820_0000;
const REGISTER_OFFSET_MASK: u32 = 0x3b20_0c00;
const REGISTER_OFFSET_VALUE: u32 = 0x3820_0800;

/// Decode load/store instructions.
pub fn decode(inst: u32) -> Result<A64Inst> {
    // Advanced SIMD load/store multiple structures (LD1..LD4 / ST1..ST4):
    // No-offset:  0 Q 001100 0 L 000000 opcode size Rn Rt (inst & 0xBFBF_0000 == 0x0C00_0000)
    // Post-index: 0 Q 001100 1 L 0 Rm   opcode size Rn Rt (inst & 0xBFA0_0000 == 0x0C80_0000)
    let is_simd_multi_no_off = inst & 0xBFBF_0000 == 0x0C00_0000;
    let is_simd_multi_post = inst & 0xBFA0_0000 == 0x0C80_0000;
    if is_simd_multi_no_off || is_simd_multi_post {
        let q = ((inst >> 30) & 1) as u8;
        let load = ((inst >> 22) & 1) != 0;
        let rm = if is_simd_multi_post {
            Some(((inst >> 16) & 0x1F) as u8)
        } else {
            None
        };
        let opcode = ((inst >> 12) & 0xF) as u8;
        let size = ((inst >> 10) & 0x3) as u8;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rt = (inst & 0x1F) as u8;
        let (regs, structs) = match opcode {
            0b0000 => (4u8, 4u8), // LD4/ST4
            0b0010 => (4u8, 1u8), // LD1/ST1 (4 regs)
            0b0100 => (3u8, 3u8), // LD3/ST3
            0b0110 => (3u8, 1u8), // LD1/ST1 (3 regs)
            0b0111 => (1u8, 1u8), // LD1/ST1 (1 reg)
            0b1000 => (2u8, 2u8), // LD2/ST2
            0b1010 => (2u8, 1u8), // LD1/ST1 (2 regs)
            _ => return Ok(A64Inst::Unimplemented(inst)),
        };
        if structs > 1 && size == 3 && q == 0 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        return Ok(A64Inst::SimdLdStMulti {
            rt,
            rn,
            rm,
            load,
            q,
            size,
            regs,
            structs,
        });
    }

    // Load register (literal): bits[29:27]=011, bits[25:24]=00
    if inst & 0x3B00_0000 == 0x1800_0000 {
        let opc = (inst >> 30) & 0x3;
        let v = (inst >> 26) & 1;
        let imm19 = ((inst >> 5) & 0x7FFFF) as i32;
        let imm19 = if imm19 & (1 << 18) != 0 {
            imm19 | !((1 << 19) - 1)
        } else {
            imm19
        };
        let rt = (inst & 0x1F) as u8;

        return if v == 0 {
            match opc {
                0b00 => Ok(A64Inst::LdrLit { rt, imm19, size: 4 }),
                0b01 => Ok(A64Inst::LdrLit { rt, imm19, size: 8 }),
                0b10 => Ok(A64Inst::LdrswLit { rt, imm19 }),
                // PRFM literal — treat as NOP
                0b11 => Ok(A64Inst::Nop),
                _ => Ok(A64Inst::Unimplemented(inst)),
            }
        } else {
            match opc {
                0b00 => Ok(A64Inst::LdrFpLit { rt, imm19, size: 4 }),
                0b01 => Ok(A64Inst::LdrFpLit { rt, imm19, size: 8 }),
                0b10 => Ok(A64Inst::LdrFpLit {
                    rt,
                    imm19,
                    size: 16,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            }
        };
    }

    // Load/Store exclusive
    if (inst >> 24) & 0x3f == 0b001000 {
        let size = size_bits_to_bytes(((inst >> 30) & 0x3) as u8);
        let o2 = (inst >> 23) & 1;
        let l = (inst >> 22) & 1;
        let o1 = (inst >> 21) & 1;
        let o0 = (inst >> 15) & 1;
        let rs = ((inst >> 16) & 0x1F) as u8;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rt = (inst & 0x1F) as u8;

        if o2 == 0 && o1 == 0 && o0 == 0 {
            return if l == 1 {
                Ok(A64Inst::Ldxr { rt, rn, size })
            } else {
                let _rt2 = ((inst >> 10) & 0x1F) as u8;
                Ok(A64Inst::Stxr { rs, rt, rn, size })
            };
        }
        if o2 == 0 && o1 == 0 && o0 == 1 {
            return if l == 1 {
                Ok(A64Inst::Ldaxr { rt, rn, size })
            } else {
                Ok(A64Inst::Stlxr { rs, rt, rn, size })
            };
        }
        if o2 == 1 && o1 == 0 && o0 == 1 && rs == 31 && ((inst >> 10) & 0x1F) == 31 {
            return if l == 1 {
                Ok(A64Inst::Ldar { rt, rn, size })
            } else {
                Ok(A64Inst::Stlr { rt, rn, size })
            };
        }
    }

    // Atomic operations (ARMv8.1 LSE)
    // bits[29:24]=111000, bit[21]=1 and bits[11:10]=00 identify the class;
    // bits[31:30] select 1/2/4/8 bytes.
    if inst & LSE_ATOMIC_MASK == LSE_ATOMIC_VALUE {
        let size = size_bits_to_bytes(((inst >> 30) & 0x3) as u8);
        let v = (inst >> 26) & 1;
        let aq = (inst >> 23) & 1 != 0;
        let rl = (inst >> 22) & 1 != 0;
        let rs = ((inst >> 16) & 0x1F) as u8;
        let opc = (inst >> 12) & 0xF;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rt = (inst & 0x1F) as u8;

        if v == 0 {
            let op = match opc {
                0b0000 => 1u8, // LDADD
                0b0001 => 2u8, // LDCLR
                0b0010 => 4u8, // LDEOR
                0b0011 => 3u8, // LDSET
                0b1000 => 5u8, // SWP
                _ => return Ok(A64Inst::Unimplemented(inst)),
            };
            return Ok(A64Inst::AtomicOp {
                op,
                rs,
                rt,
                rn,
                size,
                aq,
                rl,
            });
        }
    }

    // Load/Store pair
    if (inst >> 27) & 0x7 == 0b101 {
        let opc = (inst >> 30) & 0x3;
        let v = (inst >> 26) & 1;
        let l = (inst >> 22) & 1;
        let idx = (inst >> 23) & 0x3; // 00=non-temporal, 01=post, 10=offset, 11=pre
        let imm7 = ((inst >> 15) & 0x7F) as i16;
        let imm7 = if imm7 & (1 << 6) != 0 {
            (imm7 | !0x7F) as i16
        } else {
            imm7
        };
        let rt2 = ((inst >> 10) & 0x1F) as u8;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rt = (inst & 0x1F) as u8;

        if v == 1 {
            // FP/SIMD pair
            let fp_size: u8 = match opc {
                0b00 => 4,
                0b01 => 8,
                0b10 => 16,
                _ => return Ok(A64Inst::Unimplemented(inst)),
            };
            return match (l, idx) {
                (1, 0b01) => Ok(A64Inst::LdpFpPost {
                    rt,
                    rt2,
                    rn,
                    simm7: imm7,
                    size: fp_size,
                }),
                (0, 0b01) => Ok(A64Inst::StpFpPost {
                    rt,
                    rt2,
                    rn,
                    simm7: imm7,
                    size: fp_size,
                }),
                (1, 0b11) => Ok(A64Inst::LdpFpPre {
                    rt,
                    rt2,
                    rn,
                    simm7: imm7,
                    size: fp_size,
                }),
                (0, 0b11) => Ok(A64Inst::StpFpPre {
                    rt,
                    rt2,
                    rn,
                    simm7: imm7,
                    size: fp_size,
                }),
                (1, 0b00) | (1, 0b10) => Ok(A64Inst::LdpFp {
                    rt,
                    rt2,
                    rn,
                    simm7: imm7,
                    size: fp_size,
                }),
                (0, 0b00) | (0, 0b10) => Ok(A64Inst::StpFp {
                    rt,
                    rt2,
                    rn,
                    simm7: imm7,
                    size: fp_size,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        let (op, size) = match (opc, l) {
            (0b00, 0) => (TransferOp::Store, Size::Word),
            (0b00, 1) => (TransferOp::Load, Size::Word),
            (0b01, 1) if idx != 0 => (TransferOp::LoadSigned(Width::W64), Size::Word),
            (0b10, 0) => (TransferOp::Store, Size::Double),
            (0b10, 1) => (TransferOp::Load, Size::Double),
            _ => return Ok(A64Inst::Unimplemented(inst)),
        };
        let addressing = match idx {
            0b01 => Addressing::Post,
            0b11 => Addressing::Pre,
            _ => Addressing::Offset,
        };
        return Ok(A64Inst::Transfer(Transfer {
            op,
            size,
            rt,
            rt2: Some(rt2),
            rn,
            offset: imm7 * i16::from(size.bytes()),
            addressing,
        }));
    }

    // Load/Store (unsigned immediate)
    let size_bits = (inst >> 30) & 0x3;
    let v = (inst >> 26) & 1;
    let opc = (inst >> 22) & 0x3;
    let imm12 = ((inst >> 10) & 0xFFF) as u16;
    let rn = ((inst >> 5) & 0x1F) as u8;
    let rt = (inst & 0x1F) as u8;
    let size = size_bits as u8;

    let scalar = |addressing, offset| {
        let size = [Size::Byte, Size::Half, Size::Word, Size::Double][size_bits as usize];
        let op = match (opc, size) {
            (0b00, _) => TransferOp::Store,
            (0b01, _) => TransferOp::Load,
            (0b10, Size::Byte | Size::Half | Size::Word) => TransferOp::LoadSigned(Width::W64),
            (0b11, Size::Byte | Size::Half) => TransferOp::LoadSigned(Width::W32),
            (0b10, Size::Double) if addressing == Addressing::Offset => return A64Inst::Nop, // PRFM / PRFUM
            _ => return A64Inst::Unimplemented(inst),
        };
        A64Inst::Transfer(Transfer {
            op,
            size,
            rt,
            rt2: None,
            rn,
            offset,
            addressing,
        })
    };

    if inst & 0x3f00_0000 == 0x3900_0000 {
        // Maximum scaled displacement is 4095 * 8, which fits in i16.
        return Ok(scalar(Addressing::Offset, (imm12 << size_bits) as i16));
    }

    // FP/SIMD Load/Store (unsigned immediate) — V=1
    if v == 1 && (inst >> 24) & 1 == 1 {
        let fp_size = match fp_simd_mem_size(size_bits, opc) {
            Some(size) => size,
            None => return Ok(A64Inst::Unimplemented(inst)),
        };
        let scaled_imm = imm12 * fp_size as u16;
        return if opc & 1 == 0 {
            Ok(A64Inst::StrFpImm {
                rt,
                rn,
                imm12: scaled_imm,
                size: fp_size,
            })
        } else {
            Ok(A64Inst::LdrFpImm {
                rt,
                rn,
                imm12: scaled_imm,
                size: fp_size,
            })
        };
    }

    // Load/Store (register offset)
    if inst & REGISTER_OFFSET_MASK == REGISTER_OFFSET_VALUE {
        let rm = ((inst >> 16) & 0x1F) as u8;
        let option = ((inst >> 13) & 0x7) as u8;
        let s = (inst >> 12) & 1;

        if v == 1 {
            // FP/SIMD register offset
            let fp_size = match fp_simd_mem_size(size_bits, opc) {
                Some(size) => size,
                None => return Ok(A64Inst::Unimplemented(inst)),
            };
            let amount = if s == 1 {
                fp_size.trailing_zeros() as u8
            } else {
                0
            };
            return if opc & 1 == 0 {
                Ok(A64Inst::StrFpReg {
                    rt,
                    rn,
                    rm,
                    extend: option,
                    amount,
                    size: fp_size,
                })
            } else {
                Ok(A64Inst::LdrFpReg {
                    rt,
                    rn,
                    rm,
                    extend: option,
                    amount,
                    size: fp_size,
                })
            };
        }

        let amount = if s == 1 { size as u8 } else { 0 };
        return match (size, opc) {
            (0b00, 0b00) => Ok(A64Inst::StrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 1,
            }),
            (0b00, 0b01) => Ok(A64Inst::LdrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 1,
            }),
            (0b00, 0b10 | 0b11) => Ok(A64Inst::LdrsbReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                is_64: opc == 0b10,
            }),
            (0b01, 0b00) => Ok(A64Inst::StrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 2,
            }),
            (0b01, 0b01) => Ok(A64Inst::LdrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 2,
            }),
            (0b01, 0b10 | 0b11) => Ok(A64Inst::LdrshReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                is_64: opc == 0b10,
            }),
            (0b10, 0b00) => Ok(A64Inst::StrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 4,
            }),
            (0b10, 0b01) => Ok(A64Inst::LdrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 4,
            }),
            (0b10, 0b10) => Ok(A64Inst::LdrswReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
            }),
            (0b11, 0b00) => Ok(A64Inst::StrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 8,
            }),
            (0b11, 0b01) => Ok(A64Inst::LdrReg {
                rt,
                rn,
                rm,
                extend: option,
                amount,
                size: 8,
            }),
            // PRFM register offset — treat as NOP
            (0b11, 0b10) => Ok(A64Inst::Nop),
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    // Load/Store (pre-index / post-index)
    if (inst >> 24) & 0x1 == 0 && (inst >> 21) & 0x1 == 0 {
        let idx = (inst >> 10) & 0x3;
        let simm9 = ((inst >> 12) & 0x1FF) as i16;
        let simm9 = if simm9 & (1 << 8) != 0 {
            (simm9 | !0x1FF) as i16
        } else {
            simm9
        };

        if v == 1 {
            if inst & 0x3F20_0000 != 0x3C00_0000 {
                return Ok(A64Inst::Unimplemented(inst));
            }
            // FP/SIMD pre/post-index
            let fp_size = match fp_simd_mem_size(size_bits, opc) {
                Some(size) => size,
                None => return Ok(A64Inst::Unimplemented(inst)),
            };
            return match (opc & 1, idx) {
                (1, 0b00) => Ok(A64Inst::LdrFpUnscaled {
                    rt,
                    rn,
                    simm9,
                    size: fp_size,
                }),
                (0, 0b00) => Ok(A64Inst::StrFpUnscaled {
                    rt,
                    rn,
                    simm9,
                    size: fp_size,
                }),
                (1, 0b01) => Ok(A64Inst::LdrFpPost {
                    rt,
                    rn,
                    simm9,
                    size: fp_size,
                }),
                (0, 0b01) => Ok(A64Inst::StrFpPost {
                    rt,
                    rn,
                    simm9,
                    size: fp_size,
                }),
                (1, 0b11) => Ok(A64Inst::LdrFpPre {
                    rt,
                    rn,
                    simm9,
                    size: fp_size,
                }),
                (0, 0b11) => Ok(A64Inst::StrFpPre {
                    rt,
                    rn,
                    simm9,
                    size: fp_size,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        if inst & 0x3f20_0000 != 0x3800_0000 {
            return Ok(A64Inst::Unimplemented(inst));
        }
        let addressing = match idx {
            0b00 => Addressing::Offset,
            0b01 => Addressing::Post,
            0b11 => Addressing::Pre,
            _ => return Ok(A64Inst::Unimplemented(inst)),
        };
        return Ok(scalar(addressing, simm9));
    }

    Ok(A64Inst::Unimplemented(inst))
}
