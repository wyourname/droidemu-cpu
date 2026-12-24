use super::super::a64_inst::A64Inst;
use crate::error::Result;
use crate::ir::{IntegerOp, LogicalOp, Product, Width};

/// Decode data processing (register) instructions.
/// - 0101: add/sub (shifted or extended), logical (shifted)
/// - 1101: one-, two- and three-source operations, conditional select/compare
pub fn decode(inst: u32) -> Result<A64Inst> {
    let sf = (inst >> 31) & 1;
    let opc = (inst >> 29) & 0x3;
    let bit28 = (inst >> 28) & 1;
    let bit24 = (inst >> 24) & 1;
    let bit23 = (inst >> 23) & 1;
    let bit22 = (inst >> 22) & 1;
    let n = (inst >> 21) & 1;
    let rm = ((inst >> 16) & 0x1F) as u8;
    let imm6 = ((inst >> 10) & 0x3F) as u8;
    let rn = ((inst >> 5) & 0x1F) as u8;
    let rd = (inst & 0x1F) as u8;

    if bit28 == 1 {
        // 0b1101 group: 3-source multiply, conditional select

        // Data-processing (3 source): bit28=1, bit24=1, opc(op54)=00.
        if bit24 == 1 {
            if opc != 0 {
                return Ok(A64Inst::Unimplemented(inst));
            }
            let op31 = (inst >> 21) & 0x7;
            let ra = ((inst >> 10) & 0x1F) as u8;
            let subtract = inst & (1 << 15) != 0;
            let product = match (sf, op31) {
                (0, 0) => Product::Low(Width::W32),
                (1, 0) => Product::Low(Width::W64),
                (1, 0b001) => Product::SignedLong,
                (1, 0b101) => Product::UnsignedLong,
                (1, 0b010) if !subtract => return Ok(A64Inst::Smulh { rd, rn, rm }),
                (1, 0b110) if !subtract => return Ok(A64Inst::Umulh { rd, rn, rm }),
                _ => return Ok(A64Inst::Unimplemented(inst)),
            };
            return Ok(A64Inst::Integer {
                rd,
                rn,
                rm,
                op: IntegerOp::MultiplyAccumulate {
                    product,
                    accumulator: ra,
                    subtract,
                },
            });
        }

        // Add/Subtract with carry: ADC/ADCS/SBC/SBCS (bits[28:21]=11010000, imm6=000000)
        if bit24 == 0 && bit23 == 0 && bit22 == 0 && n == 0 && imm6 == 0 {
            return Ok(A64Inst::Adc {
                rd,
                rn,
                rm,
                is_64: sf != 0,
                sub: (opc >> 1) != 0,
                set_flags: (opc & 1) != 0,
            });
        }

        // Data processing (1 source): RBIT, REV*, CLZ, CLS.
        if bit24 == 0 && bit23 == 1 && bit22 == 1 && n == 0 && opc == 0b10 && rm == 0 {
            let opcode = (inst >> 10) & 0x3F;
            let sf = sf != 0;
            return match opcode {
                0b000000 => Ok(A64Inst::Rbit { rd, rn, sf }),
                0b000001 => Ok(A64Inst::Rev16 { rd, rn, sf }),
                0b000010 => Ok(A64Inst::Rev32 { rd, rn, sf }),
                0b000011 if sf => Ok(A64Inst::Rev64 { rd, rn }),
                0b000100 => Ok(A64Inst::Clz { rd, rn, sf }),
                0b000101 => Ok(A64Inst::Cls { rd, rn, sf }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        // 2-source: bits[23:22]=11, n=0
        if bit23 == 1 && bit22 == 1 && n == 0 && opc == 0b00 {
            let opcode = (inst >> 10) & 0x3F;
            let is_64 = sf != 0;
            return match opcode {
                0b000010 => Ok(A64Inst::Udiv { rd, rn, rm, is_64 }),
                0b000011 => Ok(A64Inst::Sdiv { rd, rn, rm, is_64 }),
                0b001000 => Ok(A64Inst::Lslv { rd, rn, rm, is_64 }),
                0b001001 => Ok(A64Inst::Lsrv { rd, rn, rm, is_64 }),
                0b001010 => Ok(A64Inst::Asrv { rd, rn, rm, is_64 }),
                0b001011 => Ok(A64Inst::Rorv { rd, rn, rm, is_64 }),
                // CRC32 variants
                0b010100 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 0,
                    c: false,
                }),
                0b010101 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 1,
                    c: false,
                }),
                0b010110 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 2,
                    c: false,
                }),
                0b010111 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 3,
                    c: false,
                }),
                0b010000 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 0,
                    c: true,
                }),
                0b010001 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 1,
                    c: true,
                }),
                0b010010 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 2,
                    c: true,
                }),
                0b010011 => Ok(A64Inst::Crc32 {
                    rd,
                    rn,
                    rm,
                    sz: 3,
                    c: true,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        // n=0: conditional select (bits[23:22]=10)
        if bit23 == 1 && bit22 == 0 {
            let cond = ((inst >> 12) & 0xF) as u8;
            let o2 = (inst >> 10) & 1;
            let is_64 = sf != 0;
            return match (opc, o2) {
                (0b00, 0) => Ok(A64Inst::Csel {
                    rd,
                    rn,
                    rm,
                    cond,
                    is_64,
                }),
                (0b00, 1) => Ok(A64Inst::Csinc {
                    rd,
                    rn,
                    rm,
                    cond,
                    is_64,
                }),
                (0b10, 0) => Ok(A64Inst::Csinv {
                    rd,
                    rn,
                    rm,
                    cond,
                    is_64,
                }),
                (0b10, 1) => Ok(A64Inst::Csneg {
                    rd,
                    rn,
                    rm,
                    cond,
                    is_64,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        // Conditional compare: CCMN/CCMP (register/immediate)
        if bit24 == 0 && bit23 == 0 && bit22 == 1 && n == 0 && ((inst >> 29) & 1) == 1 {
            let op = (inst >> 30) & 1;
            let op2 = (inst >> 10) & 0x3;
            let o3 = (inst >> 4) & 1;
            let cond = ((inst >> 12) & 0xF) as u8;
            let nzcv = (inst & 0xF) as u8;
            let sf = sf != 0;

            if o3 == 0 {
                return match (op, op2) {
                    (0, 0b00) => Ok(A64Inst::CcmnReg {
                        rn,
                        rm,
                        nzcv,
                        cond,
                        sf,
                    }),
                    (1, 0b00) => Ok(A64Inst::CcmpReg {
                        rn,
                        rm,
                        nzcv,
                        cond,
                        sf,
                    }),
                    (0, 0b10) => Ok(A64Inst::CcmnImm {
                        rn,
                        imm5: rm,
                        nzcv,
                        cond,
                        sf,
                    }),
                    (1, 0b10) => Ok(A64Inst::CcmpImm {
                        rn,
                        imm5: rm,
                        nzcv,
                        cond,
                        sf,
                    }),
                    _ => Ok(A64Inst::Unimplemented(inst)),
                };
            }
        }

        return Ok(A64Inst::Unimplemented(inst));
    }

    // bit28=0: 0b0101 group

    if bit24 == 1 {
        // Add/Sub (shifted register)
        let s = (inst >> 29) & 1;
        let op_bit = (inst >> 30) & 1;

        // Add/Sub (extended register) uses bit[21]=1 in the same encoding
        // group.  option[2:0] selects UXTB/UXTH/UXTW/UXTX or their signed
        // counterparts, and imm3 supplies the optional left shift.
        if n == 1 {
            let extend = ((inst >> 13) & 0x7) as u8;
            let amount = ((inst >> 10) & 0x7) as u8;
            let is_64 = sf != 0;
            return match (op_bit, s) {
                (0, 0) => Ok(A64Inst::AddExt {
                    rd,
                    rn,
                    rm,
                    extend,
                    amount,
                    is_64,
                }),
                (1, 0) => Ok(A64Inst::SubExt {
                    rd,
                    rn,
                    rm,
                    extend,
                    amount,
                    is_64,
                }),
                (0, 1) => Ok(A64Inst::AddsExt {
                    rd,
                    rn,
                    rm,
                    extend,
                    amount,
                    is_64,
                }),
                (1, 1) => Ok(A64Inst::SubsExt {
                    rd,
                    rn,
                    rm,
                    extend,
                    amount,
                    is_64,
                }),
                _ => Ok(A64Inst::Unimplemented(inst)),
            };
        }

        return match (op_bit, s) {
            (0, 0) => Ok(A64Inst::AddReg {
                rd,
                rn,
                rm,
                shift: shift_type(inst),
                amount: imm6,
                is_64: sf != 0,
            }),
            (1, 0) => Ok(A64Inst::SubReg {
                rd,
                rn,
                rm,
                shift: shift_type(inst),
                amount: imm6,
                is_64: sf != 0,
            }),
            (0, 1) => Ok(A64Inst::AddsReg {
                rd,
                rn,
                rm,
                shift: shift_type(inst),
                amount: imm6,
                is_64: sf != 0,
            }),
            (1, 1) => Ok(A64Inst::SubsReg {
                rd,
                rn,
                rm,
                shift: shift_type(inst),
                amount: imm6,
                is_64: sf != 0,
            }),
            _ => Ok(A64Inst::Unimplemented(inst)),
        };
    }

    // Logical (shifted register): bits[23:22] include ROR (11).
    let width = if sf == 0 { Width::W32 } else { Width::W64 };
    if imm6 >= width.bits() {
        return Ok(A64Inst::Unimplemented(inst));
    }
    let op = match (opc, n) {
        (0b00, 0) => LogicalOp::And,
        (0b00, 1) => LogicalOp::Bic,
        (0b01, 0) => LogicalOp::Orr,
        (0b01, 1) => LogicalOp::Orn,
        (0b10, 0) => LogicalOp::Eor,
        (0b10, 1) => LogicalOp::Eon,
        (0b11, 0) => LogicalOp::Ands,
        (0b11, 1) => LogicalOp::Bics,
        _ => unreachable!("opc and N are two and one bits respectively"),
    };
    Ok(A64Inst::LogicalReg {
        op,
        width,
        rd,
        rn,
        rm,
        shift: shift_type(inst),
        amount: imm6,
    })
}

#[inline]
fn shift_type(inst: u32) -> u8 {
    ((inst >> 22) & 0x3) as u8
}
