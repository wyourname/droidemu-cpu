use super::super::a32_inst::A32Inst;
use crate::error::Result;

/// Decode VFP coprocessor instructions (cp=0b1010 or 0b1011).
///
/// Called from decode_system when coprocessor is 10 (S regs) or 11 (D regs),
/// and from decode_load_store for coprocessor load/store.
pub fn decode_vfp(inst: u32) -> Result<A32Inst> {
    let cp = ((inst >> 8) & 0xF) as u8;
    let is_64 = cp == 0b1011; // cp=11 → D regs, cp=10 → S regs

    // Check bit[4] to distinguish data processing/register transfer from load/store
    if (inst >> 4) & 1 == 0 {
        // VFP data processing: bits[27:24]=1110, bit[4]=0
        decode_vfp_data_proc(inst, is_64)
    } else {
        // VFP register transfer: bits[27:24]=1110, bit[4]=1
        decode_vfp_reg_transfer(inst, is_64)
    }
}

/// Decode VFP memory transfers and the core-pair VMOV encoding class.
///
/// Called from op0=0b110 (coprocessor load/store) path.
pub fn decode_vfp_load_store(inst: u32) -> Result<A32Inst> {
    if inst >> 28 == 0xf {
        return Ok(A32Inst::Unimplemented(inst));
    }
    if inst & 0x0fe0_0fd0 == 0x0c40_0b10 {
        let rt = ((inst >> 12) & 0xf) as u8;
        let rt2 = ((inst >> 16) & 0xf) as u8;
        let dm = (((inst >> 5) & 1) << 4 | (inst & 0xf)) as u8;
        let to_gp = (inst >> 20) & 1 != 0;
        if rt == 15 || rt2 == 15 || (to_gp && rt == rt2) {
            return Ok(A32Inst::Unimplemented(inst));
        }
        return Ok(A32Inst::VfpMovCorePair { dm, rt, rt2, to_gp });
    }

    let cp = ((inst >> 8) & 0xF) as u8;
    if cp != 0b1010 && cp != 0b1011 {
        return Ok(A32Inst::Unimplemented(inst));
    }
    let is_64 = cp == 0b1011;
    let load = (inst >> 20) & 1 != 0;
    let p = (inst >> 24) & 1 != 0;
    let add = (inst >> 23) & 1 != 0;
    let wback = (inst >> 21) & 1 != 0;
    let rn = ((inst >> 16) & 0xF) as u8;
    let imm8 = (inst & 0xFF) as u8;

    let (dd, _, _) = decode_vfp_regs(inst, is_64);

    if p && !wback {
        let imm32 = u32::from(imm8) << 2;
        return if load {
            Ok(A32Inst::VldrVfp {
                dd,
                rn,
                imm32,
                is_64,
                add,
            })
        } else {
            Ok(A32Inst::VstrVfp {
                dd,
                rn,
                imm32,
                is_64,
                add,
            })
        };
    }

    // D-register lists use IA, with optional writeback, or DB with writeback.
    // Odd imm8 belongs to the separate legacy FSTM/FLDM-X encoding class.
    let registers = imm8 >> 1;
    if !is_64
        || !((!p && add) || (p && !add && wback))
        || (rn == 15 && wback)
        || imm8 & 1 != 0
        || registers == 0
        || registers > 16
        || dd + registers > 32
    {
        return Ok(A32Inst::Unimplemented(inst));
    }
    Ok(A32Inst::VfpLoadStoreMultiple {
        dd,
        rn,
        registers,
        load,
        add,
        wback,
    })
}

fn decode_vfp_data_proc(inst: u32, is_64: bool) -> Result<A32Inst> {
    let opc1 = ((inst >> 20) & 0xF) as u8; // bits[23:20]
    let opc2 = ((inst >> 16) & 0xF) as u8; // bits[19:16]

    // Decode register numbers based on single/double precision
    let (dd, dn, dm) = decode_vfp_regs(inst, is_64);

    // D and sz select the destination/precision, not the opcode. Bits[7:4]
    // distinguish the immediate form from comparisons and other unary VFP ops.
    if inst & 0x0fb0_0ef0 == 0x0eb0_0a00 {
        let imm4h = ((inst >> 16) & 0xF) as u8;
        let imm4l = (inst & 0xF) as u8;
        let imm8 = (imm4h << 4) | imm4l;
        return Ok(A32Inst::VfpMovImm { dd, imm8, is_64 });
    }

    if inst & 0x0fbe_0e50 == 0x0eb4_0a40 {
        let zero = inst & (1 << 16) != 0;
        let signaling = inst & (1 << 7) != 0;
        if zero && inst & 0x2f != 0 {
            return Ok(A32Inst::Unimplemented(inst));
        }
        return Ok(match (zero, signaling) {
            (false, false) => A32Inst::VfpCmp { dn: dd, dm, is_64 },
            (false, true) => A32Inst::VfpCmpe { dn: dd, dm, is_64 },
            (true, false) => A32Inst::VfpCmpz { dn: dd, is_64 },
            (true, true) => A32Inst::VfpCmpez { dn: dd, is_64 },
        });
    }

    // Check for VCVT between float formats (opc1[3:1]=0b1011, opc2[3:1]=0b011)
    if (opc1 & 0b1110) == 0b1010 && (opc2 & 0b1110) == 0b0110 {
        let to_64 = (opc2 & 1) == 0; // bit[16]: 0=D←S, 1=S←D
        return Ok(A32Inst::VfpCvtFloatFloat { dd, dm, to_64 });
    }

    // Check for VCVT float<->int (opc1[3:1]=0b1011, opc2[3:1]=0b100 or 0b101)
    if (opc1 & 0b1110) == 0b1010 && (opc2 & 0b1100) == 0b1000 {
        let unsigned = (opc2 & 0b0010) != 0; // bit[17]: 0=signed, 1=unsigned
        return Ok(A32Inst::VfpCvtFloatInt {
            dd,
            dm,
            is_64,
            unsigned,
        });
    }

    // Check for VCVT int->float (opc1[3:1]=0b1011, opc2[3:1]=0b101)
    if (opc1 & 0b1110) == 0b1010 && (opc2 & 0b1110) == 0b1010 {
        let unsigned = (opc2 & 0b0001) == 0; // bit[16]: 0=unsigned, 1=signed
        return Ok(A32Inst::VfpCvtFloatInt {
            dd,
            dm,
            is_64,
            unsigned,
        });
    }

    // Check for VCVT to half-precision
    if (opc1 & 0b1110) == 0b1010 && (opc2 & 0b1110) == 0b1110 {
        return Ok(A32Inst::VfpCvtHalf { dd, dm });
    }

    // Check for VCVT float<->fixed-point
    // opc1[3:1]=0b1011, opc2[3:1]=0b111 (fixed-point encoding)
    if (opc1 & 0b1110) == 0b1010 && (opc2 & 0b1110) == 0b1100 {
        let unsigned = (opc2 & 0b0010) != 0; // bit[17]
        let fb = ((opc2 & 1) << 4) | ((inst & 0xF) as u8); // 5-bit fractional bits
        return Ok(A32Inst::VfpCvtFloatFixedPoint {
            dd,
            dm,
            is_64,
            unsigned,
            fb,
        });
    }

    // Main arithmetic operations: bits[23:20]=opc1
    match opc1 {
        0b0000 => Ok(A32Inst::VfpMul { dd, dn, dm, is_64 }),
        0b0001 => {
            // bit[16]=0: VNMUL, bit[16]=1: VNMUL (negated multiply)
            // Actually: opc2[0]=N flag
            let n = (opc2 & 1) != 0;
            if n {
                // VNMUL = -(dn * dm) — we'll handle as mul + neg
                Ok(A32Inst::VfpMul { dd, dn, dm, is_64 }) // TODO: negate
            } else {
                Ok(A32Inst::VfpMul { dd, dn, dm, is_64 })
            }
        }
        0b0010 => Ok(A32Inst::VfpAdd { dd, dn, dm, is_64 }),
        0b0011 => Ok(A32Inst::VfpSub { dd, dn, dm, is_64 }),
        0b0100 => Ok(A32Inst::VfpDiv { dd, dn, dm, is_64 }),
        0b0101 => {
            // VFNMLA/VFNMLS — fused negated multiply accumulate
            // Treat as multiply for now
            Ok(A32Inst::VfpMul { dd, dn, dm, is_64 })
        }
        0b0110 => {
            // VFMA/VFMS — fused multiply accumulate/subtract
            let n = (opc2 & 1) != 0;
            if n {
                Ok(A32Inst::VfpFms { dd, dn, dm, is_64 })
            } else {
                Ok(A32Inst::VfpFma { dd, dn, dm, is_64 })
            }
        }
        0b0111 => {
            // VFNMA/VFNMS — fused negated multiply accumulate/subtract
            let n = (opc2 & 1) != 0;
            if n {
                Ok(A32Inst::VfpFms { dd, dn, dm, is_64 }) // approximate as FMS
            } else {
                Ok(A32Inst::VfpFma { dd, dn, dm, is_64 }) // approximate as FMA
            }
        }
        0b1000 => {
            // opc2 determines: 0000=VMOV, 0001=VABS, 0010=VNEG, 0011=VSQRT
            match opc2 {
                0b0000 => Ok(A32Inst::VfpMov { dd, dm, is_64 }),
                0b0001 => Ok(A32Inst::VfpAbs { dd, dm, is_64 }),
                0b0010 => Ok(A32Inst::VfpNeg { dd, dm, is_64 }),
                0b0011 => Ok(A32Inst::VfpSqrt { dd, dm, is_64 }),
                _ => Ok(A32Inst::Unimplemented(inst)),
            }
        }
        0b1001 => {
            // opc2 determines comparisons
            match opc2 {
                0b0100 => Ok(A32Inst::VfpCmp { dn, dm, is_64 }),
                0b0101 => Ok(A32Inst::VfpCmpe { dn, dm, is_64 }),
                0b0110 => Ok(A32Inst::VfpCmpz { dn, is_64 }),
                0b0111 => Ok(A32Inst::VfpCmpez { dn, is_64 }),
                _ => Ok(A32Inst::Unimplemented(inst)),
            }
        }
        _ => Ok(A32Inst::Unimplemented(inst)),
    }
}

fn decode_vfp_reg_transfer(inst: u32, is_64: bool) -> Result<A32Inst> {
    let opc1 = ((inst >> 21) & 0x7) as u8; // bits[23:21]
    let opc2 = ((inst >> 5) & 0x7) as u8; // bits[7:5]
    let l = (inst >> 20) & 1;
    let rt = ((inst >> 12) & 0xF) as u8;

    // VMRS/VMSR access FPSCR itself, not S0. Decode their complete
    // coprocessor-transfer patterns before the generic VMOV cases so status
    // flags such as cumulative saturation remain architectural state.
    match inst & 0x0fff_0fff {
        0x0ef1_0a10 => return Ok(A32Inst::Vmrs { rt }),
        0x0ee1_0a10 if rt != 15 => return Ok(A32Inst::Vmsr { rt }),
        0x0ee1_0a10 => return Ok(A32Inst::Unimplemented(inst)),
        _ => {}
    }

    // VFP register numbers
    let (dd, dn, _dm) = decode_vfp_regs(inst, is_64);

    // VMOV between ARM and VFP
    if opc1 == 0 && opc2 == 0 {
        if l == 1 {
            // VMOV Rt, Sn (ARM ← VFP)
            return Ok(A32Inst::VfpMovToGp { rt, dm: dn, is_64 });
        } else {
            // VMOV Sn, Rt (VFP ← ARM)
            return Ok(A32Inst::VfpMovFromGp { dd: dn, rt, is_64 });
        }
    }

    // VMOV between two ARM regs and two S regs (opc1=0b011, opc2=0b000)
    if opc1 == 0b011 && opc2 == 0b000 {
        // TODO: VMOV two ARM <-> two S regs
        return Ok(A32Inst::Unimplemented(inst));
    }

    // VMOV ARM to D reg (64-bit, opc1=0b100)
    if opc1 == 0b100 && l == 0 {
        return Ok(A32Inst::VfpMovFromGp {
            dd,
            rt,
            is_64: true,
        });
    }

    // VMOV D reg to ARM (opc1=0b100, l=1)
    if opc1 == 0b100 && l == 1 {
        return Ok(A32Inst::VfpMovToGp {
            rt,
            dm: dd,
            is_64: true,
        });
    }

    Ok(A32Inst::Unimplemented(inst))
}

/// Decode VFP register numbers from instruction encoding.
///
/// For D registers (is_64=true): Dm = Vm[3:0] | (bit[5] << 4)
/// For S registers (is_64=false): Sd = Vd:D, Sn = Vn:N, Sm = Vm:M.
fn decode_vfp_regs(inst: u32, is_64: bool) -> (u8, u8, u8) {
    if is_64 {
        // D registers: Dd = Vd[3:0] | (bit[22] << 4), Dn = Vn[3:0] | (bit[7] << 4), Dm = Vm[3:0] | (bit[5] << 4)
        let vd = ((inst >> 12) & 0xF) as u8;
        let vn = ((inst >> 16) & 0xF) as u8;
        let vm = (inst & 0xF) as u8;
        let d = ((inst >> 22) & 1) as u8;
        let n = ((inst >> 7) & 1) as u8;
        let m = ((inst >> 5) & 1) as u8;
        let dd = (d << 4) | vd;
        let dn = (n << 4) | vn;
        let dm = (m << 4) | vm;
        (dd, dn, dm)
    } else {
        // The extra S-register bit is the low bit, unlike the D-register encoding.
        let vd = ((inst >> 12) & 0xF) as u8;
        let vn = ((inst >> 16) & 0xF) as u8;
        let vm = (inst & 0xF) as u8;
        let d = ((inst >> 22) & 1) as u8;
        let n = ((inst >> 7) & 1) as u8;
        let m = ((inst >> 5) & 1) as u8;
        let dd = (vd << 1) | d;
        let dn = (vn << 1) | n;
        let dm = (vm << 1) | m;
        (dd, dn, dm)
    }
}

#[cfg(test)]
mod tests {
    use crate::decoder::{A32Inst, decode_a32};

    #[test]
    fn arm_vfp_scalar_memory_decodes_single_and_double_registers() {
        for (opcode, dd, is_64) in [
            (0xed81_0a00, 0, false),
            (0xedc1_0a00, 1, false),
            (0xed81_1a00, 2, false),
            (0xedc1_7a00, 15, false),
            (0xed81_8a00, 16, false),
            (0xedc1_fa00, 31, false),
            (0xed81_0b00, 0, true),
            (0xed81_1b00, 1, true),
            (0xedc1_0b00, 16, true),
            (0xedc1_fb00, 31, true),
        ] {
            assert_eq!(
                decode_a32(opcode).expect("LLVM-confirmed VSTR encoding"),
                A32Inst::VstrVfp {
                    dd,
                    rn: 1,
                    imm32: 0,
                    is_64,
                    add: true,
                }
            );
            assert_eq!(
                decode_a32(opcode | (1 << 20)).expect("LLVM-confirmed VLDR encoding"),
                A32Inst::VldrVfp {
                    dd,
                    rn: 1,
                    imm32: 0,
                    is_64,
                    add: true,
                }
            );
        }
    }

    #[test]
    fn arm_vfp_immediates_decode_precision_sign_and_high_destinations() {
        for (opcode, dd, imm8, is_64) in [
            (0xeeb0_0a04, 0, 0x04, false), // VMOV.F32 S0, #2.5
            (0xeeb1_1a04, 2, 0x14, false), // VMOV.F32 S2, #5.0
            (0xeef8_0a04, 1, 0x84, false), // VMOV.F32 S1, #-2.5
            (0xeef7_0b04, 16, 0x74, true), // VMOV.F64 D16, #1.25
            (0xeef0_1b0e, 17, 0x0e, true), // VMOV.F64 D17, #3.75
            (0xeef8_1b0e, 17, 0x8e, true), // VMOV.F64 D17, #-3.75
        ] {
            assert_eq!(
                decode_a32(opcode).expect("LLVM-confirmed VFP immediate encoding"),
                A32Inst::VfpMovImm { dd, imm8, is_64 }
            );
        }
    }

    #[test]
    fn arm_vfp_comparisons_do_not_alias_immediates() {
        for (opcode, expected) in [
            (
                0xeeb4_0a41,
                A32Inst::VfpCmp {
                    dn: 0,
                    dm: 2,
                    is_64: false,
                },
            ),
            (
                0xeef4_0ae1,
                A32Inst::VfpCmpe {
                    dn: 1,
                    dm: 3,
                    is_64: false,
                },
            ),
            (
                0xeef5_0a40,
                A32Inst::VfpCmpz {
                    dn: 1,
                    is_64: false,
                },
            ),
            (
                0xeef5_0ac0,
                A32Inst::VfpCmpez {
                    dn: 1,
                    is_64: false,
                },
            ),
            (
                0xeef4_0b61,
                A32Inst::VfpCmp {
                    dn: 16,
                    dm: 17,
                    is_64: true,
                },
            ),
            (
                0xeef4_0be1,
                A32Inst::VfpCmpe {
                    dn: 16,
                    dm: 17,
                    is_64: true,
                },
            ),
            (
                0xeef5_0b40,
                A32Inst::VfpCmpz {
                    dn: 16,
                    is_64: true,
                },
            ),
            (
                0xeef5_0bc0,
                A32Inst::VfpCmpez {
                    dn: 16,
                    is_64: true,
                },
            ),
        ] {
            assert_eq!(
                decode_a32(opcode).expect("LLVM-confirmed VFP comparison encoding"),
                expected
            );
        }
        for opcode in [0xeef5_0a41, 0xeef5_0b60] {
            assert_eq!(
                decode_a32(opcode).expect("reserved zero comparison is decoded"),
                A32Inst::Unimplemented(opcode)
            );
        }
    }

    #[test]
    fn arm_vfp_fixture_lists_decode_as_multiple_transfers() {
        for (opcode, rn, load, add, wback) in [
            (0xed2d_8b10, 13, false, false, true),
            (0xecbd_8b10, 13, true, true, true),
            (0xec81_8b10, 1, false, true, false),
            (0xec92_8b10, 2, true, true, false),
        ] {
            assert_eq!(
                decode_a32(opcode).expect("valid A32 VFP list transfer"),
                A32Inst::VfpLoadStoreMultiple {
                    dd: 8,
                    rn,
                    registers: 8,
                    load,
                    add,
                    wback,
                }
            );
        }
    }

    #[test]
    fn arm_vfp_core_pair_moves_decode_both_directions() {
        for (opcode, to_gp) in [(0xec43_2b18, false), (0xec53_2b18, true)] {
            assert_eq!(
                decode_a32(opcode).expect("valid A32 core-pair VMOV"),
                A32Inst::VfpMovCorePair {
                    dm: 8,
                    rt: 2,
                    rt2: 3,
                    to_gp,
                }
            );
        }
    }

    #[test]
    fn unimplemented_vfp_encodings_do_not_alias_scalar_memory() {
        for opcode in [
            0xed2d_8b00, // empty list
            0xed2d_8b22, // more than sixteen D registers
            0xed6d_fb04, // list extends past D31
            0xec2d_8b10, // undefined P=U=0 with writeback
            0xed2f_8b10, // PC writeback
            0xed2d_8b11, // separate legacy FSTM-X class
            0xec43_fb18, // core destination/source is PC
            0xec52_2b18, // both core destinations are R2
            0xec43_2b58, // reserved core-pair opcode bit
            0xfc43_2b18, // unconditional space is not this A32 class
        ] {
            assert_eq!(
                decode_a32(opcode).expect("unsupported VFP encoding is a decoded value"),
                A32Inst::Unimplemented(opcode)
            );
        }
    }
}
