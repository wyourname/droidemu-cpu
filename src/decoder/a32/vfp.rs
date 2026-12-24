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

/// Decode VFP load/store (VLDR/VSTR).
///
/// Called from op0=0b110 (coprocessor load/store) path.
pub fn decode_vfp_load_store(inst: u32) -> Result<A32Inst> {
    let cp = ((inst >> 8) & 0xF) as u8;
    if cp != 0b1010 && cp != 0b1011 {
        return Ok(A32Inst::Unimplemented(inst));
    }
    let is_64 = cp == 0b1011;
    let l = (inst >> 20) & 1;
    let u = (inst >> 23) & 1; // up/down (add/subtract offset)
    let rn = ((inst >> 16) & 0xF) as u8;
    let imm8 = (inst & 0xFF) as u32;
    let offset = imm8 << 2;

    // Register encoding for VFP: bit[8]=0 for S regs
    let dd: u8;
    if is_64 {
        let vd = ((inst >> 12) & 0xF) as u8;
        let d = ((inst >> 22) & 1) as u8;
        dd = (d << 4) | vd;
    } else {
        let vd = ((inst >> 12) & 0xF) as u8;
        let d = ((inst >> 22) & 1) as u8;
        dd = (d << 4) | vd;
    }

    if l == 1 {
        Ok(A32Inst::VldrVfp {
            dd,
            rn,
            imm32: offset,
            is_64,
            add: u == 1,
        })
    } else {
        Ok(A32Inst::VstrVfp {
            dd,
            rn,
            imm32: offset,
            is_64,
            add: u == 1,
        })
    }
}

fn decode_vfp_data_proc(inst: u32, is_64: bool) -> Result<A32Inst> {
    let opc1 = ((inst >> 20) & 0xF) as u8; // bits[23:20]
    let opc2 = ((inst >> 16) & 0xF) as u8; // bits[19:16]

    // Decode register numbers based on single/double precision
    let (dd, dn, dm) = decode_vfp_regs(inst, is_64);

    // Check for VMOV immediate (opc1[3:1]=0b1011, opc2[3]=0)
    if (opc1 & 0b1110) == 0b1010 && (opc2 & 0b1000) == 0 {
        // VMOV immediate
        let imm4h = ((inst >> 16) & 0xF) as u8;
        let imm4l = (inst & 0xF) as u8;
        let imm8 = (imm4h << 4) | imm4l;
        return Ok(A32Inst::VfpMovImm { dd, imm8, is_64 });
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
/// For S registers (is_64=false): Sm = Vm[4:0] = Vd[3:0] | (bit[22] << 4)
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
        // S registers: Sd = Vd[3:0] | (bit[22] << 4), Sn = Vn[3:0] | (bit[7] << 4), Sm = Vm[3:0] | (bit[5] << 4)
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
    }
}
