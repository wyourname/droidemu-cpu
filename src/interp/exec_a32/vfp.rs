use crate::callback::MemoryCallbacks;
use crate::decoder::A32Inst;
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::CpuState;

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    mem: &dyn MemoryCallbacks,
) -> Result<Option<ExecResult>> {
    match inst {
        A32Inst::VfpAdd { dd, dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                state.write_dreg(*dd, a + b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                state.write_sreg(*dd, a + b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpSub { dd, dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                state.write_dreg(*dd, a - b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                state.write_sreg(*dd, a - b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpMul { dd, dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                state.write_dreg(*dd, a * b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                state.write_sreg(*dd, a * b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpDiv { dd, dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                state.write_dreg(*dd, a / b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                state.write_sreg(*dd, a / b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpNeg { dd, dm, is_64 } => {
            if *is_64 {
                state.write_dreg(*dd, -state.read_dreg(*dm));
            } else {
                state.write_sreg(*dd, -state.read_sreg(*dm));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpAbs { dd, dm, is_64 } => {
            if *is_64 {
                state.write_dreg(*dd, state.read_dreg(*dm).abs());
            } else {
                state.write_sreg(*dd, state.read_sreg(*dm).abs());
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpSqrt { dd, dm, is_64 } => {
            if *is_64 {
                state.write_dreg(*dd, state.read_dreg(*dm).sqrt());
            } else {
                state.write_sreg(*dd, state.read_sreg(*dm).sqrt());
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpMov { dd, dm, is_64 } => {
            if *is_64 {
                state.write_dreg(*dd, state.read_dreg(*dm));
            } else {
                state.write_sreg(*dd, state.read_sreg(*dm));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpMovImm { dd, imm8, is_64 } => {
            // VFP immediate: bits[7:4]=abcdefgh, value = (-1)^a * (16/2 + bcdefg/2) * 2^(h-3) for double
            // Simplified: reconstruct IEEE754 from imm8
            let a = (*imm8 >> 7) & 1;
            let b = (*imm8 >> 6) & 1;
            let cde = (*imm8 >> 3) & 0x7;
            let fgh = *imm8 & 0x7;
            if *is_64 {
                // Double: sign | exp[10:0] | mantissa[51:0]
                let sign = (a as u64) << 63;
                let exp = (0x3FC | (b as u64)) << 52; // biased exp = 0b01111111100 | b
                let mantissa = ((cde as u64) << 49) | ((fgh as u64) << 46);
                state.write_dreg(*dd, f64::from_bits(sign | exp | mantissa));
            } else {
                // Single: sign | exp[7:0] | mantissa[22:0]
                let sign = (a as u32) << 31;
                let exp = (0x7C | (b as u32)) << 23; // biased exp = 0b01111100 | b
                let mantissa = ((cde as u32) << 20) | ((fgh as u32) << 17);
                state.write_sreg(*dd, f32::from_bits(sign | exp | mantissa));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpMovFromGp { dd, rt, is_64: _ } => {
            let val = state.read_reg(*rt) as u32;
            // Move ARM reg to VFP reg (lower 32 bits)
            let cur = state.read_vreg(*dd);
            state.write_vreg(*dd, (cur & 0xFFFFFFFF00000000) | val as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpMovToGp { rt, dm, is_64: _ } => {
            // Move VFP reg (lower 32 bits) to ARM reg
            let val = state.read_vreg(*dm) as u32;
            state.write_reg(*rt, val as u64);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Vmrs { rt } => {
            if *rt == 15 {
                state.nzcv = state.fpsr & 0xf000_0000;
            } else {
                state.write_reg(*rt, state.fpsr as u64);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Vmsr { rt } => {
            state.fpsr = state.read_reg(*rt) as u32;
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmp { dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                vfp_set_flags_64(state, a, b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                vfp_set_flags_32(state, a, b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmpe { dn, dm, is_64 } => {
            // Same as CMP but signals on NaN
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                vfp_set_flags_64(state, a, b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                vfp_set_flags_32(state, a, b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmpz { dn, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                vfp_set_flags_64(state, a, 0.0);
            } else {
                let a = state.read_sreg(*dn);
                vfp_set_flags_32(state, a, 0.0);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmpez { dn, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                vfp_set_flags_64(state, a, 0.0);
            } else {
                let a = state.read_sreg(*dn);
                vfp_set_flags_32(state, a, 0.0);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCvtFloatFloat { dd, dm, to_64 } => {
            if *to_64 {
                // S → D
                let val = state.read_sreg(*dm) as f64;
                state.write_dreg(*dd, val);
            } else {
                // D → S
                let val = state.read_dreg(*dm) as f32;
                state.write_sreg(*dd, val);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCvtFloatInt {
            dd,
            dm,
            is_64,
            unsigned,
        } => {
            // VCVT: float → int or int → float
            // The direction depends on the encoding; here we handle float→int
            if *is_64 {
                let val = state.read_dreg(*dm);
                if *unsigned {
                    let ival = val as u32;
                    // Store result as float representation of the integer
                    state.write_dreg(*dd, ival as f64);
                } else {
                    let ival = val as i32;
                    state.write_dreg(*dd, ival as f64);
                }
            } else {
                let val = state.read_sreg(*dm);
                if *unsigned {
                    let ival = val as u32;
                    state.write_sreg(*dd, ival as f32);
                } else {
                    let ival = val as i32;
                    state.write_sreg(*dd, ival as f32);
                }
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCvtHalf { dd, dm } => {
            // VCVT between half-precision and single-precision
            // Simplified: S→H stores in lower 16 bits, H→S reads from lower 16 bits
            let val = state.read_sreg(*dm);
            // Approximate: just truncate/expand
            let half = fp32_to_fp16(val);
            state.write_vreg(
                *dd,
                (state.read_vreg(*dd) & 0xFFFFFFFFFFFF0000) | half as u64,
            );
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpFma { dd, dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                let c = state.read_dreg(*dd);
                state.write_dreg(*dd, c + a * b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                let c = state.read_sreg(*dd);
                state.write_sreg(*dd, c + a * b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpFms { dd, dn, dm, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                let c = state.read_dreg(*dd);
                state.write_dreg(*dd, c - a * b);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                let c = state.read_sreg(*dd);
                state.write_sreg(*dd, c - a * b);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCvtFloatFixedPoint {
            dd,
            dm,
            is_64,
            unsigned,
            fb,
        } => {
            // VCVT between float and fixed-point
            // Fixed-point value = integer_value / 2^fb
            let scale = (1u32 << *fb) as f64;
            if *is_64 {
                let raw = state.read_dreg(*dm);
                if *unsigned {
                    let ival = (raw * scale) as u64;
                    state.write_dreg(*dd, ival as f64 / scale);
                } else {
                    let ival = (raw * scale) as i64;
                    state.write_dreg(*dd, ival as f64 / scale);
                }
            } else {
                let raw = state.read_sreg(*dm);
                if *unsigned {
                    let ival = (raw as f64 * scale) as u32;
                    state.write_sreg(*dd, ival as f32 / scale as f32);
                } else {
                    let ival = (raw as f64 * scale) as i32;
                    state.write_sreg(*dd, ival as f32 / scale as f32);
                }
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VldrVfp {
            dd,
            rn,
            imm32,
            is_64,
            add,
        } => {
            let base = state.read_reg(*rn);
            let addr = if *add {
                base.wrapping_add(*imm32 as u64)
            } else {
                base.wrapping_sub(*imm32 as u64)
            };
            if *is_64 {
                let val = mem.read_u64(addr)?;
                state.write_dreg(*dd, f64::from_bits(val));
            } else {
                let val = mem.read_u32(addr)?;
                state.write_sreg(*dd, f32::from_bits(val));
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VstrVfp {
            dd,
            rn,
            imm32,
            is_64,
            add,
        } => {
            let base = state.read_reg(*rn);
            let addr = if *add {
                base.wrapping_add(*imm32 as u64)
            } else {
                base.wrapping_sub(*imm32 as u64)
            };
            if *is_64 {
                mem.write_u64(addr, state.read_dreg(*dd).to_bits())?;
            } else {
                mem.write_u32(addr, state.read_sreg(*dd).to_bits())?;
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::NeonShrImm {
            dd,
            dm,
            element_bits,
            shift,
            unsigned,
            q,
        } => {
            let halves = if *q { 2 } else { 1 };
            for half in 0..halves {
                let source = state.read_vreg(*dm + half);
                let result = neon_shift_right_lanes(source, *element_bits, *shift, *unsigned);
                state.write_vreg(*dd + half, result);
            }
            Ok(Some(ExecResult::Continue))
        }
        _ => Ok(None),
    }
}

fn neon_shift_right_lanes(value: u64, element_bits: u8, shift: u8, unsigned: bool) -> u64 {
    let lane_mask = if element_bits == 64 {
        u64::MAX
    } else {
        (1u64 << element_bits) - 1
    };
    let lane_count = 64 / element_bits as usize;
    let mut result = 0u64;

    for lane in 0..lane_count {
        let offset = lane * element_bits as usize;
        let element = (value >> offset) & lane_mask;
        let shifted = if unsigned {
            element >> shift
        } else if element_bits == 64 {
            ((element as i64) >> shift) as u64
        } else {
            let sign_extended = ((element << (64 - element_bits)) as i64) >> (64 - element_bits);
            (sign_extended >> shift) as u64
        } & lane_mask;
        result |= shifted << offset;
    }
    result
}

fn vfp_set_flags_32(state: &mut CpuState, a: f32, b: f32) {
    if a.is_nan() || b.is_nan() {
        // NaN: N=0, Z=0, C=1, V=1
        state.nzcv = (1 << 29) | (1 << 28);
    } else if a == b {
        // Equal: N=0, Z=1, C=1, V=0
        state.nzcv = (1 << 30) | (1 << 29);
    } else if a < b {
        // Less than: N=1, Z=0, C=0, V=0
        state.nzcv = 1 << 31;
    } else {
        // Greater than: N=0, Z=0, C=1, V=0
        state.nzcv = 1 << 29;
    }
}

fn vfp_set_flags_64(state: &mut CpuState, a: f64, b: f64) {
    if a.is_nan() || b.is_nan() {
        state.nzcv = (1 << 29) | (1 << 28);
    } else if a == b {
        state.nzcv = (1 << 30) | (1 << 29);
    } else if a < b {
        state.nzcv = 1 << 31;
    } else {
        state.nzcv = 1 << 29;
    }
}

fn fp32_to_fp16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mantissa = (bits & 0x7FFFFF) as u32;

    if exp == 0 {
        return sign; // zero
    }
    if exp == 0xFF {
        return sign | 0x7C00 | if mantissa != 0 { 0x0200 } else { 0 }; // inf/NaN
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow to inf
    }
    if new_exp <= 0 {
        return sign; // underflow to zero
    }

    sign | ((new_exp as u16) << 10) | ((mantissa >> 13) as u16)
}
