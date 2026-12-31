use super::helpers::{REG_PC, read_a32_literal_base, read_a32_reg, write_a32_reg};
use crate::callback::MemoryCallbacks;
use crate::decoder::A32Inst;
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::CpuState;

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    mem: &dyn MemoryCallbacks,
    current_pc: u64,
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
            let sign = *imm8 >> 7;
            let repeated = (*imm8 >> 6) & 1;
            let low_exponent = (*imm8 >> 4) & 3;
            let fraction = *imm8 & 0xf;
            if *is_64 {
                let exponent = (u64::from(1 - repeated) << 10)
                    | (u64::from(repeated) * 0x3fc)
                    | u64::from(low_exponent);
                let bits = (u64::from(sign) << 63) | (exponent << 52) | (u64::from(fraction) << 48);
                state.write_dreg(*dd, f64::from_bits(bits));
            } else {
                let exponent = (u32::from(1 - repeated) << 7)
                    | (u32::from(repeated) * 0x7c)
                    | u32::from(low_exponent);
                let bits = (u32::from(sign) << 31) | (exponent << 23) | (u32::from(fraction) << 19);
                state.write_sreg(*dd, f32::from_bits(bits));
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
        A32Inst::VfpMovCorePair { dm, rt, rt2, to_gp } => {
            if *to_gp {
                let value = state.read_vreg(*dm);
                write_a32_reg(state, *rt, u64::from(value as u32));
                write_a32_reg(state, *rt2, value >> 32);
            } else {
                let low = read_a32_reg(state, *rt, current_pc) as u32;
                let high = read_a32_reg(state, *rt2, current_pc) as u32;
                state.write_vreg(*dm, u64::from(low) | (u64::from(high) << 32));
            }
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
                vfp_set_flags_64(state, a, b, false);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                vfp_set_flags_32(state, a, b, false);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmpe { dn, dm, is_64 } => {
            // Same as CMP but signals on NaN
            if *is_64 {
                let a = state.read_dreg(*dn);
                let b = state.read_dreg(*dm);
                vfp_set_flags_64(state, a, b, true);
            } else {
                let a = state.read_sreg(*dn);
                let b = state.read_sreg(*dm);
                vfp_set_flags_32(state, a, b, true);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmpz { dn, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                vfp_set_flags_64(state, a, 0.0, false);
            } else {
                let a = state.read_sreg(*dn);
                vfp_set_flags_32(state, a, 0.0, false);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpCmpez { dn, is_64 } => {
            if *is_64 {
                let a = state.read_dreg(*dn);
                vfp_set_flags_64(state, a, 0.0, true);
            } else {
                let a = state.read_sreg(*dn);
                vfp_set_flags_32(state, a, 0.0, true);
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
            let base = if *rn == REG_PC {
                read_a32_literal_base(state, current_pc)
            } else {
                read_a32_reg(state, *rn, current_pc)
            } as u32;
            let addr = if *add {
                base.wrapping_add(*imm32)
            } else {
                base.wrapping_sub(*imm32)
            };
            if *is_64 {
                let val = mem.read_u64(u64::from(addr))?;
                state.write_dreg(*dd, f64::from_bits(val));
            } else {
                let val = mem.read_u32(u64::from(addr))?;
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
            let base = read_a32_reg(state, *rn, current_pc) as u32;
            let addr = if *add {
                base.wrapping_add(*imm32)
            } else {
                base.wrapping_sub(*imm32)
            };
            if *is_64 {
                mem.write_u64(u64::from(addr), state.read_dreg(*dd).to_bits())?;
            } else {
                mem.write_u32(u64::from(addr), state.read_sreg(*dd).to_bits())?;
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::VfpLoadStoreMultiple {
            dd,
            rn,
            registers,
            load,
            add,
            wback,
        } => {
            let base = read_a32_reg(state, *rn, current_pc) as u32;
            let bytes = u32::from(*registers) * 8;
            let new_base = if *add {
                base.wrapping_add(bytes)
            } else {
                base.wrapping_sub(bytes)
            };
            let start = if *add { base } else { new_base };
            if *load {
                let mut values = [0u64; 16];
                for index in 0..*registers {
                    let address = start.wrapping_add(u32::from(index) * 8);
                    values[usize::from(index)] = mem.read_u64(u64::from(address))?;
                }
                for index in 0..*registers {
                    state.write_vreg(*dd + index, values[usize::from(index)]);
                }
            } else {
                for index in 0..*registers {
                    let address = start.wrapping_add(u32::from(index) * 8);
                    mem.write_u64(u64::from(address), state.read_vreg(*dd + index))?;
                }
            }
            if *wback {
                write_a32_reg(state, *rn, u64::from(new_base));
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

fn vfp_set_flags_32(state: &mut CpuState, a: f32, b: f32, signal_all_nans: bool) {
    let flags = if a.is_nan() || b.is_nan() {
        (1 << 29) | (1 << 28)
    } else if a == b {
        (1 << 30) | (1 << 29)
    } else if a < b {
        1 << 31
    } else {
        1 << 29
    };
    state.fpsr = (state.fpsr & 0x0fff_ffff) | flags;
    if (a.is_nan() && (signal_all_nans || a.to_bits() & (1 << 22) == 0))
        || (b.is_nan() && (signal_all_nans || b.to_bits() & (1 << 22) == 0))
    {
        state.fpsr |= 1;
    }
}

fn vfp_set_flags_64(state: &mut CpuState, a: f64, b: f64, signal_all_nans: bool) {
    let flags = if a.is_nan() || b.is_nan() {
        (1 << 29) | (1 << 28)
    } else if a == b {
        (1 << 30) | (1 << 29)
    } else if a < b {
        1 << 31
    } else {
        1 << 29
    };
    state.fpsr = (state.fpsr & 0x0fff_ffff) | flags;
    if (a.is_nan() && (signal_all_nans || a.to_bits() & (1 << 51) == 0))
        || (b.is_nan() && (signal_all_nans || b.to_bits() & (1 << 51) == 0))
    {
        state.fpsr |= 1;
    }
}

fn fp32_to_fp16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x7FFFFF;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_a32;
    use crate::error::CpuError;
    use crate::interp::exec_a32::{execute_normalized_a32, normalize_a32};
    use std::cell::RefCell;
    use std::ops::Range;

    const BASE: u64 = 0xbffe_ea00;

    struct ArrayMemory {
        bytes: RefCell<[u8; 128]>,
    }

    impl ArrayMemory {
        fn new() -> Self {
            Self {
                bytes: RefCell::new([0; 128]),
            }
        }

        fn range(&self, addr: u64, size: usize) -> Result<Range<usize>> {
            if !(BASE..=BASE + 128).contains(&addr) || size as u64 > BASE + 128 - addr {
                return Err(CpuError::MemoryFault {
                    addr,
                    msg: "outside mapped array memory".to_string(),
                });
            }
            let offset = (addr - BASE) as usize;
            Ok(offset..offset + size)
        }
    }

    impl MemoryCallbacks for ArrayMemory {
        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> Result<()> {
            let range = self.range(addr, buf.len())?;
            buf.copy_from_slice(&self.bytes.borrow()[range]);
            Ok(())
        }

        fn write_bytes(&self, addr: u64, buf: &[u8]) -> Result<()> {
            let range = self.range(addr, buf.len())?;
            self.bytes.borrow_mut()[range].copy_from_slice(buf);
            Ok(())
        }
    }

    fn execute_opcode(
        state: &mut CpuState,
        memory: &ArrayMemory,
        opcode: u32,
        pc: u64,
    ) -> Result<ExecResult> {
        let (cond, inst, group) = normalize_a32(decode_a32(opcode)?);
        execute_normalized_a32(state, cond, &inst, group, memory, pc)
    }

    #[test]
    fn arm_vfp_single_memory_preserves_every_other_register_and_lane() {
        let memory = ArrayMemory::new();
        for (store, reg) in [
            (0xed81_0a00, 0),
            (0xedc1_0a00, 1),
            (0xed81_1a00, 2),
            (0xedc1_7a00, 15),
            (0xed81_8a00, 16),
            (0xedc1_fa00, 31),
        ] {
            let mut state = CpuState {
                nzcv: 0x9000_0000,
                fpsr: 0x0800_0410,
                ..Default::default()
            };
            for (index, value) in state.vregs.iter_mut().enumerate() {
                *value = [0x1234_5678_0000_0000 | index as u64, 0xfeed_face_dead_beef];
            }
            state.regs[1] = BASE;
            state.write_sreg(reg, -0.0);
            let mut expected = state.vregs;
            execute_opcode(&mut state, &memory, store, 0x7180_0000)
                .expect("VSTR reads the encoded S register");
            assert_eq!(
                memory.read_u32(BASE).expect("stored bits"),
                (-0.0f32).to_bits()
            );
            assert_eq!(state.vregs, expected);

            memory
                .write_u32(BASE, 42.0f32.to_bits())
                .expect("load input");
            execute_opcode(&mut state, &memory, store | (1 << 20), 0x7180_0004)
                .expect("VLDR writes the encoded S register");
            expected[usize::from(reg)][0] = 0x1234_5678_0000_0000 | u64::from(42.0f32.to_bits());
            assert_eq!(state.vregs, expected);
            assert_eq!(state.regs[1], BASE);
            assert_eq!((state.nzcv, state.fpsr), (0x9000_0000, 0x0800_0410));
        }
    }

    #[test]
    fn arm_vfp_immediates_expand_exact_single_and_double_bits() {
        let memory = ArrayMemory::new();
        let mut state = CpuState {
            nzcv: 0x9000_0000,
            fpsr: 0x0800_0410,
            ..Default::default()
        };
        for (opcode, reg, expected) in [
            (0xeeb0_0a04, 0, 2.5f32),
            (0xeeb1_1a04, 2, 5.0f32),
            (0xeef8_0a04, 1, -2.5f32),
        ] {
            state.write_vreg(reg, 0x1234_5678_0000_0000);
            execute_opcode(&mut state, &memory, opcode, 0x7180_0000)
                .expect("VMOV immediate expands its exact single-precision bits");
            assert_eq!(state.read_sreg(reg).to_bits(), expected.to_bits());
            assert_eq!(state.read_vreg(reg) >> 32, 0x1234_5678);
        }
        for (opcode, reg, expected) in [
            (0xeef7_0b04, 16, 1.25f64),
            (0xeef0_1b0e, 17, 3.75f64),
            (0xeef8_1b0e, 17, -3.75f64),
        ] {
            execute_opcode(&mut state, &memory, opcode, 0x7180_0000)
                .expect("VMOV immediate expands its exact double-precision bits");
            assert_eq!(state.read_dreg(reg).to_bits(), expected.to_bits());
        }
        assert_eq!(state.nzcv, 0x9000_0000);
        assert_eq!(state.fpsr, 0x0800_0410);
    }

    #[test]
    fn arm_vfp_comparisons_preserve_fpscr_until_vmrs() {
        let memory = ArrayMemory::new();
        let preserved = 0x0800_0410;
        for (a, b, flags) in [
            (2.5f64, 5.0f64, 0x8000_0000),
            (5.0f64, 5.0f64, 0x6000_0000),
            (5.0f64, 2.5f64, 0x2000_0000),
        ] {
            for (opcode, is_64) in [(0xeeb4_0a41, false), (0xeef4_0b61, true)] {
                let mut state = CpuState {
                    nzcv: 0x9000_0000,
                    fpsr: preserved | 0xf000_0000,
                    ..Default::default()
                };
                if is_64 {
                    state.write_dreg(16, a);
                    state.write_dreg(17, b);
                } else {
                    state.write_sreg(0, a as f32);
                    state.write_sreg(2, b as f32);
                }
                execute_opcode(&mut state, &memory, opcode, 0x7180_0000)
                    .expect("VCMP writes FPSCR comparison flags");
                assert_eq!(state.fpsr, preserved | flags);
                assert_eq!(state.nzcv, 0x9000_0000);
                execute_opcode(&mut state, &memory, 0xeef1_fa10, 0x7180_0004)
                    .expect("VMRS copies FPSCR NZCV to APSR");
                assert_eq!(state.nzcv, flags);
                assert_eq!(state.fpsr, preserved | flags);
            }
        }
        for (opcode, is_64, signaling) in [
            (0xeef5_0a40, false, false),
            (0xeef5_0ac0, false, true),
            (0xeef5_0b40, true, false),
            (0xeef5_0bc0, true, true),
        ] {
            let mut state = CpuState {
                fpsr: preserved,
                nzcv: 0x9000_0000,
                ..Default::default()
            };
            if is_64 {
                state.write_dreg(16, -3.75);
            } else {
                state.write_sreg(1, -2.5);
            }
            execute_opcode(&mut state, &memory, opcode, 0x7180_0000)
                .expect("VCMP/VCMPE zero variants compare against zero");
            assert_eq!(state.fpsr, preserved | 0x8000_0000);
            if is_64 {
                state.write_dreg(16, f64::NAN);
            } else {
                state.write_sreg(1, f32::NAN);
            }
            execute_opcode(&mut state, &memory, opcode, 0x7180_0004)
                .expect("unordered comparisons retain cumulative exception state");
            assert_eq!(state.fpsr, preserved | 0x3000_0000 | u32::from(signaling));
            assert_eq!(state.nzcv, 0x9000_0000);
        }
    }

    #[test]
    fn arm_vfp_fixture_lists_restore_all_d_registers_and_stack() {
        let memory = ArrayMemory::new();
        let mut state = CpuState {
            sp: BASE + 128,
            ..Default::default()
        };
        state.regs[13] = 0xdead_0000;
        let expected = [0x808u64, 0x809, 0x80a, 0x80b, 0x80c, 0x80d, 0x80e, 0x80f];
        for (index, value) in expected.iter().enumerate() {
            state.write_vreg(8 + index as u8, *value);
        }

        execute_opcode(&mut state, &memory, 0xed2d_8b10, 0x7180_000c)
            .expect("VPUSH stores the complete D-register list");
        assert_eq!(state.sp, BASE + 64);
        for (index, value) in expected.iter().enumerate() {
            assert_eq!(
                memory
                    .read_u64(BASE + 64 + index as u64 * 8)
                    .expect("VPUSH wrote mapped list memory"),
                *value
            );
            state.write_vreg(8 + index as u8, 0);
        }
        execute_opcode(&mut state, &memory, 0xecbd_8b10, 0x7180_0010)
            .expect("VPOP restores the complete D-register list");
        assert_eq!(state.sp, BASE + 128);
        assert_eq!(state.regs[13], 0xdead_0000);

        state.regs[1] = BASE;
        state.regs[2] = BASE;
        execute_opcode(&mut state, &memory, 0xec81_8b10, 0x7180_0014)
            .expect("VSTMIA stores without base writeback");
        for index in 8..16 {
            state.write_vreg(index, 0);
        }
        execute_opcode(&mut state, &memory, 0xec92_8b10, 0x7180_0018)
            .expect("VLDMIA loads without base writeback");
        assert_eq!((state.regs[1], state.regs[2]), (BASE, BASE));
        for (index, value) in expected.iter().enumerate() {
            assert_eq!(state.read_vreg(8 + index as u8), *value);
        }
    }

    #[test]
    fn arm_vfp_core_pair_moves_round_trip_raw_bits() {
        let memory = ArrayMemory::new();
        let mut state = CpuState::default();
        state.regs[2] = 0xfedc_ba98;
        state.regs[3] = 0x7654_3210;
        execute_opcode(&mut state, &memory, 0xec43_2b18, 0x7180_0000)
            .expect("VMOV combines both core register words");
        assert_eq!(state.read_vreg(8), 0x7654_3210_fedc_ba98);
        state.regs[2] = u64::MAX;
        state.regs[3] = u64::MAX;
        execute_opcode(&mut state, &memory, 0xec53_2b18, 0x7180_0004)
            .expect("VMOV writes both zero-extended core words");
        assert_eq!((state.regs[2], state.regs[3]), (0xfedc_ba98, 0x7654_3210));
        assert!(matches!(
            execute_opcode(&mut state, &memory, 0xec52_2b18, 0x7180_0008),
            Err(CpuError::Unimplemented(_))
        ));
    }

    #[test]
    fn arm_vfp_scalar_memory_uses_architectural_sp_and_pc() {
        let memory = ArrayMemory::new();
        let mut state = CpuState {
            sp: BASE + 128,
            ..Default::default()
        };
        state.regs[13] = 0xdead_0000;
        state.regs[15] = 0xdead_1000;
        state.write_vreg(8, 0x1234_5678_9abc_def0);
        execute_opcode(&mut state, &memory, 0xed0d_8b02, 0x7180_0000)
            .expect("VSTR uses SP rather than the unused R13 slot");
        assert_eq!(
            memory
                .read_u64(BASE + 120)
                .expect("scalar store target is mapped"),
            0x1234_5678_9abc_def0
        );
        state.write_vreg(8, 0);
        execute_opcode(&mut state, &memory, 0xed1d_8b02, 0x7180_0004)
            .expect("VLDR uses SP rather than the unused R13 slot");
        assert_eq!(state.read_vreg(8), 0x1234_5678_9abc_def0);
        assert_eq!(state.sp, BASE + 128);

        memory
            .write_u64(BASE + 20, 0xfedc_ba98_7654_3210)
            .expect("literal data is mapped");
        execute_opcode(&mut state, &memory, 0xed9f_8b01, BASE + 8)
            .expect("VLDR literal uses the current architectural PC");
        assert_eq!(state.read_vreg(8), 0xfedc_ba98_7654_3210);
        state.sp = BASE;
        assert!(matches!(
            execute_opcode(&mut state, &memory, 0xed0d_8b02, 0x7180_0008),
            Err(CpuError::MemoryFault { addr, .. }) if addr == BASE - 8
        ));
        assert_eq!(state.sp, BASE);
    }
}
