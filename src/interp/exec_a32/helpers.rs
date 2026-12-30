use crate::ir::Width;
use crate::state::{C_FLAG, CpuState, V_FLAG};

/// ARM32 register constants
pub const REG_SP: u8 = 13;
pub const REG_LR: u8 = 14;
pub const REG_PC: u8 = 15;

/// Read an AArch32 register using the architectural PC value.
///
/// Reading R15 returns the address of the current instruction plus 8 in ARM
/// state or plus 4 in Thumb state.  Thumb does not implicitly align this
/// value; instructions such as literal loads and ADR apply `Align(PC, 4)` as
/// part of their own semantics.
#[inline(always)]
pub fn read_a32_reg(state: &CpuState, reg: u8, current_pc: u64) -> u64 {
    match reg {
        0..=12 => state.regs[reg as usize],
        REG_SP => state.sp,
        REG_LR => state.regs[14],
        REG_PC => {
            let pipeline = if state.thumb_mode { 4 } else { 8 };
            current_pc.wrapping_add(pipeline)
        }
        _ => 0,
    }
}

/// Return the PC base used by AArch32 literal-addressing instructions.
#[inline(always)]
pub fn read_a32_literal_base(state: &CpuState, current_pc: u64) -> u64 {
    let pc = read_a32_reg(state, REG_PC, current_pc);
    if state.thumb_mode { pc & !3 } else { pc }
}

/// Write ARM32 register (R0-R15). Writing to R15/PC updates the PC.
#[inline(always)]
pub fn write_a32_reg(state: &mut CpuState, reg: u8, value: u64) {
    match reg {
        0..=12 => state.regs[reg as usize] = value,
        REG_SP => state.sp = value,
        REG_LR => state.regs[14] = value,
        REG_PC => {
            state.thumb_mode = value & 1 != 0;
            state.pc = value & !1;
        }
        _ => {}
    }
}

/// Apply an immediate shift where the caller does not consume Carry.
/// RRX users must supply the guest C bit to `shift_imm_c` instead.
#[inline(always)]
pub fn apply_shift(val: u32, shift_type: u8, shift_imm: u8) -> u32 {
    shift_imm_c(val, shift_type, shift_imm, false).0
}

/// Immediate zero has instruction-specific meaning: LSR/ASR #32 or RRX.
#[inline]
pub fn shift_imm_c(value: u32, kind: u8, amount: u8, carry: bool) -> (u32, bool) {
    match (kind, amount) {
        (0, 0) => (value, carry),
        (1 | 2, 0) => shift_reg_c(value, kind, 32, carry),
        (3, 0) => ((u32::from(carry) << 31) | (value >> 1), value & 1 != 0),
        _ => shift_reg_c(value, kind, amount, carry),
    }
}

/// Register shift counts are architectural bytes, not x86's masked counts.
#[inline]
pub fn shift_reg_c(value: u32, kind: u8, amount: u8, carry: bool) -> (u32, bool) {
    if amount == 0 {
        return (value, carry);
    }
    match kind {
        0 if amount < 32 => (value << amount, value & (1 << (32 - amount)) != 0),
        0 if amount == 32 => (0, value & 1 != 0),
        0 => (0, false),
        1 if amount < 32 => (value >> amount, value & (1 << (amount - 1)) != 0),
        1 if amount == 32 => (0, value >> 31 != 0),
        1 => (0, false),
        2 if amount < 32 => (
            ((value as i32) >> amount) as u32,
            value & (1 << (amount - 1)) != 0,
        ),
        2 => (((value as i32) >> 31) as u32, value >> 31 != 0),
        3 => {
            let result = value.rotate_right(u32::from(amount));
            (result, result >> 31 != 0)
        }
        _ => unreachable!("decoded A32 shift kind"),
    }
}

/// ARM32 multiply and logical instructions only write a subset of NZCV.
#[inline]
pub fn set_nz_flags(state: &mut CpuState, result: u64, width: Width) {
    let result = width.truncate(result);
    state.nzcv = (state.nzcv & (C_FLAG | V_FLAG))
        | (((result >> (width.bits() - 1)) as u32) << 31)
        | (u32::from(result == 0) << 30);
}

#[inline]
pub fn set_nzc_flags(state: &mut CpuState, result: u32, carry: bool) {
    set_nz_flags(state, u64::from(result), Width::W32);
    state.nzcv = (state.nzcv & !C_FLAG) | (u32::from(carry) << 29);
}

/// ARM AddWithCarry, used directly by ADC and with complemented RHS by SBC.
#[inline]
pub fn add_with_carry(lhs: u32, rhs: u32, carry: bool) -> (u32, u32) {
    let wide = u64::from(lhs) + u64::from(rhs) + u64::from(carry);
    let result = wide as u32;
    let signed = i64::from(lhs as i32) + i64::from(rhs as i32) + i64::from(carry);
    let flags = (result & 0x8000_0000)
        | (u32::from(result == 0) << 30)
        | (u32::from(wide >> 32 != 0) << 29)
        | (u32::from(signed != i64::from(result as i32)) << 28);
    (result, flags)
}

/// ARM32 addressing mode 1: Data processing operand 2 (immediate)
#[inline(always)]
pub fn decode_arm_imm(val: u32, rotate: u8) -> u32 {
    val.rotate_right((rotate as u32) * 2)
}

/// ARM32 addressing mode 2/3: Load/store address calculation
#[inline(always)]
pub fn calc_ldr_addr(rn_val: u64, imm: i32, p: bool, u: bool, w: bool) -> (u64, u64) {
    calc_reg_addr(rn_val, imm.unsigned_abs(), p, u, w)
}

/// Register offsets are unsigned bit patterns and arithmetic wraps at 32 bits.
#[inline(always)]
pub fn calc_reg_addr(rn_val: u64, offset: u32, p: bool, u: bool, w: bool) -> (u64, u64) {
    let rn_val = rn_val as u32;
    let base = if u {
        rn_val.wrapping_add(offset)
    } else {
        rn_val.wrapping_sub(offset)
    };
    if p {
        let addr = base;
        let new_base = if w { addr } else { rn_val };
        (u64::from(addr), u64::from(new_base))
    } else {
        let addr = rn_val;
        let new_base = base;
        (u64::from(addr), u64::from(new_base))
    }
}
