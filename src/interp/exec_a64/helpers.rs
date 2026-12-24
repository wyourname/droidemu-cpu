use crate::state::CpuState;

/// Read an A64 general-purpose register where register 31 is XZR/WZR.
#[inline(always)]
pub fn read_gp(state: &CpuState, reg: u8) -> u64 {
    if reg <= 30 {
        state.regs[reg as usize]
    } else {
        0
    }
}

/// Write an A64 general-purpose register where register 31 is XZR/WZR.
#[inline(always)]
pub fn write_gp(state: &mut CpuState, reg: u8, value: u64) {
    if reg <= 30 {
        state.regs[reg as usize] = value;
    }
}

/// Read an A64 register operand where register 31 denotes SP.
#[inline(always)]
pub fn read_gp_or_sp(state: &CpuState, reg: u8) -> u64 {
    match reg {
        0..=30 => state.regs[reg as usize],
        31 => state.sp,
        _ => 0,
    }
}

/// Write an A64 register operand where register 31 denotes SP.
#[inline(always)]
pub fn write_gp_or_sp(state: &mut CpuState, reg: u8, value: u64) {
    match reg {
        0..=30 => state.regs[reg as usize] = value,
        31 => state.sp = value,
        _ => {}
    }
}

/// Apply a 64-bit shift operation to a value.
#[inline(always)]
pub fn apply_shift(val: u64, shift_type: u8, amount: u8) -> u64 {
    let amount = (amount & 63) as u32;
    match shift_type {
        0 => val.wrapping_shl(amount),                 // LSL
        1 => val.wrapping_shr(amount),                 // LSR
        2 => (val as i64).wrapping_shr(amount) as u64, // ASR
        3 => val.rotate_right(amount),                 // ROR
        _ => val,
    }
}

/// Apply a 32-bit shift operation to a value.
#[inline(always)]
pub fn apply_shift_32(val: u32, shift_type: u8, amount: u8) -> u32 {
    let amount = (amount & 31) as u32;
    match shift_type {
        0 => val.wrapping_shl(amount),                 // LSL
        1 => val.wrapping_shr(amount),                 // LSR
        2 => (val as i32).wrapping_shr(amount) as u32, // ASR
        3 => val.rotate_right(amount),                 // ROR
        _ => val,
    }
}

/// Apply an extend operation to a value.
#[inline(always)]
pub fn apply_extend(val: u64, extend_type: u8, amount: u8) -> u64 {
    let extended = match extend_type {
        0b000 => val as u8 as u64,                // UXTB
        0b001 => val as u16 as u64,               // UXTH
        0b010 => val as u32 as u64,               // UXTW
        0b011 => val,                             // UXTX
        0b100 => val as u8 as i8 as i64 as u64,   // SXTB
        0b101 => val as u16 as i16 as i64 as u64, // SXTH
        0b110 => val as u32 as i32 as i64 as u64, // SXTW
        0b111 => val,                             // SXTX
        _ => val,
    };
    extended.wrapping_shl(amount as u32)
}
