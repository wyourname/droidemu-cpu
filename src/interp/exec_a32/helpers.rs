use crate::state::CpuState;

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

/// Apply barrel shifter operation to a value.
/// shift_type: 0=LSL, 1=LSR, 2=ASR, 3=ROR
#[inline(always)]
pub fn apply_shift(val: u32, shift_type: u8, shift_imm: u8) -> u32 {
    match shift_type {
        0 => val.wrapping_shl(shift_imm as u32),
        1 => {
            if shift_imm == 0 {
                0
            } else {
                val.wrapping_shr(shift_imm as u32)
            }
        }
        2 => {
            if shift_imm == 0 {
                if val & (1 << 31) != 0 { 0xFFFFFFFF } else { 0 }
            } else {
                ((val as i32) >> shift_imm) as u32
            }
        }
        3 => {
            if shift_imm == 0 {
                val.rotate_right(1)
            } else {
                val.rotate_right(shift_imm as u32)
            }
        }
        _ => val,
    }
}

/// ARM32 addressing mode 1: Data processing operand 2 (immediate)
#[inline(always)]
pub fn decode_arm_imm(val: u32, rotate: u8) -> u32 {
    val.rotate_right((rotate as u32) * 2)
}

/// ARM32 addressing mode 2/3: Load/store address calculation
#[inline(always)]
pub fn calc_ldr_addr(rn_val: u64, imm: i32, p: bool, u: bool, w: bool) -> (u64, u64) {
    let offset = imm.unsigned_abs() as u64;
    let base = if u {
        rn_val.wrapping_add(offset)
    } else {
        rn_val.wrapping_sub(offset)
    };
    if p {
        let addr = base;
        let new_base = if w { addr } else { rn_val };
        (addr, new_base)
    } else {
        let addr = rn_val;
        let new_base = base;
        (addr, new_base)
    }
}
