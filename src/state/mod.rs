mod bitmask;
mod flags;

pub use flags::*;

/// Architectural local exclusive monitor with stable C layout for native JIT access.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExclusiveMonitor {
    /// Monitored guest address (meaningful only when `valid != 0`).
    pub addr: u64,
    /// Value observed when the exclusive reservation was armed.
    pub value: u64,
    /// Non-zero when a reservation is active.
    pub valid: u32,
}

impl ExclusiveMonitor {
    pub const EMPTY: Self = Self {
        addr: 0,
        value: 0,
        valid: 0,
    };

    #[inline(always)]
    pub fn set(&mut self, addr: u64, value: u64) {
        self.addr = addr;
        self.value = value;
        self.valid = 1;
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.valid = 0;
    }

    #[inline(always)]
    pub fn is_valid(&self) -> bool {
        self.valid != 0
    }

    #[inline(always)]
    pub fn matches_addr(&self, addr: u64) -> Option<u64> {
        (self.valid != 0 && self.addr == addr).then_some(self.value)
    }
}

/// Guest CPU architectural state with stable C layout for native JIT access.
#[repr(C)]
pub struct CpuState {
    /// General-purpose registers X0-X30 (64-bit each).
    pub regs: [u64; 31],
    /// Stack pointer.
    pub sp: u64,
    /// Program counter.
    pub pc: u64,
    /// NZCV flags (bits 31:28 of PSTATE).
    pub nzcv: u32,
    /// Floating-point control register.
    pub fpcr: u32,
    /// Floating-point status register.
    pub fpsr: u32,
    /// System registers.
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    /// SIMD/FP registers V0-V31 (128-bit each, stored as two u64).
    pub vregs: [[u64; 2]; 32],
    /// Exclusive monitor state.
    pub exclusive: ExclusiveMonitor,
    /// Whether execution is halted.
    pub halted: bool,
    /// ARM32 Thumb mode flag.
    pub thumb_mode: bool,
    /// ARM32 Thumb ITSTATE. Bits `[7:4]` hold the current condition and bits
    /// `[4:0]` shift as each instruction in the block completes.
    pub itstate: u8,
    /// ARM32 CPSR bits other than NZCV, T and ITSTATE, preserved across flag updates.
    pub cpsr_extra: u32,
}

impl Default for CpuState {
    fn default() -> Self {
        Self {
            regs: [0u64; 31],
            sp: 0,
            pc: 0,
            nzcv: 0,
            fpcr: 0,
            fpsr: 0,
            tpidr_el0: 0,
            tpidrro_el0: 0,
            vregs: [[0u64; 2]; 32],
            exclusive: ExclusiveMonitor::EMPTY,
            halted: false,
            thumb_mode: false,
            itstate: 0,
            cpsr_extra: 0,
        }
    }
}

impl Clone for CpuState {
    fn clone(&self) -> Self {
        Self {
            regs: self.regs,
            sp: self.sp,
            pc: self.pc,
            nzcv: self.nzcv,
            fpcr: self.fpcr,
            fpsr: self.fpsr,
            tpidr_el0: self.tpidr_el0,
            tpidrro_el0: self.tpidrro_el0,
            vregs: self.vregs,
            exclusive: self.exclusive,
            halted: self.halted,
            thumb_mode: self.thumb_mode,
            itstate: self.itstate,
            cpsr_extra: self.cpsr_extra,
        }
    }
}

/// Saved CPU context snapshot.
#[derive(Clone)]
pub struct CpuContext {
    pub state: CpuState,
}

impl CpuState {
    pub fn in_it_block(&self) -> bool {
        self.itstate != 0
    }

    pub fn current_it_condition(&self) -> Condition {
        Condition::from_bits(self.itstate >> 4)
    }

    pub fn start_it_block(&mut self, first_cond: u8, mask: u8) {
        self.itstate = ((first_cond & 0xf) << 4) | (mask & 0xf);
    }

    pub(crate) fn next_itstate(itstate: u8) -> u8 {
        if itstate & 0x7 == 0 {
            0
        } else {
            (itstate & 0xe0) | ((itstate << 1) & 0x1f)
        }
    }

    pub fn advance_it_state(&mut self) {
        self.itstate = Self::next_itstate(self.itstate);
    }

    pub fn read_cpsr(&self) -> u32 {
        (self.nzcv & 0xf000_0000)
            | self.cpsr_extra
            | self.cpsr_it_bits()
            | (u32::from(self.thumb_mode) << 5)
    }

    pub fn write_cpsr(&mut self, cpsr: u32) {
        self.nzcv = cpsr & 0xf000_0000;
        self.thumb_mode = cpsr & 0x20 != 0;
        self.set_itstate_from_cpsr(cpsr);
        // NZCV[31:28], IT[26:25,15:10] and T[5] have separate live fields.
        self.cpsr_extra = cpsr & !0xf600_fc20;
    }

    pub fn cpsr_it_bits(&self) -> u32 {
        ((self.itstate as u32 & 0xfc) << 8) | ((self.itstate as u32 & 0x03) << 25)
    }

    pub fn set_itstate_from_cpsr(&mut self, cpsr: u32) {
        self.itstate = (((cpsr >> 8) & 0xfc) | ((cpsr >> 25) & 0x03)) as u8;
    }

    /// Read a general-purpose register. reg=31 reads SP, reg=32 reads PC.
    pub fn read_reg(&self, reg: u8) -> u64 {
        match reg {
            0..=30 => self.regs[reg as usize],
            31 => self.sp,
            32 => self.pc,
            _ => 0,
        }
    }

    /// Write a general-purpose register. reg=31 writes SP, reg=32 writes PC.
    pub fn write_reg(&mut self, reg: u8, value: u64) {
        match reg {
            0..=30 => self.regs[reg as usize] = value,
            31 => self.sp = value,
            32 => self.pc = value,
            _ => {}
        }
    }

    /// Read a 32-bit view of a register (W register).
    pub fn read_reg_w(&self, reg: u8) -> u32 {
        self.read_reg(reg) as u32
    }

    /// Write a 32-bit value to a register (zero-extending to 64-bit).
    pub fn write_reg_w(&mut self, reg: u8, value: u32) {
        self.write_reg(reg, value as u64);
    }

    /// Get a SIMD/FP register value (lower 64 bits).
    pub fn read_vreg(&self, reg: u8) -> u64 {
        if reg < 32 {
            self.vregs[reg as usize][0]
        } else {
            0
        }
    }

    /// Set a SIMD/FP register value (lower 64 bits).
    pub fn write_vreg(&mut self, reg: u8, value: u64) {
        if reg < 32 {
            self.vregs[reg as usize][0] = value;
        }
    }

    /// Get a SIMD/FP register value (full 128 bits).
    pub fn read_vreg128(&self, reg: u8) -> (u64, u64) {
        if reg < 32 {
            (self.vregs[reg as usize][0], self.vregs[reg as usize][1])
        } else {
            (0, 0)
        }
    }

    /// Set a SIMD/FP register value (full 128 bits).
    pub fn write_vreg128(&mut self, reg: u8, low: u64, high: u64) {
        if reg < 32 {
            self.vregs[reg as usize][0] = low;
            self.vregs[reg as usize][1] = high;
        }
    }

    /// Read FP register as f32 (from lower 32 bits of vreg).
    pub fn read_sreg(&self, reg: u8) -> f32 {
        f32::from_bits(self.read_vreg(reg) as u32)
    }

    /// Write FP register as f32 (to lower 32 bits of vreg, preserving upper bits).
    pub fn write_sreg(&mut self, reg: u8, val: f32) {
        if reg < 32 {
            self.vregs[reg as usize][0] =
                (self.vregs[reg as usize][0] & 0xFFFFFFFF00000000) | (val.to_bits() as u64);
        }
    }

    /// Commit an A64 scalar result without preserving any other V-register lanes.
    pub(crate) fn write_sreg_a64(&mut self, reg: u8, val: f32) {
        self.write_vreg128(reg, u64::from(val.to_bits()), 0);
    }

    /// Read FP register as f64 (from lower 64 bits of vreg).
    pub fn read_dreg(&self, reg: u8) -> f64 {
        f64::from_bits(self.read_vreg(reg))
    }

    /// Write FP register as f64 (to lower 64 bits of vreg).
    pub fn write_dreg(&mut self, reg: u8, val: f64) {
        self.write_vreg(reg, val.to_bits());
    }

    pub(crate) fn write_dreg_a64(&mut self, reg: u8, val: f64) {
        self.write_vreg128(reg, val.to_bits(), 0);
    }

    /// Read system register by encoding.
    pub fn read_sysreg(&self, o0: u8, op1: u8, crn: u8, crm: u8, op2: u8) -> u64 {
        match (o0, op1, crn, crm, op2) {
            (3, 3, 0, 0, 1) => 0x8444_C004, // CTR_EL0 (64B I/D cache lines)
            (3, 3, 0, 0, 7) => 0x0000_0010, // DCZID_EL0 (DZP=1, DC ZVA disabled)
            (3, 3, 4, 2, 0) => (self.nzcv & 0xF000_0000) as u64, // NZCV
            (3, 3, 4, 4, 0) => self.fpcr as u64, // FPCR
            (3, 3, 4, 4, 1) => self.fpsr as u64, // FPSR
            (3, 3, 13, 0, 2) => self.tpidr_el0, // TPIDR_EL0
            (3, 3, 13, 0, 3) => self.tpidrro_el0, // TPIDRRO_EL0
            (3, 3, 14, 0, 0) => 19_200_000, // CNTFRQ_EL0 (19.2 MHz)
            (3, 3, 14, 0, 1 | 2) => {
                // CNTPCT_EL0 / CNTVCT_EL0: monotonic counter ticks at 19.2 MHz.
                static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed_ns = EPOCH
                    .get_or_init(std::time::Instant::now)
                    .elapsed()
                    .as_nanos();
                ((elapsed_ns * 19_200_000) / 1_000_000_000) as u64
            }
            _ => {
                log::warn!(
                    "Unimplemented system register read: o0={} op1={} crn={} crm={} op2={}",
                    o0,
                    op1,
                    crn,
                    crm,
                    op2
                );
                0
            }
        }
    }

    /// Write system register by encoding.
    pub fn write_sysreg(&mut self, o0: u8, op1: u8, crn: u8, crm: u8, op2: u8, value: u64) {
        match (o0, op1, crn, crm, op2) {
            (3, 3, 4, 2, 0) => self.nzcv = (value as u32) & 0xF000_0000, // NZCV
            (3, 3, 4, 4, 0) => self.fpcr = value as u32,                 // FPCR
            (3, 3, 4, 4, 1) => self.fpsr = value as u32,                 // FPSR
            (3, 3, 13, 0, 2) => self.tpidr_el0 = value,                  // TPIDR_EL0
            (3, 3, 13, 0, 3) => self.tpidrro_el0 = value,                // TPIDRRO_EL0
            _ => {
                log::warn!(
                    "Unimplemented system register write: o0={} op1={} crn={} crm={} op2={} val=0x{:x}",
                    o0,
                    op1,
                    crn,
                    crm,
                    op2,
                    value
                );
            }
        }
    }

    /// Save current CPU state into a context snapshot.
    pub fn context_save(&self) -> CpuContext {
        CpuContext {
            state: self.clone(),
        }
    }

    /// Restore CPU state from a context snapshot.
    pub fn context_restore(&mut self, ctx: &CpuContext) {
        *self = ctx.state.clone();
        // Architectural context switches clear the local exclusive monitor.
        self.exclusive.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_write_reg() {
        let mut state = CpuState::default();
        state.write_reg(0, 42);
        assert_eq!(state.read_reg(0), 42);

        state.write_reg(31, 0x1000); // SP
        assert_eq!(state.read_reg(31), 0x1000);
    }

    #[test]
    fn test_nzcv_flags() {
        let mut state = CpuState::default();

        // Test addition flags: 0xFFFFFFFF + 1 = 0 (32-bit)
        state.add_flags_32(0xFFFFFFFF, 1, 0);
        assert!(state.z_flag());
        assert!(state.c_flag());
        assert!(!state.n_flag());
    }

    #[test]
    fn test_condition_eval() {
        let state = CpuState {
            nzcv: Z_FLAG, // Zero flag set
            ..Default::default()
        };

        assert!(state.eval_cond(Condition::Eq));
        assert!(!state.eval_cond(Condition::Ne));
        assert!(state.eval_cond(Condition::Le));
    }

    #[test]
    fn thumb_itstate_round_trips_through_cpsr_bits() {
        let mut state = CpuState::default();
        state.start_it_block(Condition::Ls as u8, 0x4);
        assert_eq!(state.itstate, 0x94);

        let cpsr = state.cpsr_it_bits();
        let mut restored = CpuState::default();
        restored.set_itstate_from_cpsr(cpsr);
        assert_eq!(restored.itstate, 0x94);

        restored.advance_it_state();
        assert_eq!(restored.itstate, 0x88);
        restored.advance_it_state();
        assert_eq!(restored.itstate, 0);
    }

    #[test]
    fn cpsr_round_trip_keeps_extra_bits_separate_from_live_flags_and_itstate() {
        let mut state = CpuState::default();
        assert_eq!(state.read_cpsr(), 0);
        state.write_cpsr(0xae0a_9830);
        assert_eq!(state.read_cpsr(), 0xae0a_9830);
        assert_eq!(state.nzcv, 0xa000_0000);
        assert_eq!(state.cpsr_extra, 0x080a_0010);
        assert_eq!((state.thumb_mode, state.itstate), (true, 0x9b));

        state.advance_it_state();
        assert_eq!(state.read_cpsr(), 0xac0a_9430);
        state.write_cpsr(0);
        assert_eq!(state.read_cpsr(), 0);
        assert_eq!(state.cpsr_extra, 0);
        assert_eq!((state.thumb_mode, state.itstate), (false, 0));
    }

    #[test]
    fn cpsr_extra_survives_alu_flag_updates_and_context_restore() {
        let mut state = CpuState::default();
        state.write_cpsr(0xa80a_0010);
        state.add_flags_32(u32::MAX, 1, 0);
        assert_eq!(state.nzcv, 0x6000_0000);
        assert_eq!(state.read_cpsr(), 0x680a_0010);
        let context = state.context_save();
        state.write_cpsr(0);
        state.context_restore(&context);
        assert_eq!(state.read_cpsr(), 0x680a_0010);
        assert_eq!(state.cpsr_extra, 0x080a_0010);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn cpsr_extra_uses_tail_padding_without_moving_existing_state_fields() {
        use std::mem::{offset_of, size_of};

        assert_eq!(size_of::<CpuState>(), 840);
        assert_eq!(
            [
                offset_of!(CpuState, regs),
                offset_of!(CpuState, sp),
                offset_of!(CpuState, pc),
                offset_of!(CpuState, nzcv),
                offset_of!(CpuState, fpcr),
                offset_of!(CpuState, fpsr),
                offset_of!(CpuState, tpidr_el0),
                offset_of!(CpuState, tpidrro_el0),
                offset_of!(CpuState, vregs),
                offset_of!(CpuState, exclusive),
                offset_of!(CpuState, halted),
                offset_of!(CpuState, thumb_mode),
                offset_of!(CpuState, itstate),
                offset_of!(CpuState, cpsr_extra),
            ],
            [
                0, 248, 256, 264, 268, 272, 280, 288, 296, 808, 832, 833, 834, 836
            ]
        );
    }

    #[test]
    fn test_decode_bitmask() {
        // Test: AND X0, X1, #0xFF (N=0, immr=0, imms=7)
        let result = CpuState::decode_bitmask(true, false, 0, 7);
        assert_eq!(result, Some(0x000000FF000000FF));

        // Test: ORR X0, X1, #0xFFFFFFFF00000000
        let result = CpuState::decode_bitmask(true, true, 32, 31);
        assert_eq!(result, Some(0xFFFFFFFF00000000));

        // Test: 32-bit mask (sf=false)
        let result = CpuState::decode_bitmask(false, false, 0, 7);
        assert_eq!(result, Some(0xFF));
    }
}
