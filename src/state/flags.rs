use super::CpuState;

/// NZCV flag bit positions in PSTATE.
pub const N_FLAG: u32 = 1 << 31;
pub const Z_FLAG: u32 = 1 << 30;
pub const C_FLAG: u32 = 1 << 29;
pub const V_FLAG: u32 = 1 << 28;

/// AArch64 condition codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Condition {
    Eq, // Equal
    Ne, // Not equal
    Cs, // Carry set (unsigned >=)
    Cc, // Carry clear (unsigned <)
    Mi, // Minus (negative)
    Pl, // Plus (positive or zero)
    Vs, // Overflow
    Vc, // No overflow
    Hi, // Unsigned higher (C set and Z clear)
    Ls, // Unsigned lower or same
    Ge, // Signed >=
    Lt, // Signed <
    Gt, // Signed greater than
    Le, // Signed less than or equal
    Al, // Always
    Nv, // Never (always true for branching)
}

impl Condition {
    #[inline(always)]
    pub fn from_bits(bits: u8) -> Self {
        match bits & 0xF {
            0b0000 => Condition::Eq,
            0b0001 => Condition::Ne,
            0b0010 => Condition::Cs,
            0b0011 => Condition::Cc,
            0b0100 => Condition::Mi,
            0b0101 => Condition::Pl,
            0b0110 => Condition::Vs,
            0b0111 => Condition::Vc,
            0b1000 => Condition::Hi,
            0b1001 => Condition::Ls,
            0b1010 => Condition::Ge,
            0b1011 => Condition::Lt,
            0b1100 => Condition::Gt,
            0b1101 => Condition::Le,
            0b1110 => Condition::Al,
            0b1111 => Condition::Nv,
            _ => unreachable!(),
        }
    }
}

impl CpuState {
    /// Read NZCV flags.
    #[inline(always)]
    pub fn read_nzcv(&self) -> u32 {
        self.nzcv
    }

    /// Write NZCV flags.
    #[inline(always)]
    pub fn write_nzcv(&mut self, val: u32) {
        self.nzcv = val & (N_FLAG | Z_FLAG | C_FLAG | V_FLAG);
    }

    /// Get individual flag values.
    #[inline(always)]
    pub fn n_flag(&self) -> bool {
        (self.nzcv & N_FLAG) != 0
    }
    #[inline(always)]
    pub fn z_flag(&self) -> bool {
        (self.nzcv & Z_FLAG) != 0
    }
    #[inline(always)]
    pub fn c_flag(&self) -> bool {
        (self.nzcv & C_FLAG) != 0
    }
    #[inline(always)]
    pub fn v_flag(&self) -> bool {
        (self.nzcv & V_FLAG) != 0
    }

    /// Evaluate a condition code against current NZCV flags.
    #[inline(always)]
    pub fn eval_cond(&self, cond: Condition) -> bool {
        match cond {
            Condition::Eq => self.z_flag(),
            Condition::Ne => !self.z_flag(),
            Condition::Cs => self.c_flag(),
            Condition::Cc => !self.c_flag(),
            Condition::Mi => self.n_flag(),
            Condition::Pl => !self.n_flag(),
            Condition::Vs => self.v_flag(),
            Condition::Vc => !self.v_flag(),
            Condition::Hi => self.c_flag() && !self.z_flag(),
            Condition::Ls => !self.c_flag() || self.z_flag(),
            Condition::Ge => self.n_flag() == self.v_flag(),
            Condition::Lt => self.n_flag() != self.v_flag(),
            Condition::Gt => !self.z_flag() && self.n_flag() == self.v_flag(),
            Condition::Le => self.z_flag() || self.n_flag() != self.v_flag(),
            Condition::Al => true,
            Condition::Nv => true,
        }
    }

    /// Update NZCV for 64-bit addition: result = lhs + rhs.
    #[inline(always)]
    pub fn add_flags_64(&mut self, lhs: u64, rhs: u64, result: u64) {
        let n = (result as i64) < 0;
        let z = result == 0;
        let c = result < lhs;
        let v = ((lhs ^ result) & (rhs ^ result)) >> 63 != 0;
        self.nzcv =
            ((n as u32) << 31) | ((z as u32) << 30) | ((c as u32) << 29) | ((v as u32) << 28);
    }

    /// Update NZCV for 32-bit addition: result = lhs + rhs.
    #[inline(always)]
    pub fn add_flags_32(&mut self, lhs: u32, rhs: u32, result: u32) {
        let n = (result as i32) < 0;
        let z = result == 0;
        let c = result < lhs;
        let v = ((lhs ^ result) & (rhs ^ result)) >> 31 != 0;
        self.nzcv =
            ((n as u32) << 31) | ((z as u32) << 30) | ((c as u32) << 29) | ((v as u32) << 28);
    }

    /// Update NZCV for 64-bit subtraction: result = lhs - rhs.
    #[inline(always)]
    pub fn sub_flags_64(&mut self, lhs: u64, rhs: u64, result: u64) {
        let n = (result as i64) < 0;
        let z = result == 0;
        let c = lhs >= rhs;
        let v = ((lhs ^ rhs) & (lhs ^ result)) >> 63 != 0;
        self.nzcv =
            ((n as u32) << 31) | ((z as u32) << 30) | ((c as u32) << 29) | ((v as u32) << 28);
    }

    /// Update NZCV for 32-bit subtraction: result = lhs - rhs.
    #[inline(always)]
    pub fn sub_flags_32(&mut self, lhs: u32, rhs: u32, result: u32) {
        let n = (result as i32) < 0;
        let z = result == 0;
        let c = lhs >= rhs;
        let v = ((lhs ^ rhs) & (lhs ^ result)) >> 31 != 0;
        self.nzcv =
            ((n as u32) << 31) | ((z as u32) << 30) | ((c as u32) << 29) | ((v as u32) << 28);
    }

    /// Update NZ for logic operations (N and Z only, C and V cleared).
    #[inline(always)]
    pub fn logic_flags_64(&mut self, result: u64) {
        let n = (result as i64) < 0;
        let z = result == 0;
        self.nzcv = ((n as u32) << 31) | ((z as u32) << 30);
    }

    /// Update NZ for logic operations (32-bit).
    #[inline(always)]
    pub fn logic_flags_32(&mut self, result: u32) {
        let n = (result as i32) < 0;
        let z = result == 0;
        self.nzcv = ((n as u32) << 31) | ((z as u32) << 30);
    }

    /// Set NZCV for FP comparison.
    #[inline(always)]
    pub fn fp_compare_flags(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.nzcv =
            ((n as u32) << 31) | ((z as u32) << 30) | ((c as u32) << 29) | ((v as u32) << 28);
    }
}
