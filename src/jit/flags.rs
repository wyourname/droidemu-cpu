use super::abi::offsets;
use super::x64_asm::{Assembler, Cond, Label, Reg};

impl Assembler {
    /// Capture live x86-64 flags after an `ADD` (`is_sub == false`) or `SUB`
    /// (`is_sub == true`) into `state.nzcv`. Clobbers `RCX, RDX, RDI, RSI`.
    pub(super) fn pack_arith_flags(&mut self, is_sub: bool) {
        self.setcc(Cond::S, Reg::Rcx);
        self.setcc(Cond::E, Reg::Rdx);
        self.setcc(if is_sub { Cond::Ae } else { Cond::B }, Reg::Rdi);
        self.setcc(Cond::O, Reg::Rsi);

        self.movzx8_rr(Reg::Rcx, Reg::Rcx);
        self.movzx8_rr(Reg::Rdx, Reg::Rdx);
        self.movzx8_rr(Reg::Rdi, Reg::Rdi);
        self.movzx8_rr(Reg::Rsi, Reg::Rsi);

        self.shl32_ri(Reg::Rcx, 31);
        self.shl32_ri(Reg::Rdx, 30);
        self.shl32_ri(Reg::Rdi, 29);
        self.shl32_ri(Reg::Rsi, 28);

        self.or32_rr(Reg::Rcx, Reg::Rdx);
        self.or32_rr(Reg::Rdi, Reg::Rsi);
        self.or32_rr(Reg::Rcx, Reg::Rdi);
        self.mov32_mr(Reg::Rbx, offsets::STATE_NZCV, Reg::Rcx);
    }
    /// Jump to `taken` if ARM condition `cond` holds against `state.nzcv`.
    /// Clobbers `RAX, RCX`.
    pub(super) fn emit_jcc_arm(&mut self, cond: u8, taken: Label) {
        match cond & 0xF {
            0x0 => {
                // EQ: Z == 1
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x4000_0000);
                self.jcc(Cond::Ne, taken);
            }
            0x1 => {
                // NE: Z == 0
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x4000_0000);
                self.jcc(Cond::E, taken);
            }
            0x2 => {
                // CS: C == 1
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x2000_0000);
                self.jcc(Cond::Ne, taken);
            }
            0x3 => {
                // CC: C == 0
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x2000_0000);
                self.jcc(Cond::E, taken);
            }
            0x4 => {
                // MI: N == 1
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x8000_0000);
                self.jcc(Cond::Ne, taken);
            }
            0x5 => {
                // PL: N == 0
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x8000_0000);
                self.jcc(Cond::E, taken);
            }
            0x6 => {
                // VS: V == 1
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x1000_0000);
                self.jcc(Cond::Ne, taken);
            }
            0x7 => {
                // VC: V == 0
                self.test32_mi32(Reg::Rbx, offsets::STATE_NZCV, 0x1000_0000);
                self.jcc(Cond::E, taken);
            }
            0x8 => {
                // HI: C == 1 && Z == 0
                self.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                self.and32_ri32(Reg::Rax, 0x6000_0000u32 as i32);
                self.cmp32_ri32(Reg::Rax, 0x2000_0000u32 as i32);
                self.jcc(Cond::E, taken);
            }
            0x9 => {
                // LS: C == 0 || Z == 1
                self.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                self.and32_ri32(Reg::Rax, 0x6000_0000u32 as i32);
                self.cmp32_ri32(Reg::Rax, 0x2000_0000u32 as i32);
                self.jcc(Cond::Ne, taken);
            }
            0xA => {
                // GE: N == V
                self.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                self.mov32_rr(Reg::Rcx, Reg::Rax);
                self.shr32_ri(Reg::Rcx, 3);
                self.xor32_rr(Reg::Rax, Reg::Rcx);
                self.test32_ri32(Reg::Rax, 0x1000_0000);
                self.jcc(Cond::E, taken);
            }
            0xB => {
                // LT: N != V
                self.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                self.mov32_rr(Reg::Rcx, Reg::Rax);
                self.shr32_ri(Reg::Rcx, 3);
                self.xor32_rr(Reg::Rax, Reg::Rcx);
                self.test32_ri32(Reg::Rax, 0x1000_0000);
                self.jcc(Cond::Ne, taken);
            }
            0xC => {
                // GT: Z == 0 && N == V
                let not_taken = self.new_label();
                self.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                self.test32_ri32(Reg::Rax, 0x4000_0000);
                self.jcc(Cond::Ne, not_taken);
                self.mov32_rr(Reg::Rcx, Reg::Rax);
                self.shr32_ri(Reg::Rcx, 3);
                self.xor32_rr(Reg::Rax, Reg::Rcx);
                self.test32_ri32(Reg::Rax, 0x1000_0000);
                self.jcc(Cond::E, taken);
                self.bind(not_taken);
            }
            0xD => {
                // LE: Z == 1 || N != V
                self.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                self.test32_ri32(Reg::Rax, 0x4000_0000);
                self.jcc(Cond::Ne, taken);
                self.mov32_rr(Reg::Rcx, Reg::Rax);
                self.shr32_ri(Reg::Rcx, 3);
                self.xor32_rr(Reg::Rax, Reg::Rcx);
                self.test32_ri32(Reg::Rax, 0x1000_0000);
                self.jcc(Cond::Ne, taken);
            }
            _ => {
                // AL / NV
                self.jmp(taken);
            }
        }
    }
}
