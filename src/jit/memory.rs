//! Scalar memory access and precise side exits shared by both guest ISAs.
use super::abi::{EXIT_FAULT, EXIT_SMC, offsets};
use super::x64_asm::{Assembler, Cond, Reg};
use crate::callback::{FAST_PERM_READ, FAST_PERM_WRITE};

impl Assembler {
    pub(super) fn emit_exit(&mut self, exit_kind: u32) {
        self.mov32_mi(Reg::R12, offsets::CTX_EXIT_KIND, exit_kind);
        self.jmp_m(Reg::R14, offsets::HELPERS_EXIT);
    }

    pub(super) fn emit_fault_exit(&mut self, insn_index: usize, pc: u64) {
        self.mov_ri64(Reg::Rax, pc);
        self.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
        if insn_index > 0 {
            self.add64_mi32(Reg::R12, offsets::CTX_EXECUTED, insn_index as i32);
        }
        self.emit_exit(EXIT_FAULT);
    }

    /// Slow path for a scalar load of `size` bytes from guest address `Rdi`
    /// into `Rax` (sign-extended when `signed` is true).
    pub(super) fn emit_slow_mem_load(
        &mut self,
        size: u8,
        signed: bool,
        insn_index: usize,
        pc: u64,
    ) {
        self.mov_ri64(Reg::Rax, pc);
        self.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
        self.mov_rr(Reg::Rsi, Reg::Rdi); // arg2 = addr
        self.mov_rr(Reg::Rdi, Reg::R12); // arg1 = ctx
        let helper_off = match size {
            1 => offsets::HELPERS_READ_U8,
            2 => offsets::HELPERS_READ_U16,
            4 => offsets::HELPERS_READ_U32,
            8 => offsets::HELPERS_READ_U64,
            _ => unreachable!(),
        };
        self.mov_rm(Reg::Rax, Reg::R14, helper_off);
        self.call_r(Reg::Rax);
        let ok = self.new_label();
        self.test32_rr(Reg::Rax, Reg::Rax);
        self.jcc(Cond::E, ok);
        self.emit_fault_exit(insn_index, pc);

        self.bind(ok);
        self.mov_rm(Reg::Rax, Reg::R12, offsets::CTX_SCRATCH_VAL);
        if signed {
            match size {
                1 => self.movsx8_rr(Reg::Rax, Reg::Rax),
                2 => self.movsx16_rr(Reg::Rax, Reg::Rax),
                4 => self.movsx32_rr(Reg::Rax, Reg::Rax),
                _ => unreachable!("signed loads only extend narrow values"),
            }
        }
    }

    /// Load `size` bytes (1, 2, 4, or 8) from guest address in `Rdi`, optionally
    /// sign-extending into 64-bit `Rax`. Clobbers `RAX, RCX, RDX, RSI, RDI, R8..R11`.
    pub(super) fn emit_mem_load(&mut self, size: u8, signed: bool, insn_index: usize, pc: u64) {
        let slow = self.new_label();
        let done = self.new_label();

        self.probe_page(u32::from(size), FAST_PERM_READ, slow);
        self.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        self.emit_fast_mem_load(size, signed);
        self.jmp(done);

        self.bind(slow);
        self.emit_slow_mem_load(size, signed, insn_index, pc);
        self.bind(done);
    }

    /// Load from `RDI + RDX` after the caller has validated the complete span and
    /// loaded the TLB host addend into `RDX`.
    pub(super) fn emit_fast_mem_load(&mut self, size: u8, signed: bool) {
        match (size, signed) {
            (8, _) => self.mov_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            (4, false) => self.mov32_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            (4, true) => self.movsx32_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            (2, false) => self.movzx16_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            (2, true) => self.movsx16_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            (1, false) => self.movzx8_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            (1, true) => self.movsx8_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx),
            _ => unreachable!(),
        }
    }

    /// Store `RSI` to `RDI + RDX` after the caller has validated the complete
    /// span and loaded the TLB host addend into `RDX`.
    pub(super) fn emit_fast_mem_store(&mut self, size: u8) {
        match size {
            8 => self.mov_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi),
            4 => self.mov32_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi),
            2 => self.mov16_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi),
            1 => self.mov8_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi),
            _ => unreachable!(),
        }
    }

    /// Slow path for storing `size` bytes of `RSI` to guest address `RDI`.
    pub(super) fn emit_slow_store_element(&mut self, size: u8, insn_index: usize, pc: u64) {
        self.mov_ri64(Reg::Rax, pc);
        self.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
        self.mov_rr(Reg::Rdx, Reg::Rsi); // arg3 = val
        self.mov_rr(Reg::Rsi, Reg::Rdi); // arg2 = addr
        self.mov_rr(Reg::Rdi, Reg::R12); // arg1 = ctx
        let helper_off = match size {
            1 => offsets::HELPERS_WRITE_U8,
            2 => offsets::HELPERS_WRITE_U16,
            4 => offsets::HELPERS_WRITE_U32,
            8 => offsets::HELPERS_WRITE_U64,
            _ => unreachable!(),
        };
        self.mov_rm(Reg::Rax, Reg::R14, helper_off);
        self.call_r(Reg::Rax);

        let ok = self.new_label();
        self.test32_rr(Reg::Rax, Reg::Rax);
        self.jcc(Cond::E, ok);
        self.emit_fault_exit(insn_index, pc);
        self.bind(ok);
    }

    /// Store `size` bytes of RSI to the guest address in RDI.
    /// Clobbers RAX, RCX, RDX, RSI, RDI, R8..R11.
    pub(super) fn emit_store_element(&mut self, size: u8, insn_index: usize, pc: u64) {
        let slow = self.new_label();
        let done = self.new_label();

        self.probe_page(u32::from(size), FAST_PERM_WRITE, slow);
        self.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        self.emit_fast_mem_store(size);
        self.jmp(done);

        self.bind(slow);
        self.emit_slow_store_element(size, insn_index, pc);
        self.bind(done);
    }

    pub(super) fn commit_store(&mut self, index: usize, next_pc: u64) {
        let done = self.new_label();
        self.test32_mi32(Reg::R12, offsets::CTX_EXIT_KIND, u32::MAX);
        self.jcc(Cond::E, done);
        self.emit_smc_exit(index, next_pc);
        self.bind(done);
    }

    pub(super) fn emit_smc_exit(&mut self, index: usize, next_pc: u64) {
        self.mov_ri64(Reg::Rax, next_pc);
        self.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
        self.add64_mi32(Reg::R12, offsets::CTX_EXECUTED, (index + 1) as i32);
        self.emit_exit(EXIT_SMC);
    }
}
