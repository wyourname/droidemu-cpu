//! Shared tail dispatch trampolines.
//!
//! Emitted once per code-arena generation so every compiled block ends with a
//! 4-byte indirect jump through [`super::abi::JitHelpers`] instead of
//! duplicating ~110 bytes of dispatch logic into L1i per block.
use super::abi::{DISPATCH_BITS, DISPATCH_MASK, JitDispatchEntry, JitDispatchTable, offsets};
use super::x64_asm::{Assembler, Cond, Reg};
use crate::interp::GuestArch;

const _: () = assert!(offsets::STATE_IT == offsets::STATE_THUMB + 1);
const _: () = assert!(size_of::<JitDispatchEntry>() == 32);

impl Assembler {
    /// Tail-jump to the shared dispatch trampoline when `STATE_PC`, mode, and
    /// `CTX_EXECUTED` are already committed.
    pub(super) fn dispatch(&mut self, arch: GuestArch) {
        let off = match arch {
            GuestArch::AArch64 => offsets::HELPERS_DISPATCH_A64_COMMITTED,
            GuestArch::AArch32 => offsets::HELPERS_DISPATCH_A32,
        };
        self.jmp_m(Reg::R14, off);
    }

    /// Tail-jump to the shared A64 dispatch trampoline with `RCX = next_pc`.
    /// Avoids store-to-load forwarding stalls on `STATE_PC` and `CTX_EXECUTED`.
    pub(super) fn dispatch_a64_fast(&mut self, executed: usize) {
        self.mov_ri32(Reg::R8, executed as u32);
        self.jmp_m(Reg::R14, offsets::HELPERS_DISPATCH_A64);
    }

    /// Emit one shared dispatch trampoline body into the code buffer.
    ///
    /// When `fast_a64_entry` is true, the caller passes `RCX = next_pc` and
    /// `R8 = executed_delta`; otherwise `STATE_PC` and `CTX_EXECUTED` are read
    /// from memory.
    pub(super) fn emit_dispatch_trampoline(&mut self, arch: GuestArch, fast_a64_entry: bool) {
        let slow_exit = self.new_label();
        if fast_a64_entry {
            debug_assert_eq!(arch, GuestArch::AArch64);
            self.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rcx);
            self.mov_rm(Reg::R10, Reg::R12, offsets::CTX_EXECUTED);
            self.add_rr(Reg::R10, Reg::R8);
            self.mov_mr(Reg::R12, offsets::CTX_EXECUTED, Reg::R10);
        } else {
            self.mov_rm(Reg::R10, Reg::R12, offsets::CTX_EXECUTED);
            self.mov_rm(Reg::Rcx, Reg::Rbx, offsets::STATE_PC);
        }

        self.mov_rm(Reg::R9, Reg::R12, offsets::CTX_STOP_FLAG);
        self.movzx8_rm(Reg::R9, Reg::R9, 0);
        self.test32_rr(Reg::R9, Reg::R9);
        self.jcc(Cond::Ne, slow_exit);

        self.mov_rr(Reg::Rax, Reg::Rcx);
        self.shr_ri(Reg::Rax, JitDispatchTable::shift(arch));
        self.mov_rr(Reg::Rdx, Reg::Rax);
        self.shr_ri(Reg::Rdx, DISPATCH_BITS as u8);
        self.xor32_rr(Reg::Rax, Reg::Rdx);
        self.and32_ri32(Reg::Rax, DISPATCH_MASK as i32);
        self.shl_ri(Reg::Rax, 5); // sizeof(JitDispatchEntry) == 32
        self.mov_rm(Reg::Rdx, Reg::R12, offsets::CTX_DISPATCH);
        self.add_rr(Reg::Rax, Reg::Rdx);
        self.cmp_rm(Reg::Rcx, Reg::Rax, offsets::DISPATCH_GUEST_PC);
        self.jcc(Cond::Ne, slow_exit);

        self.mov32_rm(Reg::Rdx, Reg::Rax, offsets::DISPATCH_MODE);
        match arch {
            GuestArch::AArch64 => self.cmp32_ri32(Reg::Rdx, JitDispatchTable::A64_MODE as i32),
            GuestArch::AArch32 => {
                // Little-endian x86 reads the two adjacent repr(C) bytes together.
                self.movzx16_rm(Reg::R8, Reg::Rbx, offsets::STATE_THUMB);
                self.cmp32_rr(Reg::Rdx, Reg::R8);
            }
        }
        self.jcc(Cond::Ne, slow_exit);

        // Thumb has mixed instruction lengths. Charge decoded instructions,
        // independently of the byte span used for the stop address.
        self.mov32_rm(Reg::R8, Reg::Rax, offsets::DISPATCH_COUNT);
        self.add_rr(Reg::R10, Reg::R8);
        self.cmp_rm(Reg::R10, Reg::R12, offsets::CTX_BUDGET);
        self.jcc(Cond::A, slow_exit);

        // Guard both `next_pc == until_pc` and mid-block `until_pc` against the
        // exact byte span of the target block: exit if `(until - next) < byte_len`.
        self.mov_rm(Reg::Rdx, Reg::R12, offsets::CTX_UNTIL_PC);
        self.sub_rr(Reg::Rdx, Reg::Rcx);
        self.mov32_rm(Reg::R8, Reg::Rax, offsets::DISPATCH_BYTE_LEN);
        // An empty slot also matches a guest jump to u64::MAX.
        self.test32_rr(Reg::R8, Reg::R8);
        self.jcc(Cond::E, slow_exit);
        self.cmp_rr(Reg::Rdx, Reg::R8);
        self.jcc(Cond::B, slow_exit);

        self.jmp_m(Reg::Rax, offsets::DISPATCH_CODE_PTR);

        self.bind(slow_exit);
        self.jmp_m(Reg::R14, offsets::HELPERS_EXIT);
    }
}
