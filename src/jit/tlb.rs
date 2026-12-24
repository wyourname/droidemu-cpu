use super::abi::offsets;
use super::x64_asm::{Assembler, Cond, Label, Reg};
use crate::callback::{
    FAST_PERM_READ, FAST_PERM_WRITE, PAGE_SHIFT, PAGE_SIZE, SOFT_TLB_MASK, SoftTlbEntry,
};

const _: () = assert!(size_of::<SoftTlbEntry>() == 32);

impl Assembler {
    /// Probe the span `[RDI, RDI + size)`. On success `RAX` points to the
    /// matching [`SoftTlbEntry`] with all requested permissions and `RDI` is
    /// preserved. Clobbers `RCX` and host flags.
    pub(super) fn probe_page(&mut self, size: u32, permission: u8, slow: Label) {
        debug_assert!(size > 0);
        if u64::from(size) > PAGE_SIZE {
            self.jmp(slow);
            return;
        }

        // TLB slot pointer in RAX = R13 + ((RDI >> 12) & SOFT_TLB_MASK) * 32.
        self.mov_rr(Reg::Rax, Reg::Rdi);
        self.shr_ri(Reg::Rax, PAGE_SHIFT as u8);
        self.and32_ri32(Reg::Rax, SOFT_TLB_MASK as i32);
        self.shl_ri(Reg::Rax, 5); // sizeof(SoftTlbEntry) == 32
        self.add_rr(Reg::Rax, Reg::R13);

        // End-page tag check simultaneously verifies:
        // 1. `[RDI, RDI + size)` neither crosses a 4 KiB page boundary nor wraps u64
        //    (slot `i` only stores tags with `(tag >> 12) & MASK == i`, never `i + 1`
        //    and never `0` when `i == MASK`).
        // 2. The TLB slot matches this guest page.
        // 3. The required read/write permission (and code-page write guard) holds.
        if size == 1 {
            self.mov_rr(Reg::Rcx, Reg::Rdi);
        } else {
            self.lea_disp(Reg::Rcx, Reg::Rdi, (size - 1) as i32);
        }
        self.and_ri32(Reg::Rcx, -(PAGE_SIZE as i32));

        match permission {
            FAST_PERM_READ => {
                self.cmp_rm(Reg::Rcx, Reg::Rax, offsets::TLB_READ_TAG);
                self.jcc(Cond::Ne, slow);
            }
            FAST_PERM_WRITE => {
                self.cmp_rm(Reg::Rcx, Reg::Rax, offsets::TLB_WRITE_TAG);
                self.jcc(Cond::Ne, slow);
            }
            p if p == (FAST_PERM_READ | FAST_PERM_WRITE) => {
                self.cmp_rm(Reg::Rcx, Reg::Rax, offsets::TLB_READ_TAG);
                self.jcc(Cond::Ne, slow);
                self.cmp_rm(Reg::Rcx, Reg::Rax, offsets::TLB_WRITE_TAG);
                self.jcc(Cond::Ne, slow);
            }
            _ => unreachable!("unsupported SoftTLB probe permission mask: {permission:#x}"),
        }
    }
}
