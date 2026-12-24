//! Native SoftTLB memory lowering with out-of-line cold slow paths.
//!
//! An access can fault at any element. Fast-path hits verify page bounds and
//! permissions in one branch; fast-path stores only hit pages whose `write_tag`
//! is set, which excludes translated code pages and avoids inline SMC checks.
//! Slow paths live in a cold section at the end of the block so hot code falls
//! straight through with compact L1i footprint.
use super::reg_cache::RegSnapshot;
use super::{A64Lowerer, ColdStub, Reg, Xmm};
use crate::block::A64Op;
use crate::callback::{FAST_PERM_READ, FAST_PERM_WRITE};
use crate::ir::{
    Width,
    transfer::{Transfer, TransferOp},
};
use crate::jit::abi::offsets;
use crate::jit::x64_asm::{Cond, Label};

impl A64Lowerer {
    /// Emit a fast SoftTLB load from guest address in `Rdi` into `Rax`, deferring
    /// the TLB-miss helper call to the block's cold section.
    pub(super) fn emit_load_out_of_line(&mut self, size: u8, signed: bool, index: usize, pc: u64) {
        let slow = self.a.new_label();
        let done = self.a.new_label();
        let pre = self.regs.snapshot();
        self.a.probe_page(u32::from(size), FAST_PERM_READ, slow);
        self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        self.a.emit_fast_mem_load(size, signed);
        self.a.bind(done);
        self.cold.push(ColdStub::Load {
            slow,
            done,
            pre,
            size,
            signed,
            index,
            pc,
        });
    }

    /// Emit a fast SoftTLB store of `Rsi` to guest address in `Rdi`, deferring
    /// the TLB-miss helper call and SMC check to the block's cold section.
    ///
    /// When `writeback` is `Some((rn, delta))`, `Rbp` must hold the pre-update
    /// base address.
    pub(super) fn emit_store_out_of_line(
        &mut self,
        size: u8,
        writeback: Option<(u8, i16)>,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        let slow = self.a.new_label();
        let done = self.a.new_label();
        let pre = self.regs.snapshot();
        self.a.probe_page(u32::from(size), FAST_PERM_WRITE, slow);
        self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        self.a.emit_fast_mem_store(size);
        if let Some((rn, delta)) = writeback {
            self.a.add_ri32(Reg::Rbp, i32::from(delta));
            self.store_gp_or_sp(rn, Reg::Rbp);
        }
        self.a.bind(done);
        let post = self.regs.snapshot();
        self.cold.push(ColdStub::Store {
            slow,
            done,
            pre,
            post,
            size,
            writeback,
            index,
            pc,
            next_pc,
        });
    }

    pub(super) fn emit_transfer(
        &mut self,
        transfer: Transfer,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        let bytes = transfer.size.bytes();
        let offset = i32::from(transfer.access_offset());
        let signed = matches!(transfer.op, TransferOp::LoadSigned(_));
        let writeback = transfer.writeback().map(|delta| (transfer.rn, delta));

        if let Some(rt2) = transfer.rt2 {
            // RBP keeps the original base live across slow-path calls and aliased destinations.
            self.load_gp_or_sp(Reg::Rbp, transfer.rn);
            self.a.lea_disp(Reg::Rdi, Reg::Rbp, offset);
            if transfer.op == TransferOp::Store {
                self.preload_gp(transfer.rt);
                self.preload_gp(rt2);
            }
            let slow = self.a.new_label();
            let done = self.a.new_label();
            let permission = if transfer.op == TransferOp::Store {
                FAST_PERM_WRITE
            } else {
                FAST_PERM_READ
            };
            let pre = self.regs.snapshot();
            self.a.probe_page(u32::from(bytes) * 2, permission, slow);
            self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
            match transfer.op {
                TransferOp::Store => {
                    self.load_gp(Reg::Rsi, transfer.rt);
                    self.a.emit_fast_mem_store(bytes);
                    self.a
                        .lea_disp(Reg::Rdi, Reg::Rbp, offset + i32::from(bytes));
                    self.load_gp(Reg::Rsi, rt2);
                    self.a.emit_fast_mem_store(bytes);
                }
                TransferOp::Load | TransferOp::LoadSigned(_) => {
                    self.a.emit_fast_mem_load(bytes, signed);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a
                        .lea_disp(Reg::Rdi, Reg::Rbp, offset + i32::from(bytes));
                    self.a.emit_fast_mem_load(bytes, signed);
                    self.store_gp(transfer.rt, Reg::Rsi);
                    self.store_gp(rt2, Reg::Rax);
                }
            }
            if let Some((rn, delta)) = writeback {
                self.a.add_ri32(Reg::Rbp, i32::from(delta));
                self.store_gp_or_sp(rn, Reg::Rbp);
            }
            self.a.bind(done);
            let post = self.regs.snapshot();
            self.cold.push(ColdStub::PairTransfer {
                slow,
                done,
                pre,
                post,
                transfer,
                index,
                pc,
                next_pc,
            });
            return;
        }

        // Scalar transfer: keep original base in RBP only when writeback needs it.
        if writeback.is_some() {
            self.load_gp_or_sp(Reg::Rbp, transfer.rn);
            if offset == 0 {
                self.a.mov_rr(Reg::Rdi, Reg::Rbp);
            } else {
                self.a.lea_disp(Reg::Rdi, Reg::Rbp, offset);
            }
        } else {
            self.load_gp_or_sp_plus(Reg::Rdi, transfer.rn, offset);
        }

        match transfer.op {
            TransferOp::Store => {
                self.load_gp(Reg::Rsi, transfer.rt);
                self.emit_store_out_of_line(bytes, writeback, index, pc, next_pc);
            }
            TransferOp::Load | TransferOp::LoadSigned(_) => {
                self.emit_load_out_of_line(bytes, signed, index, pc);
                if transfer.op == TransferOp::LoadSigned(Width::W32) {
                    self.store_gp32(transfer.rt, Reg::Rax);
                } else {
                    self.store_gp(transfer.rt, Reg::Rax);
                }
                if let Some((rn, delta)) = writeback {
                    self.a.add_ri32(Reg::Rbp, i32::from(delta));
                    self.store_gp_or_sp(rn, Reg::Rbp);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_cold_pair_transfer(
        &mut self,
        slow: Label,
        done: Label,
        pre: RegSnapshot,
        post: RegSnapshot,
        transfer: Transfer,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        let bytes = transfer.size.bytes();
        let offset = i32::from(transfer.access_offset());
        let signed = matches!(transfer.op, TransferOp::LoadSigned(_));
        let rt2 = transfer.rt2.expect("pair transfer missing rt2");

        self.a.bind(slow);
        pre.emit_flush_dirty(&mut self.a);
        match transfer.op {
            TransferOp::Store => {
                self.load_gp_mem(Reg::Rsi, transfer.rt);
                self.a.emit_store_element(bytes, index, pc);
                self.a
                    .lea_disp(Reg::Rdi, Reg::Rbp, offset + i32::from(bytes));
                self.load_gp_mem(Reg::Rsi, rt2);
                self.a.emit_store_element(bytes, index, pc);
            }
            TransferOp::Load | TransferOp::LoadSigned(_) => {
                self.a.emit_mem_load(bytes, signed, index, pc);
                self.a.mov_mr(Reg::Rsp, 0, Reg::Rax);
                self.a
                    .lea_disp(Reg::Rdi, Reg::Rbp, offset + i32::from(bytes));
                self.a.emit_mem_load(bytes, signed, index, pc);
                self.a.mov_rm(Reg::Rcx, Reg::Rsp, 0);
                // Neither destination commits until both loads succeed.
                self.store_gp_mem(transfer.rt, Reg::Rcx);
                self.store_gp_mem(rt2, Reg::Rax);
            }
        }
        if let Some(delta) = transfer.writeback() {
            self.a.add_ri32(Reg::Rbp, i32::from(delta));
            self.store_gp_or_sp_mem(transfer.rn, Reg::Rbp);
        }
        if transfer.op == TransferOp::Store {
            self.a.commit_store(index, next_pc);
        }
        post.emit_reload_all(&mut self.a);
        self.a.jmp(done);
    }

    // ===== Native FP / SIMD Load & Store Fast Paths =====

    fn emit_fast_fp_load_reg(&mut self, rt: u8, size: u8, disp: i32, zero_upper: bool) {
        let voff = Self::vreg_offset(rt);
        match size {
            16 => {
                self.a
                    .movdqu_xmm_rm_idx(Xmm::Xmm0, Reg::Rdi, Reg::Rdx, disp);
                self.a.movdqu_mr_xmm(Reg::Rbx, voff, Xmm::Xmm0);
            }
            8 => {
                if disp != 0 {
                    self.a.add_ri32(Reg::Rdi, disp);
                }
                self.a.mov_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx);
                self.a.mov_mr(Reg::Rbx, voff, Reg::Rax);
                if zero_upper {
                    self.a.mov64_mi32(Reg::Rbx, voff + 8, 0);
                }
            }
            4 => {
                if disp != 0 {
                    self.a.add_ri32(Reg::Rdi, disp);
                }
                self.a.mov32_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx);
                if zero_upper {
                    self.a.mov_mr(Reg::Rbx, voff, Reg::Rax);
                    self.a.mov64_mi32(Reg::Rbx, voff + 8, 0);
                } else {
                    self.a.mov32_mr(Reg::Rbx, voff, Reg::Rax);
                }
            }
            2 => {
                debug_assert_eq!(disp, 0);
                self.a.movzx16_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx);
                self.a.mov16_mr(Reg::Rbx, voff, Reg::Rax);
            }
            1 => {
                debug_assert_eq!(disp, 0);
                self.a.movzx8_rm_idx(Reg::Rax, Reg::Rdi, Reg::Rdx);
                self.a.mov8_mr(Reg::Rbx, voff, Reg::Rax);
            }
            _ => unreachable!("unexpected FP load size: {size}"),
        }
    }

    fn emit_fast_fp_store_reg(&mut self, rt: u8, size: u8, disp: i32) {
        let voff = Self::vreg_offset(rt);
        match size {
            16 => {
                self.a.movdqu_xmm_rm(Xmm::Xmm0, Reg::Rbx, voff);
                self.a
                    .movdqu_mr_idx_xmm(Reg::Rdi, Reg::Rdx, disp, Xmm::Xmm0);
            }
            8 => {
                if disp != 0 {
                    self.a.add_ri32(Reg::Rdi, disp);
                }
                self.a.mov_rm(Reg::Rsi, Reg::Rbx, voff);
                self.a.mov_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi);
            }
            4 => {
                if disp != 0 {
                    self.a.add_ri32(Reg::Rdi, disp);
                }
                self.a.mov32_rm(Reg::Rsi, Reg::Rbx, voff);
                self.a.mov32_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi);
            }
            2 => {
                debug_assert_eq!(disp, 0);
                self.a.movzx16_rm(Reg::Rsi, Reg::Rbx, voff);
                self.a.mov16_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi);
            }
            1 => {
                debug_assert_eq!(disp, 0);
                self.a.movzx8_rm(Reg::Rsi, Reg::Rbx, voff);
                self.a.mov8_mr_idx(Reg::Rdi, Reg::Rdx, Reg::Rsi);
            }
            _ => unreachable!("unexpected FP store size: {size}"),
        }
    }

    /// Lower a scalar FP/SIMD load or store with guest address already in `Rdi`
    /// (and original base in `Rbp` when `writeback` is `Some`).
    /// On TLB miss / cross-page / code-page store, delegates to `helper_exec_a64_op`
    /// out-of-line so state remains clean until the entire operation succeeds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_fp_scalar_mem(
        &mut self,
        op: &A64Op,
        rt: u8,
        size: u8,
        is_store: bool,
        zero_upper: bool,
        writeback: Option<(u8, i32)>,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        let slow = self.a.new_label();
        let done = self.a.new_label();
        let perm = if is_store {
            FAST_PERM_WRITE
        } else {
            FAST_PERM_READ
        };
        let pre = self.regs.snapshot();
        self.a.probe_page(u32::from(size), perm, slow);
        self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        if is_store {
            self.emit_fast_fp_store_reg(rt, size, 0);
        } else {
            self.emit_fast_fp_load_reg(rt, size, 0, zero_upper);
        }
        if let Some((rn, delta)) = writeback {
            self.a.add_ri32(Reg::Rbp, delta);
            self.store_gp_or_sp(rn, Reg::Rbp);
        }
        self.a.bind(done);
        let post = self.regs.snapshot();
        self.cold.push(ColdStub::Fallback {
            slow,
            done,
            pre,
            post,
            op_ptr: op as *const A64Op,
            index,
            pc,
            next_pc,
        });
    }

    /// Lower an FP/SIMD pair load or store (`LDP`/`STP` for `S`, `D`, `Q`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_fp_pair_mem(
        &mut self,
        op: &A64Op,
        rt: u8,
        rt2: u8,
        rn: u8,
        access_offset: i32,
        writeback_delta: Option<i32>,
        size: u8,
        is_store: bool,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        if writeback_delta.is_some() {
            self.load_gp_or_sp(Reg::Rbp, rn);
            if access_offset == 0 {
                self.a.mov_rr(Reg::Rdi, Reg::Rbp);
            } else {
                self.a.lea_disp(Reg::Rdi, Reg::Rbp, access_offset);
            }
        } else {
            self.load_gp_or_sp_plus(Reg::Rdi, rn, access_offset);
        }

        let slow = self.a.new_label();
        let done = self.a.new_label();
        let perm = if is_store {
            FAST_PERM_WRITE
        } else {
            FAST_PERM_READ
        };
        let pre = self.regs.snapshot();
        self.a.probe_page(u32::from(size) * 2, perm, slow);
        self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        if is_store {
            self.emit_fast_fp_store_reg(rt, size, 0);
            self.emit_fast_fp_store_reg(rt2, size, i32::from(size));
        } else {
            self.emit_fast_fp_load_reg(rt, size, 0, false);
            self.emit_fast_fp_load_reg(rt2, size, i32::from(size), false);
        }
        if let Some(delta) = writeback_delta {
            self.a.add_ri32(Reg::Rbp, delta);
            self.store_gp_or_sp(rn, Reg::Rbp);
        }
        self.a.bind(done);
        let post = self.regs.snapshot();
        self.cold.push(ColdStub::Fallback {
            slow,
            done,
            pre,
            post,
            op_ptr: op as *const A64Op,
            index,
            pc,
            next_pc,
        });
    }

    // ===== Native Exclusive & LSE Atomic Fast Paths =====

    /// Lower `STXR`/`STLXR` natively with out-of-line fallback on TLB miss,
    /// cross-page access, or code-page write.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_stxr(
        &mut self,
        op: &A64Op,
        rs: u8,
        rt: u8,
        rn: u8,
        size: u8,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        let slow = self.a.new_label();
        let fail = self.a.new_label();
        let store_rs = self.a.new_label();
        let done = self.a.new_label();

        self.preload_gp(rt);
        self.load_gp_or_sp(Reg::Rdi, rn);
        let pre = self.regs.snapshot();
        self.regs.set_frozen(true);

        self.a
            .mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_EXCL_VALID);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cond::E, fail);
        self.a.cmp_rm(Reg::Rdi, Reg::Rbx, offsets::STATE_EXCL_ADDR);
        self.a.jcc(Cond::Ne, fail);

        // Require one non-code page with both write and read permissions.
        self.a.probe_page(u32::from(size), FAST_PERM_WRITE, slow);
        self.a.cmp_rm(Reg::Rcx, Reg::Rax, offsets::TLB_READ_TAG);
        self.a.jcc(Cond::Ne, slow);

        self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        self.a.emit_fast_mem_load(size, false);
        self.a.cmp_rm(Reg::Rax, Reg::Rbx, offsets::STATE_EXCL_VALUE);
        self.a.jcc(Cond::Ne, fail);

        self.load_gp(Reg::Rsi, rt);
        self.a.emit_fast_mem_store(size);
        self.a.mov32_mi(Reg::Rbx, offsets::STATE_EXCL_VALID, 0);
        self.a.xor32_rr(Reg::Rax, Reg::Rax);
        self.a.jmp(store_rs);

        self.a.bind(fail);
        self.a.mov32_mi(Reg::Rbx, offsets::STATE_EXCL_VALID, 0);
        self.a.mov_ri32(Reg::Rax, 1);

        self.a.bind(store_rs);
        self.regs.set_frozen(false);
        self.store_gp(rs, Reg::Rax);

        self.a.bind(done);
        let post = self.regs.snapshot();
        self.cold.push(ColdStub::Fallback {
            slow,
            done,
            pre,
            post,
            op_ptr: op as *const A64Op,
            index,
            pc,
            next_pc,
        });
    }

    /// Lower ARMv8.1 LSE atomic operations (`LDADD`/`LDCLR`/`LDSET`/`LDEOR`/`SWP`/`CAS`)
    /// natively on SoftTLB hit, falling back out-of-line on miss/SMC/fault.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_atomic_op(
        &mut self,
        op: &A64Op,
        atomic_op: u8,
        rs: u8,
        rt: u8,
        rn: u8,
        size: u8,
        index: usize,
        pc: u64,
        next_pc: u64,
    ) {
        let slow = self.a.new_label();
        let done = self.a.new_label();

        self.preload_gp(rs);
        self.load_gp_or_sp(Reg::Rdi, rn);
        let pre = self.regs.snapshot();
        // Require one non-code page with both write and read permissions.
        self.a.probe_page(u32::from(size), FAST_PERM_WRITE, slow);
        self.a.cmp_rm(Reg::Rcx, Reg::Rax, offsets::TLB_READ_TAG);
        self.a.jcc(Cond::Ne, slow);

        self.a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
        self.a.emit_fast_mem_load(size, false);
        self.load_gp(Reg::Rsi, rs);
        match atomic_op {
            0 | 5 => {}
            1 => self.a.add_rr(Reg::Rsi, Reg::Rax),
            2 => {
                self.a.not_r(Reg::Rsi);
                self.a.and_rr(Reg::Rsi, Reg::Rax);
            }
            3 => self.a.or_rr(Reg::Rsi, Reg::Rax),
            4 => self.a.xor_rr(Reg::Rsi, Reg::Rax),
            _ => unreachable!("unexpected AtomicOp kind: {atomic_op}"),
        }
        self.a.emit_fast_mem_store(size);
        self.store_gp(rt, Reg::Rax);

        self.a.bind(done);
        let post = self.regs.snapshot();
        self.cold.push(ColdStub::Fallback {
            slow,
            done,
            pre,
            post,
            op_ptr: op as *const A64Op,
            index,
            pc,
            next_pc,
        });
    }
}
