//! AArch64 (A64) basic-block lowering to native x86-64 machine code.
//!
//! Register conventions pinned by the shared entry trampoline (`jit/mod.rs`):
//! - `RBX`: `*mut CpuState`
//! - `R12`: `*mut JitRuntimeCtx`
//! - `R13`: `*mut SoftTlbEntry`
//! - `R14`: `*const JitHelpers`
//! - `R15`, `R8..R11`: intra-block write-back guest GP/SP register cache
//! - `[RSP + 0]`, `[RSP + 8]`: two 64-bit spill slots (RSP stays 16-byte aligned)

mod integer;
mod memory;
mod reg_cache;
mod simd;

use crate::block::{A64Op, DecodedBlock};
use crate::decoder::A64Inst;
use crate::ir::{LogicalKind, Width};
use crate::state::CpuState;

use super::abi::{
    EXIT_BRK, EXIT_SVC, HELPER_BRANCH, HELPER_BRK, HELPER_OK, HELPER_SMC, HELPER_SVC, offsets,
};
use super::link::{CompiledA64, LinkExitSite};
use super::x64_asm::{Assembler, Cond, Label, Reg, Xmm};
use crate::ir::transfer::Transfer;
use reg_cache::{RegCache, RegSnapshot};

#[derive(Clone, Copy)]
enum FlagProducer {
    Sub,
    Add,
    Logic,
}

fn arm_cond_to_x86(cond: u8, kind: FlagProducer) -> Option<Cond> {
    match (cond & 0xF, kind) {
        (0x0, _) => Some(Cond::E),
        (0x1, _) => Some(Cond::Ne),
        (0x2, FlagProducer::Sub) => Some(Cond::Ae),
        (0x2, FlagProducer::Add) => Some(Cond::B),
        (0x3, FlagProducer::Sub) => Some(Cond::B),
        (0x3, FlagProducer::Add) => Some(Cond::Ae),
        (0x4, _) => Some(Cond::S),
        (0x5, _) => Some(Cond::Ns),
        (0x6, FlagProducer::Sub | FlagProducer::Add) => Some(Cond::O),
        (0x7, FlagProducer::Sub | FlagProducer::Add) => Some(Cond::No),
        (0x8, FlagProducer::Sub) => Some(Cond::A),
        (0x9, FlagProducer::Sub) => Some(Cond::Be),
        (0xA, FlagProducer::Sub | FlagProducer::Add) => Some(Cond::Ge),
        (0xB, FlagProducer::Sub | FlagProducer::Add) => Some(Cond::L),
        (0xC, FlagProducer::Sub | FlagProducer::Add) => Some(Cond::G),
        (0xD, FlagProducer::Sub | FlagProducer::Add) => Some(Cond::Le),
        _ => None,
    }
}

/// Deferred cold slow path emitted after the block's terminating dispatch so
/// the hot path remains contiguous and straight-line in L1i.
enum ColdStub {
    Load {
        slow: Label,
        done: Label,
        pre: RegSnapshot,
        size: u8,
        signed: bool,
        index: usize,
        pc: u64,
    },
    Store {
        slow: Label,
        done: Label,
        pre: RegSnapshot,
        post: RegSnapshot,
        size: u8,
        writeback: Option<(u8, i16)>,
        index: usize,
        pc: u64,
        next_pc: u64,
    },
    PairTransfer {
        slow: Label,
        done: Label,
        pre: RegSnapshot,
        post: RegSnapshot,
        transfer: Transfer,
        index: usize,
        pc: u64,
        next_pc: u64,
    },
    Fallback {
        slow: Label,
        done: Label,
        pre: RegSnapshot,
        post: RegSnapshot,
        op_ptr: *const A64Op,
        index: usize,
        pc: u64,
        next_pc: u64,
    },
}

struct PendingExit {
    site_offset: usize,
    unlink_label: Label,
    target_pc: u64,
    is_backedge: bool,
}

/// Compile a decoded A64 basic block into standalone x86-64 machine code bytes
/// without direct-link prologues (used as the precise fallback tail of a linear loop).
pub fn compile_a64_block(block: &DecodedBlock, ops: &[A64Op]) -> Vec<u8> {
    compile_a64_inner(block, ops, false).code
}

/// Compile a decoded A64 basic block with direct-link entry points and
/// patchable static exit sites.
pub(crate) fn compile_a64_block_linked(block: &DecodedBlock, ops: &[A64Op]) -> CompiledA64 {
    compile_a64_inner(block, ops, true)
}

fn compile_a64_inner(block: &DecodedBlock, ops: &[A64Op], linkable: bool) -> CompiledA64 {
    let mut c = A64Lowerer {
        a: Assembler::with_capacity(ops.len() * 40 + 96),
        start_pc: block.key.pc,
        end_pc: block.end_pc(),
        insn_count: ops.len(),
        linkable,
        regs: RegCache::new(),
        next_bcond: None,
        fused_bcond_ready: false,
        cold: Vec::new(),
        pending_exits: Vec::new(),
    };
    let (chain_entry_offset, entry_offset) = c.lower_block(ops);
    let exits = c
        .pending_exits
        .iter()
        .map(|exit| LinkExitSite {
            site_offset: exit.site_offset,
            unlink_offset: c.a.label_pos(exit.unlink_label),
            target_pc: exit.target_pc,
            is_backedge: exit.is_backedge,
        })
        .collect();
    CompiledA64 {
        code: c.a.finish(),
        chain_entry_offset,
        entry_offset,
        exits,
    }
}

struct A64Lowerer {
    a: Assembler,
    start_pc: u64,
    end_pc: u64,
    insn_count: usize,
    linkable: bool,
    regs: RegCache,
    /// ARM condition of `ops[index + 1]` when it is `B.cond`, enabling live-EFLAGS fusion.
    next_bcond: Option<u8>,
    /// True when the immediately preceding flag-setting op captured `B.cond` into `RBP` bit 0.
    fused_bcond_ready: bool,
    cold: Vec<ColdStub>,
    pending_exits: Vec<PendingExit>,
}

impl A64Lowerer {
    fn lower_block(&mut self, ops: &[A64Op]) -> (usize, usize) {
        let mut chain_entry_offset = 0;
        let mut entry_offset = 0;
        let chain_exit_stub = self.linkable.then(|| self.a.new_label());
        if let Some(exit_stub) = chain_exit_stub {
            // Offset 0: `backedge_entry` (backward/self direct links; RDX = CTX_EXECUTED).
            self.a.mov_rm(Reg::R9, Reg::R12, offsets::CTX_STOP_FLAG);
            self.a.movzx8_rm(Reg::R9, Reg::R9, 0);
            self.a.test32_rr(Reg::R9, Reg::R9);
            self.a.jcc(Cond::Ne, exit_stub);

            // `chain_entry` (forward direct links; RDX = CTX_EXECUTED).
            chain_entry_offset = self.a.pos();
            self.a.add_ri32(Reg::Rdx, self.insn_count as i32);
            self.a.cmp_rm(Reg::Rdx, Reg::R12, offsets::CTX_BUDGET);
            self.a.jcc(Cond::A, exit_stub);

            // `entry` (used by `run_jit` and `JitDispatchTable`).
            entry_offset = self.a.pos();
        }

        let mut terminated = false;

        for (index, op) in ops.iter().enumerate() {
            let pc = self.start_pc.wrapping_add(op.offset as u64);
            let next_pc = pc.wrapping_add(4);
            self.next_bcond = match ops.get(index + 1) {
                Some(A64Op {
                    inst: A64Inst::Bcond { cond, .. },
                    ..
                }) => Some(*cond),
                _ => None,
            };
            if !matches!(op.inst, A64Inst::Bcond { .. }) {
                self.fused_bcond_ready = false;
            }
            if self.lower_op(op, index, pc, next_pc) {
                terminated = true;
                break;
            }
        }

        if !terminated {
            // Fallthrough to the instruction immediately after this block.
            self.regs.flush_dirty(&mut self.a);
            self.emit_commit_executed(self.insn_count);
            self.emit_static_link(self.end_pc);
        }

        self.emit_cold_stubs(chain_exit_stub);
        (chain_entry_offset, entry_offset)
    }

    /// Add `delta` to `CTX_EXECUTED` and keep the updated total in `RDX` without
    /// modifying x86 EFLAGS.
    fn emit_commit_executed(&mut self, delta: usize) {
        self.a.mov_rm(Reg::Rdx, Reg::R12, offsets::CTX_EXECUTED);
        self.a.lea_disp(Reg::Rdx, Reg::Rdx, delta as i32);
        self.a.mov_mr(Reg::R12, offsets::CTX_EXECUTED, Reg::Rdx);
    }

    /// Emit a patchable 5-byte `jmp rel32` for a static A64 successor, assuming
    /// `CTX_EXECUTED` was already updated and resides in `RDX`.
    fn emit_static_link(&mut self, target_pc: u64) {
        if !self.linkable {
            self.a.mov_ri64(Reg::Rcx, target_pc);
            self.a.xor32_rr(Reg::R8, Reg::R8);
            self.a.jmp_m(Reg::R14, offsets::HELPERS_DISPATCH_A64);
            return;
        }
        let site_offset = self.a.pos();
        let unlink_label = self.a.new_label();
        self.a.jmp(unlink_label);
        self.pending_exits.push(PendingExit {
            site_offset,
            unlink_label,
            target_pc,
            is_backedge: target_pc <= self.start_pc,
        });
    }

    /// Emit a conditional two-way static exit preserving EFLAGS set by the
    /// caller's compare/test instruction.
    fn emit_cond_static_link(&mut self, cond: Cond, target_pc: u64, next_pc: u64, executed: usize) {
        self.emit_commit_executed(executed);
        let taken = self.a.new_label();
        self.a.jcc(cond, taken);
        self.emit_static_link(next_pc);
        self.a.bind(taken);
        self.emit_static_link(target_pc);
    }

    fn emit_cold_stubs(&mut self, chain_exit_stub: Option<Label>) {
        if let Some(exit_stub) = chain_exit_stub {
            self.a.bind(exit_stub);
            self.a.mov_ri64(Reg::Rax, self.start_pc);
            self.a.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
            self.a.jmp_m(Reg::R14, offsets::HELPERS_EXIT);
        }
        for i in 0..self.pending_exits.len() {
            let unlink_label = self.pending_exits[i].unlink_label;
            let target_pc = self.pending_exits[i].target_pc;
            self.a.bind(unlink_label);
            self.a.mov_ri64(Reg::Rcx, target_pc);
            self.a.xor32_rr(Reg::R8, Reg::R8);
            self.a.jmp_m(Reg::R14, offsets::HELPERS_DISPATCH_A64);
        }
        let stubs = std::mem::take(&mut self.cold);
        for stub in stubs {
            match stub {
                ColdStub::Load {
                    slow,
                    done,
                    pre,
                    size,
                    signed,
                    index,
                    pc,
                } => {
                    self.a.bind(slow);
                    pre.emit_flush_dirty(&mut self.a);
                    self.a.emit_slow_mem_load(size, signed, index, pc);
                    pre.emit_reload_caller_saved(&mut self.a);
                    self.a.jmp(done);
                }
                ColdStub::Store {
                    slow,
                    done,
                    pre,
                    post,
                    size,
                    writeback,
                    index,
                    pc,
                    next_pc,
                } => {
                    self.a.bind(slow);
                    pre.emit_flush_dirty(&mut self.a);
                    self.a.emit_slow_store_element(size, index, pc);
                    if let Some((rn, delta)) = writeback {
                        self.a.add_ri32(Reg::Rbp, i32::from(delta));
                        self.store_gp_or_sp_mem(rn, Reg::Rbp);
                    }
                    self.a.commit_store(index, next_pc);
                    post.emit_reload_all(&mut self.a);
                    self.a.jmp(done);
                }
                ColdStub::PairTransfer {
                    slow,
                    done,
                    pre,
                    post,
                    transfer,
                    index,
                    pc,
                    next_pc,
                } => {
                    self.emit_cold_pair_transfer(
                        slow, done, pre, post, transfer, index, pc, next_pc,
                    );
                }
                ColdStub::Fallback {
                    slow,
                    done,
                    pre,
                    post,
                    op_ptr,
                    index,
                    pc,
                    next_pc,
                } => {
                    self.a.bind(slow);
                    pre.emit_flush_dirty(&mut self.a);
                    self.a.mov_rr(Reg::Rdi, Reg::R12);
                    self.a.mov_ri64(Reg::Rsi, op_ptr as usize as u64);
                    self.a.mov_ri64(Reg::Rdx, pc);
                    self.a
                        .mov_rm(Reg::Rax, Reg::R14, offsets::HELPERS_EXEC_A64_OP);
                    self.a.call_r(Reg::Rax);
                    let not_ok = self.a.new_label();
                    self.a.cmp32_ri32(Reg::Rax, HELPER_OK as i32);
                    self.a.jcc(Cond::Ne, not_ok);
                    post.emit_reload_all(&mut self.a);
                    self.a.jmp(done);
                    self.a.bind(not_ok);
                    let not_smc = self.a.new_label();
                    self.a.cmp32_ri32(Reg::Rax, HELPER_SMC as i32);
                    self.a.jcc(Cond::Ne, not_smc);
                    self.a.emit_smc_exit(index, next_pc);
                    self.a.bind(not_smc);
                    self.a.emit_fault_exit(index, pc);
                }
            }
        }
    }

    // ===== Guest Register Accessors =====

    fn reg_offset(reg: u8) -> i32 {
        offsets::STATE_REGS + (reg as i32) * 8
    }

    fn preload_gp(&mut self, reg: u8) {
        if reg <= 30 {
            self.regs.preload(&mut self.a, reg);
        }
    }

    fn load_gp_mem(&mut self, dst: Reg, reg: u8) {
        if reg <= 30 {
            self.a.mov_rm(dst, Reg::Rbx, Self::reg_offset(reg));
        } else {
            self.a.xor32_rr(dst, dst);
        }
    }

    fn store_gp_mem(&mut self, reg: u8, src: Reg) {
        if reg <= 30 {
            self.a.mov_mr(Reg::Rbx, Self::reg_offset(reg), src);
        }
    }

    fn store_gp_or_sp_mem(&mut self, reg: u8, src: Reg) {
        if reg <= 30 {
            self.a.mov_mr(Reg::Rbx, Self::reg_offset(reg), src);
        } else if reg == 31 {
            self.a.mov_mr(Reg::Rbx, offsets::STATE_SP, src);
        }
    }

    fn load_gp(&mut self, dst: Reg, reg: u8) {
        if reg <= 30 {
            self.regs.load64(&mut self.a, dst, reg);
        } else {
            self.a.xor32_rr(dst, dst);
        }
    }

    fn load_gp32(&mut self, dst: Reg, reg: u8) {
        if reg <= 30 {
            self.regs.load32(&mut self.a, dst, reg);
        } else {
            self.a.xor32_rr(dst, dst);
        }
    }

    fn store_gp(&mut self, reg: u8, src: Reg) {
        if reg <= 30 {
            self.regs.store64(&mut self.a, reg, src);
        }
    }

    fn store_gp32(&mut self, reg: u8, src: Reg) {
        if reg <= 30 {
            self.regs.store32(&mut self.a, reg, src);
        }
    }

    #[inline(always)]
    fn vreg_offset(reg: u8) -> i32 {
        offsets::STATE_VREGS + i32::from(reg) * 16
    }

    fn store_scalar_fp(&mut self, rd: u8, is_64: bool, src: Xmm) {
        let off = Self::vreg_offset(rd);
        self.a.mov_scalar_mr_xmm(is_64, Reg::Rbx, off, src);
        if !is_64 {
            self.a.mov32_mi(Reg::Rbx, off + 4, 0);
        }
        self.a.mov64_mi32(Reg::Rbx, off + 8, 0);
    }

    fn emit_scalar_fp(&mut self, rd: u8, rn: u8, rm: u8, is_64: bool, opcode: u8) {
        self.a
            .mov_scalar_xmm_rm(is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
        self.a
            .mov_scalar_xmm_rm(is_64, Xmm::Xmm1, Reg::Rbx, Self::vreg_offset(rm));
        self.a.scalar_fp_rr(is_64, opcode, Xmm::Xmm0, Xmm::Xmm1);
        self.store_scalar_fp(rd, is_64, Xmm::Xmm0);
    }

    fn emit_scalar_fp_unary(
        &mut self,
        rd: u8,
        rn: u8,
        is_64: bool,
        opcode: u8,
        bitwise_mask: Option<u64>,
    ) {
        self.a
            .mov_scalar_xmm_rm(is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(rn));
        if let Some(mask) = bitwise_mask {
            if is_64 {
                self.a.mov_ri64(Reg::Rax, mask);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
            } else {
                self.a.mov_ri32(Reg::Rax, mask as u32);
                self.a.movd_xmm_r32(Xmm::Xmm1, Reg::Rax);
            }
            self.a
                .scalar_fp_bitwise_rr(is_64, opcode, Xmm::Xmm0, Xmm::Xmm1);
        } else {
            self.a.scalar_fp_unary_rr(is_64, opcode, Xmm::Xmm0);
        }
        self.store_scalar_fp(rd, is_64, Xmm::Xmm0);
    }

    fn emit_fp_to_gp(&mut self, rd: u8, rn: u8, is_64: bool) {
        if is_64 {
            self.a.mov_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(rn));
            self.store_gp(rd, Reg::Rax);
        } else {
            self.a.mov32_rm(Reg::Rax, Reg::Rbx, Self::vreg_offset(rn));
            self.store_gp32(rd, Reg::Rax);
        }
    }

    fn emit_gp_to_fp(&mut self, rd: u8, rn: u8, is_64: bool) {
        self.load_gp(Reg::Rax, rn);
        if !is_64 {
            self.a.mov32_rr(Reg::Rax, Reg::Rax);
        }
        self.a.mov_mr(Reg::Rbx, Self::vreg_offset(rd), Reg::Rax);
        self.a.mov64_mi32(Reg::Rbx, Self::vreg_offset(rd) + 8, 0);
    }

    fn load_gp_or_sp(&mut self, dst: Reg, reg: u8) {
        if reg <= 31 {
            self.regs.load64(&mut self.a, dst, reg);
        } else {
            self.a.xor32_rr(dst, dst);
        }
    }

    fn load_gp_or_sp_plus(&mut self, dst: Reg, reg: u8, offset: i32) {
        if reg <= 31 {
            if let Some(host) = self.regs.lookup(reg) {
                if offset == 0 {
                    self.a.mov_rr(dst, host);
                } else {
                    self.a.lea_disp(dst, host, offset);
                }
                return;
            }
            self.regs.load64(&mut self.a, dst, reg);
            if offset != 0 {
                self.a.add_ri32(dst, offset);
            }
        } else {
            self.a.mov_ri64(dst, offset as i64 as u64);
        }
    }

    fn load_gp_or_sp32(&mut self, dst: Reg, reg: u8) {
        if reg <= 31 {
            self.regs.load32(&mut self.a, dst, reg);
        } else {
            self.a.xor32_rr(dst, dst);
        }
    }

    fn store_gp_or_sp(&mut self, reg: u8, src: Reg) {
        if reg <= 31 {
            self.regs.store64(&mut self.a, reg, src);
        }
    }

    fn store_gp_or_sp32(&mut self, reg: u8, src: Reg) {
        if reg <= 31 {
            self.regs.store32(&mut self.a, reg, src);
        }
    }

    // ===== Shifts / Extends =====

    fn emit_shift_imm(&mut self, reg: Reg, shift_type: u8, amount: u8, is_64: bool) {
        let amt = if is_64 { amount & 63 } else { amount & 31 };
        if is_64 {
            match shift_type {
                0 => self.a.shl_ri(reg, amt),
                1 => self.a.shr_ri(reg, amt),
                2 => self.a.sar_ri(reg, amt),
                3 => self.a.ror_ri(reg, amt),
                _ => {}
            }
        } else {
            match shift_type {
                0 => self.a.shl32_ri(reg, amt),
                1 => self.a.shr32_ri(reg, amt),
                2 => self.a.sar32_ri(reg, amt),
                3 => self.a.ror32_ri(reg, amt),
                _ => {}
            }
        }
    }

    fn emit_extend(&mut self, reg: Reg, extend_type: u8, amount: u8) {
        match extend_type {
            0b000 => self.a.movzx8_rr(reg, reg),
            0b001 => self.a.movzx16_rr(reg, reg),
            0b010 => self.a.mov32_rr(reg, reg),
            0b011 | 0b111 => {}
            0b100 => self.a.movsx8_rr(reg, reg),
            0b101 => self.a.movsx16_rr(reg, reg),
            0b110 => self.a.movsx32_rr(reg, reg),
            _ => {}
        }
        if amount > 0 {
            self.a.shl_ri(reg, amount & 63);
        }
    }

    // ===== Flags Packing & Condition Evaluation =====
    fn emit_pack_arith_flags(&mut self, is_sub: bool) {
        if let Some(arm_cond) = self.next_bcond {
            let kind = if is_sub {
                FlagProducer::Sub
            } else {
                FlagProducer::Add
            };
            if let Some(x86_cond) = arm_cond_to_x86(arm_cond, kind) {
                self.a.setcc(x86_cond, Reg::Rbp);
                self.fused_bcond_ready = true;
            }
        }
        self.a.pack_arith_flags(is_sub);
    }

    /// Capture live x86-64 `SF`/`ZF` after a bitwise logical op (`C=0, V=0`).
    fn emit_pack_logic_flags(&mut self) {
        if let Some(arm_cond) = self.next_bcond
            && let Some(x86_cond) = arm_cond_to_x86(arm_cond, FlagProducer::Logic)
        {
            self.a.setcc(x86_cond, Reg::Rbp);
            self.fused_bcond_ready = true;
        }
        self.a.setcc(Cond::S, Reg::Rcx);
        self.a.setcc(Cond::E, Reg::Rdx);
        self.a.movzx8_rr(Reg::Rcx, Reg::Rcx);
        self.a.movzx8_rr(Reg::Rdx, Reg::Rdx);
        self.a.shl32_ri(Reg::Rcx, 31);
        self.a.shl32_ri(Reg::Rdx, 30);
        self.a.or32_rr(Reg::Rcx, Reg::Rdx);
        self.a.mov32_mr(Reg::Rbx, offsets::STATE_NZCV, Reg::Rcx);
    }

    fn emit_block_tail(&mut self, executed: usize) {
        self.a
            .add64_mi32(Reg::R12, offsets::CTX_EXECUTED, executed as i32);
        self.a.dispatch(crate::interp::GuestArch::AArch64);
    }

    // ===== Fallback Trampoline For Unlowered Ops (SIMD/FP/Crypto/Atomics) =====

    fn emit_fallback_op(&mut self, op: &A64Op, insn_index: usize, pc: u64, next_pc: u64) -> bool {
        self.regs.flush_and_clear(&mut self.a);
        let op_ptr = (op as *const A64Op) as usize as u64;
        self.a.mov_rr(Reg::Rdi, Reg::R12);
        self.a.mov_ri64(Reg::Rsi, op_ptr);
        self.a.mov_ri64(Reg::Rdx, pc);
        self.a
            .mov_rm(Reg::Rax, Reg::R14, offsets::HELPERS_EXEC_A64_OP);
        self.a.call_r(Reg::Rax);

        let ok = self.a.new_label();
        let not_smc = self.a.new_label();
        let not_branch = self.a.new_label();
        let not_svc = self.a.new_label();
        let not_brk = self.a.new_label();

        self.a.cmp32_ri32(Reg::Rax, HELPER_OK as i32);
        self.a.jcc(Cond::E, ok);

        self.a.cmp32_ri32(Reg::Rax, HELPER_SMC as i32);
        self.a.jcc(Cond::Ne, not_smc);
        self.a.emit_smc_exit(insn_index, next_pc);

        self.a.bind(not_smc);
        self.a.cmp32_ri32(Reg::Rax, HELPER_BRANCH as i32);
        self.a.jcc(Cond::Ne, not_branch);
        self.emit_block_tail(insn_index + 1);

        self.a.bind(not_branch);
        self.a.cmp32_ri32(Reg::Rax, HELPER_SVC as i32);
        self.a.jcc(Cond::Ne, not_svc);
        self.a
            .add64_mi32(Reg::R12, offsets::CTX_EXECUTED, (insn_index + 1) as i32);
        self.a.emit_exit(EXIT_SVC);

        self.a.bind(not_svc);
        self.a.cmp32_ri32(Reg::Rax, HELPER_BRK as i32);
        self.a.jcc(Cond::Ne, not_brk);
        self.a
            .add64_mi32(Reg::R12, offsets::CTX_EXECUTED, (insn_index + 1) as i32);
        self.a.emit_exit(EXIT_BRK);

        self.a.bind(not_brk);
        self.a.emit_fault_exit(insn_index, pc);

        self.a.bind(ok);
        false
    }

    // ===== Per-Instruction Lowering =====
    // Returns `true` if the instruction emitted a block-terminating control transfer.

    fn lower_op(&mut self, op: &A64Op, index: usize, pc: u64, next_pc: u64) -> bool {
        match &op.inst {
            A64Inst::FmovReg { rd, rn, is_64 } => {
                self.a
                    .mov_scalar_xmm_rm(*is_64, Xmm::Xmm0, Reg::Rbx, Self::vreg_offset(*rn));
                self.store_scalar_fp(*rd, *is_64, Xmm::Xmm0);
                false
            }
            A64Inst::FmovFromGp { rd, rn, is_64 } => {
                self.emit_gp_to_fp(*rd, *rn, *is_64);
                false
            }
            A64Inst::FmovToGp { rd, rn, is_64 } => {
                self.emit_fp_to_gp(*rd, *rn, *is_64);
                false
            }
            A64Inst::Fadd { rd, rn, rm, is_64 } => {
                self.emit_scalar_fp(*rd, *rn, *rm, *is_64, 0x58);
                false
            }
            A64Inst::Fsub { rd, rn, rm, is_64 } => {
                self.emit_scalar_fp(*rd, *rn, *rm, *is_64, 0x5C);
                false
            }
            A64Inst::Fmul { rd, rn, rm, is_64 } => {
                self.emit_scalar_fp(*rd, *rn, *rm, *is_64, 0x59);
                false
            }
            A64Inst::Fdiv { rd, rn, rm, is_64 } => {
                self.emit_scalar_fp(*rd, *rn, *rm, *is_64, 0x5E);
                false
            }
            A64Inst::Fabs { rd, rn, is_64 } => {
                let mask = if *is_64 {
                    0x7fff_ffff_ffff_ffff
                } else {
                    0x7fff_ffff
                };
                self.emit_scalar_fp_unary(*rd, *rn, *is_64, 0x54, Some(mask));
                false
            }
            A64Inst::Fneg { rd, rn, is_64 } => {
                let mask = if *is_64 {
                    0x8000_0000_0000_0000
                } else {
                    0x8000_0000
                };
                self.emit_scalar_fp_unary(*rd, *rn, *is_64, 0x57, Some(mask));
                false
            }
            A64Inst::Fsqrt { rd, rn, is_64 } => {
                self.emit_scalar_fp_unary(*rd, *rn, *is_64, 0x51, None);
                false
            }
            // ===== Wide Immediate Moves =====
            A64Inst::Movz { rd, imm16, shift } => {
                let val = (*imm16 as u64) << shift;
                self.a.mov_ri64(Reg::Rax, val);
                self.store_gp(*rd, Reg::Rax);
                false
            }
            A64Inst::Movk {
                rd,
                imm16,
                shift,
                is_64,
            } => {
                let mask = !(0xFFFFu64 << shift);
                let inserted = (*imm16 as u64) << shift;
                self.load_gp(Reg::Rax, *rd);
                self.a.mov_ri64(Reg::Rcx, mask);
                self.a.and_rr(Reg::Rax, Reg::Rcx);
                if inserted != 0 {
                    self.a.mov_ri64(Reg::Rcx, inserted);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                }
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Movn {
                rd,
                imm16,
                shift,
                is_64,
            } => {
                let val = if *is_64 {
                    !((*imm16 as u64) << shift)
                } else {
                    (!((*imm16 as u32) << shift)) as u64
                };
                self.a.mov_ri64(Reg::Rax, val);
                self.store_gp(*rd, Reg::Rax);
                false
            }

            // ===== Arithmetic (Immediate) =====
            A64Inst::AddImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            } => {
                let imm = if *shift {
                    (*imm12 as u32) << 12
                } else {
                    *imm12 as u32
                };
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    if imm != 0 {
                        self.a.add_ri32(Reg::Rax, imm as i32);
                    }
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    if imm != 0 {
                        self.a.add32_ri32(Reg::Rax, imm as i32);
                    }
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::AddImmSP {
                rd,
                rn,
                imm12,
                shift,
            } => {
                let imm = if *shift {
                    (*imm12 as u32) << 12
                } else {
                    *imm12 as u32
                };
                self.load_gp_or_sp(Reg::Rax, *rn);
                if imm != 0 {
                    self.a.add_ri32(Reg::Rax, imm as i32);
                }
                self.store_gp_or_sp(*rd, Reg::Rax);
                false
            }
            A64Inst::SubImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            } => {
                let imm = if *shift {
                    (*imm12 as u32) << 12
                } else {
                    *imm12 as u32
                };
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    if imm != 0 {
                        self.a.sub_ri32(Reg::Rax, imm as i32);
                    }
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    if imm != 0 {
                        self.a.sub32_ri32(Reg::Rax, imm as i32);
                    }
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::AddsImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            } => {
                let imm = if *shift {
                    (*imm12 as u32) << 12
                } else {
                    *imm12 as u32
                };
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    self.a.add_ri32(Reg::Rax, imm as i32);
                    self.emit_pack_arith_flags(false);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    self.a.add32_ri32(Reg::Rax, imm as i32);
                    self.emit_pack_arith_flags(false);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::SubsImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            } => {
                let imm = if *shift {
                    (*imm12 as u32) << 12
                } else {
                    *imm12 as u32
                };
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    self.a.sub_ri32(Reg::Rax, imm as i32);
                    self.emit_pack_arith_flags(true);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    self.a.sub32_ri32(Reg::Rax, imm as i32);
                    self.emit_pack_arith_flags(true);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }

            // ===== Arithmetic (Register) =====
            A64Inst::AddReg {
                rd,
                rn,
                rm,
                shift,
                amount,
                is_64,
            } => {
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, true);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, false);
                    self.a.add32_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::SubReg {
                rd,
                rn,
                rm,
                shift,
                amount,
                is_64,
            } => {
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, true);
                    self.a.sub_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, false);
                    self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::AddsReg {
                rd,
                rn,
                rm,
                shift,
                amount,
                is_64,
            } => {
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, true);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(false);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, false);
                    self.a.add32_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(false);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::SubsReg {
                rd,
                rn,
                rm,
                shift,
                amount,
                is_64,
            } => {
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, true);
                    self.a.sub_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(true);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rcx, *rm);
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, false);
                    self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(true);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }

            // ===== Arithmetic (Extended Register) =====
            A64Inst::AddExt {
                rd,
                rn,
                rm,
                extend,
                amount,
                is_64,
            } => {
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    self.a.add32_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::SubExt {
                rd,
                rn,
                rm,
                extend,
                amount,
                is_64,
            } => {
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    self.a.sub_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::AddsExt {
                rd,
                rn,
                rm,
                extend,
                amount,
                is_64,
            } => {
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(false);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    self.a.add32_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(false);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::SubsExt {
                rd,
                rn,
                rm,
                extend,
                amount,
                is_64,
            } => {
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                if *is_64 {
                    self.load_gp_or_sp(Reg::Rax, *rn);
                    self.a.sub_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(true);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp_or_sp32(Reg::Rax, *rn);
                    self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_arith_flags(true);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }

            // ===== Logical (Immediate) =====
            A64Inst::AndImm {
                rd,
                rn,
                immr,
                imms,
                n,
                is_64,
            } => {
                let imm = CpuState::decode_bitmask(*is_64, *n, *immr, *imms).unwrap_or(0);
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.mov_ri64(Reg::Rcx, imm);
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.and32_ri32(Reg::Rax, imm as i32);
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::OrrImm {
                rd,
                rn,
                immr,
                imms,
                n,
                is_64,
            } => {
                let imm = CpuState::decode_bitmask(*is_64, *n, *immr, *imms).unwrap_or(0);
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.mov_ri64(Reg::Rcx, imm);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.or32_ri32(Reg::Rax, imm as i32);
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::EorImm {
                rd,
                rn,
                immr,
                imms,
                n,
                is_64,
            } => {
                let imm = CpuState::decode_bitmask(*is_64, *n, *immr, *imms).unwrap_or(0);
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.mov_ri64(Reg::Rcx, imm);
                    self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp_or_sp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.xor32_ri32(Reg::Rax, imm as i32);
                    self.store_gp_or_sp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::AndsImm {
                rd,
                rn,
                immr,
                imms,
                n,
                is_64,
            } => {
                let imm = CpuState::decode_bitmask(*is_64, *n, *immr, *imms).unwrap_or(0);
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.mov_ri64(Reg::Rcx, imm);
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    self.emit_pack_logic_flags();
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.and32_ri32(Reg::Rax, imm as i32);
                    self.emit_pack_logic_flags();
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }

            // ===== Logical (Register) =====
            A64Inst::LogicalReg {
                op,
                width,
                rd,
                rn,
                rm,
                shift,
                amount,
            } => {
                let load = match width {
                    Width::W32 => Self::load_gp32,
                    Width::W64 => Self::load_gp,
                };
                load(self, Reg::Rcx, *rm);
                if *amount != 0 {
                    self.emit_shift_imm(Reg::Rcx, *shift, *amount, *width == Width::W64);
                }
                if op.inverts_rhs() {
                    match width {
                        Width::W32 => self.a.not32_r(Reg::Rcx),
                        Width::W64 => self.a.not_r(Reg::Rcx),
                    }
                }
                // MOV/MVN aliases. All 32-bit writes already clear the upper half.
                if *rn == 31 && op.kind() == LogicalKind::Or {
                    self.store_gp(*rd, Reg::Rcx);
                    return false;
                }
                load(self, Reg::Rax, *rn);
                match (width, op.kind()) {
                    (Width::W32, LogicalKind::And) => self.a.and32_rr(Reg::Rax, Reg::Rcx),
                    (Width::W32, LogicalKind::Or) => self.a.or32_rr(Reg::Rax, Reg::Rcx),
                    (Width::W32, LogicalKind::Xor) => self.a.xor32_rr(Reg::Rax, Reg::Rcx),
                    (Width::W64, LogicalKind::And) => self.a.and_rr(Reg::Rax, Reg::Rcx),
                    (Width::W64, LogicalKind::Or) => self.a.or_rr(Reg::Rax, Reg::Rcx),
                    (Width::W64, LogicalKind::Xor) => self.a.xor_rr(Reg::Rax, Reg::Rcx),
                }
                if op.sets_flags() {
                    self.emit_pack_logic_flags();
                }
                self.store_gp(*rd, Reg::Rax);
                false
            }

            // ===== Shifts (Variable) =====
            A64Inst::Lslv { rd, rn, rm, is_64 } => {
                self.load_gp(Reg::Rax, *rn);
                self.load_gp(Reg::Rcx, *rm);
                if *is_64 {
                    self.a.shl_cl(Reg::Rax);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.a.shl32_cl(Reg::Rax);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Lsrv { rd, rn, rm, is_64 } => {
                self.load_gp(Reg::Rax, *rn);
                self.load_gp(Reg::Rcx, *rm);
                if *is_64 {
                    self.a.shr_cl(Reg::Rax);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.a.shr32_cl(Reg::Rax);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Asrv { rd, rn, rm, is_64 } => {
                self.load_gp(Reg::Rax, *rn);
                self.load_gp(Reg::Rcx, *rm);
                if *is_64 {
                    self.a.sar_cl(Reg::Rax);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.a.sar32_cl(Reg::Rax);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Rorv { rd, rn, rm, is_64 } => {
                self.load_gp(Reg::Rax, *rn);
                self.load_gp(Reg::Rcx, *rm);
                if *is_64 {
                    self.a.ror_cl(Reg::Rax);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.a.ror32_cl(Reg::Rax);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }

            A64Inst::Integer { op, rd, rn, rm } => {
                self.emit_integer(*op, *rd, *rn, *rm);
                false
            }
            A64Inst::Smulh { rd, rn, rm } => {
                self.load_gp(Reg::Rax, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.a.imul_r(Reg::Rcx);
                self.store_gp(*rd, Reg::Rdx);
                false
            }
            A64Inst::Umulh { rd, rn, rm } => {
                self.load_gp(Reg::Rax, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.a.mul_r(Reg::Rcx);
                self.store_gp(*rd, Reg::Rdx);
                false
            }
            A64Inst::Udiv { rd, rn, rm, is_64 } => {
                let is_zero = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.load_gp(Reg::Rcx, *rm);
                if !*is_64 {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
                }
                self.regs.set_frozen(true);
                self.a.test_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cond::E, is_zero);
                self.load_gp(Reg::Rax, *rn);
                if !*is_64 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rax);
                }
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                self.a.div_r(Reg::Rcx);
                self.a.jmp(done);
                self.a.bind(is_zero);
                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                self.a.bind(done);
                self.regs.set_frozen(false);
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Sdiv { rd, rn, rm, is_64 } => {
                let is_zero = self.a.new_label();
                let do_div = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.load_gp(Reg::Rcx, *rm);
                if !*is_64 {
                    self.a.movsx32_rr(Reg::Rcx, Reg::Rcx);
                }
                self.regs.set_frozen(true);
                self.a.test_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cond::E, is_zero);
                self.load_gp(Reg::Rax, *rn);
                if *is_64 {
                    // Guard i64::MIN / -1 -> i64::MIN (x86 IDIV would trap #DE).
                    self.a.cmp_ri32(Reg::Rcx, -1);
                    self.a.jcc(Cond::Ne, do_div);
                    self.a.mov_ri64(Reg::Rdi, i64::MIN as u64);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdi);
                    self.a.jcc(Cond::E, done);
                } else {
                    self.a.movsx32_rr(Reg::Rax, Reg::Rax);
                }
                self.a.bind(do_div);
                self.a.cqo();
                self.a.idiv_r(Reg::Rcx);
                self.a.jmp(done);
                self.a.bind(is_zero);
                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                self.a.bind(done);
                self.regs.set_frozen(false);
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }

            // ===== Byte / Bit Single-Source Ops =====
            A64Inst::Rbit { rd, rn, sf } => {
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.bswap64(Reg::Rax);
                    for (mask, shift) in [
                        (0x0F0F_0F0F_0F0F_0F0Fu64, 4u8),
                        (0x3333_3333_3333_3333u64, 2u8),
                        (0x5555_5555_5555_5555u64, 1u8),
                    ] {
                        self.a.mov_ri64(Reg::Rdx, mask);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.and_rr(Reg::Rax, Reg::Rdx);
                        self.a.shl_ri(Reg::Rax, shift);
                        self.a.shr_ri(Reg::Rcx, shift);
                        self.a.and_rr(Reg::Rcx, Reg::Rdx);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                    }
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.bswap32(Reg::Rax);
                    for (mask, shift) in [
                        (0x0F0F_0F0Fi32, 4u8),
                        (0x3333_3333i32, 2u8),
                        (0x5555_5555i32, 1u8),
                    ] {
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.and32_ri32(Reg::Rax, mask);
                        self.a.shl32_ri(Reg::Rax, shift);
                        self.a.shr32_ri(Reg::Rcx, shift);
                        self.a.and32_ri32(Reg::Rcx, mask);
                        self.a.or32_rr(Reg::Rax, Reg::Rcx);
                    }
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Rev16 { rd, rn, sf } => {
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.mov_ri64(Reg::Rdx, 0x00FF_00FF_00FF_00FF);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.and_rr(Reg::Rax, Reg::Rdx);
                    self.a.shl_ri(Reg::Rax, 8);
                    self.a.shr_ri(Reg::Rcx, 8);
                    self.a.and_rr(Reg::Rcx, Reg::Rdx);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                    self.a.and32_ri32(Reg::Rax, 0x00FF_00FF);
                    self.a.shl32_ri(Reg::Rax, 8);
                    self.a.shr32_ri(Reg::Rcx, 8);
                    self.a.and32_ri32(Reg::Rcx, 0x00FF_00FF);
                    self.a.or32_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Rev64 { rd, rn } => {
                self.load_gp(Reg::Rax, *rn);
                self.a.bswap64(Reg::Rax);
                self.store_gp(*rd, Reg::Rax);
                false
            }
            A64Inst::Rev32 { rd, rn, sf } => {
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.bswap32(Reg::Rax);
                    self.a.shr_ri(Reg::Rcx, 32);
                    self.a.bswap32(Reg::Rcx);
                    self.a.shl_ri(Reg::Rcx, 32);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.bswap32(Reg::Rax);
                    self.store_gp(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Clz { rd, rn, sf } => {
                let is_zero = self.a.new_label();
                let done = self.a.new_label();
                if *sf {
                    self.load_gp(Reg::Rcx, *rn);
                    self.a.test_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cond::E, is_zero);
                    self.a.bsr64(Reg::Rax, Reg::Rcx);
                    self.a.xor32_ri32(Reg::Rax, 63);
                    self.a.jmp(done);
                    self.a.bind(is_zero);
                    self.a.mov_ri32(Reg::Rax, 64);
                } else {
                    self.load_gp32(Reg::Rcx, *rn);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cond::E, is_zero);
                    self.a.bsr32(Reg::Rax, Reg::Rcx);
                    self.a.xor32_ri32(Reg::Rax, 31);
                    self.a.jmp(done);
                    self.a.bind(is_zero);
                    self.a.mov_ri32(Reg::Rax, 32);
                }
                self.a.bind(done);
                self.store_gp(*rd, Reg::Rax);
                false
            }
            A64Inst::Cls { rd, rn, sf } => {
                let all_same = self.a.new_label();
                let done = self.a.new_label();
                if *sf {
                    self.load_gp(Reg::Rcx, *rn);
                    self.a.mov_rr(Reg::Rax, Reg::Rcx);
                    self.a.sar_ri(Reg::Rax, 63);
                    self.a.xor_rr(Reg::Rcx, Reg::Rax);
                    self.a.test_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cond::E, all_same);
                    self.a.bsr64(Reg::Rax, Reg::Rcx);
                    self.a.xor32_ri32(Reg::Rax, 63);
                    self.a.sub32_ri32(Reg::Rax, 1);
                    self.a.jmp(done);
                    self.a.bind(all_same);
                    self.a.mov_ri32(Reg::Rax, 63);
                } else {
                    self.load_gp32(Reg::Rcx, *rn);
                    self.a.mov32_rr(Reg::Rax, Reg::Rcx);
                    self.a.sar32_ri(Reg::Rax, 31);
                    self.a.xor32_rr(Reg::Rcx, Reg::Rax);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cond::E, all_same);
                    self.a.bsr32(Reg::Rax, Reg::Rcx);
                    self.a.xor32_ri32(Reg::Rax, 31);
                    self.a.sub32_ri32(Reg::Rax, 1);
                    self.a.jmp(done);
                    self.a.bind(all_same);
                    self.a.mov_ri32(Reg::Rax, 31);
                }
                self.a.bind(done);
                self.store_gp(*rd, Reg::Rax);
                false
            }

            // ===== Conditional Select & Compare =====
            A64Inst::Csel {
                rd,
                rn,
                rm,
                cond,
                is_64,
            } => {
                let take_rn = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.preload_gp(*rm);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, take_rn);
                self.load_gp(Reg::Rax, *rm);
                self.a.jmp(done);
                self.a.bind(take_rn);
                self.load_gp(Reg::Rax, *rn);
                self.a.bind(done);
                self.regs.set_frozen(false);
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Csinc {
                rd,
                rn,
                rm,
                cond,
                is_64,
            } => {
                let take_rn = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.preload_gp(*rm);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, take_rn);
                self.load_gp(Reg::Rax, *rm);
                self.a.add_ri32(Reg::Rax, 1);
                self.a.jmp(done);
                self.a.bind(take_rn);
                self.load_gp(Reg::Rax, *rn);
                self.a.bind(done);
                self.regs.set_frozen(false);
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Csinv {
                rd,
                rn,
                rm,
                cond,
                is_64,
            } => {
                let take_rn = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.preload_gp(*rm);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, take_rn);
                self.load_gp(Reg::Rax, *rm);
                self.a.not_r(Reg::Rax);
                self.a.jmp(done);
                self.a.bind(take_rn);
                self.load_gp(Reg::Rax, *rn);
                self.a.bind(done);
                self.regs.set_frozen(false);
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Csneg {
                rd,
                rn,
                rm,
                cond,
                is_64,
            } => {
                let take_rn = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.preload_gp(*rm);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, take_rn);
                self.load_gp(Reg::Rax, *rm);
                self.a.neg_r(Reg::Rax);
                self.a.jmp(done);
                self.a.bind(take_rn);
                self.load_gp(Reg::Rax, *rn);
                self.a.bind(done);
                self.regs.set_frozen(false);
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::CcmpImm {
                rn,
                imm5,
                nzcv,
                cond,
                sf,
            } => {
                self.next_bcond = None;
                let do_cmp = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, do_cmp);
                self.a
                    .mov32_mi(Reg::Rbx, offsets::STATE_NZCV, (*nzcv as u32) << 28);
                self.a.jmp(done);
                self.a.bind(do_cmp);
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.sub_ri32(Reg::Rax, *imm5 as i32);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.sub32_ri32(Reg::Rax, *imm5 as i32);
                }
                self.emit_pack_arith_flags(true);
                self.a.bind(done);
                self.regs.set_frozen(false);
                false
            }
            A64Inst::CcmnImm {
                rn,
                imm5,
                nzcv,
                cond,
                sf,
            } => {
                self.next_bcond = None;
                let do_cmp = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, do_cmp);
                self.a
                    .mov32_mi(Reg::Rbx, offsets::STATE_NZCV, (*nzcv as u32) << 28);
                self.a.jmp(done);
                self.a.bind(do_cmp);
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.a.add_ri32(Reg::Rax, *imm5 as i32);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.a.add32_ri32(Reg::Rax, *imm5 as i32);
                }
                self.emit_pack_arith_flags(false);
                self.a.bind(done);
                self.regs.set_frozen(false);
                false
            }
            A64Inst::CcmpReg {
                rn,
                rm,
                nzcv,
                cond,
                sf,
            } => {
                self.next_bcond = None;
                let do_cmp = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.preload_gp(*rm);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, do_cmp);
                self.a
                    .mov32_mi(Reg::Rbx, offsets::STATE_NZCV, (*nzcv as u32) << 28);
                self.a.jmp(done);
                self.a.bind(do_cmp);
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rcx, *rm);
                    self.a.sub_rr(Reg::Rax, Reg::Rcx);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rcx, *rm);
                    self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                }
                self.emit_pack_arith_flags(true);
                self.a.bind(done);
                self.regs.set_frozen(false);
                false
            }
            A64Inst::CcmnReg {
                rn,
                rm,
                nzcv,
                cond,
                sf,
            } => {
                self.next_bcond = None;
                let do_cmp = self.a.new_label();
                let done = self.a.new_label();
                self.preload_gp(*rn);
                self.preload_gp(*rm);
                self.regs.set_frozen(true);
                self.a.emit_jcc_arm(*cond, do_cmp);
                self.a
                    .mov32_mi(Reg::Rbx, offsets::STATE_NZCV, (*nzcv as u32) << 28);
                self.a.jmp(done);
                self.a.bind(do_cmp);
                if *sf {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rcx, *rm);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rcx, *rm);
                    self.a.add32_rr(Reg::Rax, Reg::Rcx);
                }
                self.emit_pack_arith_flags(false);
                self.a.bind(done);
                self.regs.set_frozen(false);
                false
            }

            // ===== Bitfield & Extract =====
            A64Inst::Ubfm {
                rd,
                rn,
                immr,
                imms,
                is_64,
            } => {
                let bits = if *is_64 { 64u32 } else { 32u32 };
                let r = *immr as u32;
                let s = *imms as u32;
                let width = if s >= r { s - r + 1 } else { s + 1 };
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                }
                if s >= r {
                    if r > 0 {
                        self.a.shr_ri(Reg::Rax, r as u8);
                    }
                    if mask != u64::MAX {
                        self.a.mov_ri64(Reg::Rcx, mask);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                    }
                } else {
                    if mask != u64::MAX {
                        self.a.mov_ri64(Reg::Rcx, mask);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                    }
                    self.a.shl_ri(Reg::Rax, (bits - r) as u8);
                }
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Sbfm {
                rd,
                rn,
                immr,
                imms,
                is_64,
            } => {
                let bits = if *is_64 { 64u32 } else { 32u32 };
                let r = *immr as u32;
                let s = *imms as u32;
                let width = if s >= r { s - r + 1 } else { s + 1 };
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                }
                if s >= r {
                    if r > 0 {
                        self.a.shr_ri(Reg::Rax, r as u8);
                    }
                    if mask != u64::MAX {
                        self.a.mov_ri64(Reg::Rcx, mask);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                    }
                } else {
                    if mask != u64::MAX {
                        self.a.mov_ri64(Reg::Rcx, mask);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                    }
                    self.a.shl_ri(Reg::Rax, (bits - r) as u8);
                }
                let sign_bit = if s >= r { width - 1 } else { bits - r + s };
                if sign_bit + 1 < bits {
                    let no_sign = self.a.new_label();
                    self.a.mov_ri64(Reg::Rcx, 1u64 << sign_bit);
                    self.a.test_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cond::E, no_sign);
                    self.a.mov_ri64(Reg::Rcx, !((1u64 << (sign_bit + 1)) - 1));
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.bind(no_sign);
                }
                if *is_64 {
                    self.store_gp(*rd, Reg::Rax);
                } else {
                    self.store_gp32(*rd, Reg::Rax);
                }
                false
            }
            A64Inst::Bfm {
                rd,
                rn,
                immr,
                imms,
                is_64,
            } => {
                let bits = if *is_64 { 64u32 } else { 32u32 };
                let width_mask = if *is_64 { u64::MAX } else { u32::MAX as u64 };
                let r = *immr as u32;
                let s = *imms as u32;
                let width = if s >= r { s - r + 1 } else { s + 1 };
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                if *is_64 {
                    self.load_gp(Reg::Rax, *rn);
                    self.load_gp(Reg::Rdx, *rd);
                } else {
                    self.load_gp32(Reg::Rax, *rn);
                    self.load_gp32(Reg::Rdx, *rd);
                }
                let dest_mask = if s >= r {
                    if r > 0 {
                        self.a.shr_ri(Reg::Rax, r as u8);
                    }
                    self.a.mov_ri64(Reg::Rcx, mask);
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    mask
                } else {
                    let shift = bits - r;
                    self.a.mov_ri64(Reg::Rcx, mask);
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    self.a.shl_ri(Reg::Rax, shift as u8);
                    mask << shift
                };
                self.a.mov_ri64(Reg::Rcx, !dest_mask);
                self.a.and_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov_ri64(Reg::Rcx, dest_mask);
                self.a.and_rr(Reg::Rax, Reg::Rcx);
                self.a.or_rr(Reg::Rax, Reg::Rdx);
                if width_mask != u64::MAX {
                    self.store_gp32(*rd, Reg::Rax);
                } else {
                    self.store_gp(*rd, Reg::Rax);
                }
                false
            }

            // ===== Address Generation =====
            A64Inst::Adr { rd, imm21 } => {
                let target = pc.wrapping_add(*imm21 as i64 as u64);
                self.a.mov_ri64(Reg::Rax, target);
                self.store_gp(*rd, Reg::Rax);
                false
            }
            A64Inst::Adrp { rd, imm21 } => {
                let target = (pc & !0xFFF).wrapping_add((*imm21 as i64 as u64) << 12);
                self.a.mov_ri64(Reg::Rax, target);
                self.store_gp(*rd, Reg::Rax);
                false
            }

            // ===== Loads & Stores (Fast SoftTLB Path + Out-of-Line Cold Slow Path) =====
            A64Inst::LdrReg {
                rt,
                rn,
                rm,
                extend,
                amount,
                size,
            } if matches!(*size, 1 | 2 | 4 | 8) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.emit_load_out_of_line(*size, false, index, pc);
                self.store_gp(*rt, Reg::Rax);
                false
            }
            A64Inst::StrReg {
                rt,
                rn,
                rm,
                extend,
                amount,
                size,
            } if matches!(*size, 1 | 2 | 4 | 8) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.load_gp(Reg::Rsi, *rt);
                self.emit_store_out_of_line(*size, None, index, pc, next_pc);
                false
            }
            A64Inst::LdrsbReg {
                rt,
                rn,
                rm,
                extend,
                amount,
                is_64,
            } => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.emit_load_out_of_line(1, true, index, pc);
                if *is_64 {
                    self.store_gp(*rt, Reg::Rax);
                } else {
                    self.store_gp32(*rt, Reg::Rax);
                }
                false
            }
            A64Inst::LdrshReg {
                rt,
                rn,
                rm,
                extend,
                amount,
                is_64,
            } => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.emit_load_out_of_line(2, true, index, pc);
                if *is_64 {
                    self.store_gp(*rt, Reg::Rax);
                } else {
                    self.store_gp32(*rt, Reg::Rax);
                }
                false
            }
            A64Inst::LdrswReg {
                rt,
                rn,
                rm,
                extend,
                amount,
            } => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.emit_load_out_of_line(4, true, index, pc);
                self.store_gp(*rt, Reg::Rax);
                false
            }
            A64Inst::Transfer(transfer) => {
                self.emit_transfer(*transfer, index, pc, next_pc);
                false
            }
            A64Inst::LdrLit { rt, imm19, size } if matches!(*size, 4 | 8) => {
                let addr = pc.wrapping_add((*imm19 as i64 as u64) << 2);
                self.a.mov_ri64(Reg::Rdi, addr);
                self.emit_load_out_of_line(*size, false, index, pc);
                self.store_gp(*rt, Reg::Rax);
                false
            }
            A64Inst::LdrswLit { rt, imm19 } => {
                let addr = pc.wrapping_add((*imm19 as i64 as u64) << 2);
                self.a.mov_ri64(Reg::Rdi, addr);
                self.emit_load_out_of_line(4, true, index, pc);
                self.store_gp(*rt, Reg::Rax);
                false
            }
            A64Inst::Ldar { rt, rn, size } if matches!(*size, 1 | 2 | 4 | 8) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.emit_load_out_of_line(*size, false, index, pc);
                self.store_gp(*rt, Reg::Rax);
                false
            }
            A64Inst::Stlr { rt, rn, size } if matches!(*size, 1 | 2 | 4 | 8) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rsi, *rt);
                self.emit_store_out_of_line(*size, None, index, pc, next_pc);
                false
            }
            A64Inst::Clrex { .. } => {
                self.a.mov32_mi(Reg::Rbx, offsets::STATE_EXCL_VALID, 0);
                false
            }
            A64Inst::Ldxr { rt, rn, size } | A64Inst::Ldaxr { rt, rn, size }
                if matches!(*size, 1 | 2 | 4 | 8) =>
            {
                // RBP is callee-saved across the out-of-line slow load helper.
                self.load_gp_or_sp(Reg::Rbp, *rn);
                self.a.mov_rr(Reg::Rdi, Reg::Rbp);
                self.emit_load_out_of_line(*size, false, index, pc);
                self.store_gp(*rt, Reg::Rax);
                self.a.mov_mr(Reg::Rbx, offsets::STATE_EXCL_ADDR, Reg::Rbp);
                self.a.mov_mr(Reg::Rbx, offsets::STATE_EXCL_VALUE, Reg::Rax);
                self.a.mov32_mi(Reg::Rbx, offsets::STATE_EXCL_VALID, 1);
                false
            }
            A64Inst::Stxr { rs, rt, rn, size } | A64Inst::Stlxr { rs, rt, rn, size }
                if matches!(*size, 1 | 2 | 4 | 8) =>
            {
                self.emit_stxr(op, *rs, *rt, *rn, *size, index, pc, next_pc);
                false
            }
            A64Inst::AtomicOp {
                op: atomic_op,
                rs,
                rt,
                rn,
                size,
                ..
            } if *atomic_op <= 5 && matches!(*size, 1 | 2 | 4 | 8) => {
                self.emit_atomic_op(op, *atomic_op, *rs, *rt, *rn, *size, index, pc, next_pc);
                false
            }

            // ===== FP / SIMD Loads & Stores =====
            A64Inst::LdrFpImm {
                rt,
                rn,
                imm12,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                if *imm12 != 0 {
                    self.a.add_ri32(Reg::Rdi, *imm12 as i32);
                }
                self.emit_fp_scalar_mem(op, *rt, *size, false, false, None, index, pc, next_pc);
                false
            }
            A64Inst::StrFpImm {
                rt,
                rn,
                imm12,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                if *imm12 != 0 {
                    self.a.add_ri32(Reg::Rdi, *imm12 as i32);
                }
                self.emit_fp_scalar_mem(op, *rt, *size, true, false, None, index, pc, next_pc);
                false
            }
            A64Inst::LdrFpUnscaled {
                rt,
                rn,
                simm9,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                if *simm9 != 0 {
                    self.a.add_ri32(Reg::Rdi, i32::from(*simm9));
                }
                self.emit_fp_scalar_mem(op, *rt, *size, false, false, None, index, pc, next_pc);
                false
            }
            A64Inst::StrFpUnscaled {
                rt,
                rn,
                simm9,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                if *simm9 != 0 {
                    self.a.add_ri32(Reg::Rdi, i32::from(*simm9));
                }
                self.emit_fp_scalar_mem(op, *rt, *size, true, false, None, index, pc, next_pc);
                false
            }
            A64Inst::LdrFpPre {
                rt,
                rn,
                simm9,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                let delta = i32::from(*simm9);
                self.load_gp_or_sp(Reg::Rbp, *rn);
                self.a.lea_disp(Reg::Rdi, Reg::Rbp, delta);
                self.emit_fp_scalar_mem(
                    op,
                    *rt,
                    *size,
                    false,
                    false,
                    Some((*rn, delta)),
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::StrFpPre {
                rt,
                rn,
                simm9,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                let delta = i32::from(*simm9);
                self.load_gp_or_sp(Reg::Rbp, *rn);
                self.a.lea_disp(Reg::Rdi, Reg::Rbp, delta);
                self.emit_fp_scalar_mem(
                    op,
                    *rt,
                    *size,
                    true,
                    false,
                    Some((*rn, delta)),
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::LdrFpPost {
                rt,
                rn,
                simm9,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                let delta = i32::from(*simm9);
                self.load_gp_or_sp(Reg::Rbp, *rn);
                self.a.mov_rr(Reg::Rdi, Reg::Rbp);
                self.emit_fp_scalar_mem(
                    op,
                    *rt,
                    *size,
                    false,
                    false,
                    Some((*rn, delta)),
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::StrFpPost {
                rt,
                rn,
                simm9,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                let delta = i32::from(*simm9);
                self.load_gp_or_sp(Reg::Rbp, *rn);
                self.a.mov_rr(Reg::Rdi, Reg::Rbp);
                self.emit_fp_scalar_mem(
                    op,
                    *rt,
                    *size,
                    true,
                    false,
                    Some((*rn, delta)),
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::LdrFpReg {
                rt,
                rn,
                rm,
                extend,
                amount,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.emit_fp_scalar_mem(op, *rt, *size, false, false, None, index, pc, next_pc);
                false
            }
            A64Inst::StrFpReg {
                rt,
                rn,
                rm,
                extend,
                amount,
                size,
            } if *rt < 32 && matches!(*size, 1 | 2 | 4 | 8 | 16) => {
                self.load_gp_or_sp(Reg::Rdi, *rn);
                self.load_gp(Reg::Rcx, *rm);
                self.emit_extend(Reg::Rcx, *extend, *amount);
                self.a.add_rr(Reg::Rdi, Reg::Rcx);
                self.emit_fp_scalar_mem(op, *rt, *size, true, false, None, index, pc, next_pc);
                false
            }
            A64Inst::LdrFpLit { rt, imm19, size } if *rt < 32 && matches!(*size, 4 | 8 | 16) => {
                let addr = pc.wrapping_add((*imm19 as i64 as u64) << 2);
                self.a.mov_ri64(Reg::Rdi, addr);
                self.emit_fp_scalar_mem(op, *rt, *size, false, true, None, index, pc, next_pc);
                false
            }
            A64Inst::LdpFp {
                rt,
                rt2,
                rn,
                simm7,
                size,
            } if *rt < 32 && *rt2 < 32 && matches!(*size, 4 | 8 | 16) => {
                let offset = i32::from(*simm7) * i32::from(*size);
                self.emit_fp_pair_mem(
                    op, *rt, *rt2, *rn, offset, None, *size, false, index, pc, next_pc,
                );
                false
            }
            A64Inst::StpFp {
                rt,
                rt2,
                rn,
                simm7,
                size,
            } if *rt < 32 && *rt2 < 32 && matches!(*size, 4 | 8 | 16) => {
                let offset = i32::from(*simm7) * i32::from(*size);
                self.emit_fp_pair_mem(
                    op, *rt, *rt2, *rn, offset, None, *size, true, index, pc, next_pc,
                );
                false
            }
            A64Inst::LdpFpPre {
                rt,
                rt2,
                rn,
                simm7,
                size,
            } if *rt < 32 && *rt2 < 32 && matches!(*size, 4 | 8 | 16) => {
                let offset = i32::from(*simm7) * i32::from(*size);
                self.emit_fp_pair_mem(
                    op,
                    *rt,
                    *rt2,
                    *rn,
                    offset,
                    Some(offset),
                    *size,
                    false,
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::StpFpPre {
                rt,
                rt2,
                rn,
                simm7,
                size,
            } if *rt < 32 && *rt2 < 32 && matches!(*size, 4 | 8 | 16) => {
                let offset = i32::from(*simm7) * i32::from(*size);
                self.emit_fp_pair_mem(
                    op,
                    *rt,
                    *rt2,
                    *rn,
                    offset,
                    Some(offset),
                    *size,
                    true,
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::LdpFpPost {
                rt,
                rt2,
                rn,
                simm7,
                size,
            } if *rt < 32 && *rt2 < 32 && matches!(*size, 4 | 8 | 16) => {
                let delta = i32::from(*simm7) * i32::from(*size);
                self.emit_fp_pair_mem(
                    op,
                    *rt,
                    *rt2,
                    *rn,
                    0,
                    Some(delta),
                    *size,
                    false,
                    index,
                    pc,
                    next_pc,
                );
                false
            }
            A64Inst::StpFpPost {
                rt,
                rt2,
                rn,
                simm7,
                size,
            } if *rt < 32 && *rt2 < 32 && matches!(*size, 4 | 8 | 16) => {
                let delta = i32::from(*simm7) * i32::from(*size);
                self.emit_fp_pair_mem(
                    op,
                    *rt,
                    *rt2,
                    *rn,
                    0,
                    Some(delta),
                    *size,
                    true,
                    index,
                    pc,
                    next_pc,
                );
                false
            }

            // ===== Branches (Block Terminators) =====
            A64Inst::B { imm26 } => {
                let target = pc.wrapping_add(((*imm26 as i64) << 2) as u64);
                self.regs.flush_dirty(&mut self.a);
                self.emit_commit_executed(index + 1);
                self.emit_static_link(target);
                true
            }
            A64Inst::Bl { imm26 } => {
                self.a.mov_ri64(Reg::Rax, next_pc);
                self.store_gp(30, Reg::Rax);
                let target = pc.wrapping_add(((*imm26 as i64) << 2) as u64);
                self.regs.flush_dirty(&mut self.a);
                self.emit_commit_executed(index + 1);
                self.emit_static_link(target);
                true
            }
            A64Inst::Br { rn } | A64Inst::Ret { rn } => {
                self.load_gp(Reg::Rcx, *rn);
                self.regs.flush_dirty(&mut self.a);
                self.a.dispatch_a64_fast(index + 1);
                true
            }
            A64Inst::Blr { rn } => {
                // Read target BEFORE overwriting X30 (in case `BLR X30`!).
                self.load_gp(Reg::Rcx, *rn);
                self.a.mov_ri64(Reg::Rax, next_pc);
                self.store_gp(30, Reg::Rax);
                self.regs.flush_dirty(&mut self.a);
                self.a.dispatch_a64_fast(index + 1);
                true
            }
            A64Inst::Bcond { cond, imm19 } => {
                let target = pc.wrapping_add(((*imm19 as i64) << 2) as u64);
                self.regs.flush_dirty(&mut self.a);
                self.emit_commit_executed(index + 1);
                if (*cond & 0xE) == 0xE {
                    self.fused_bcond_ready = false;
                    self.emit_static_link(target);
                } else if self.fused_bcond_ready {
                    self.fused_bcond_ready = false;
                    let taken = self.a.new_label();
                    self.a.test32_ri32(Reg::Rbp, 1);
                    self.a.jcc(Cond::Ne, taken);
                    self.emit_static_link(next_pc);
                    self.a.bind(taken);
                    self.emit_static_link(target);
                } else {
                    let taken = self.a.new_label();
                    self.a.emit_jcc_arm(*cond, taken);
                    self.emit_static_link(next_pc);
                    self.a.bind(taken);
                    self.emit_static_link(target);
                }
                true
            }
            A64Inst::Cbz { rt, imm19, is_64 } => {
                let target = pc.wrapping_add(((*imm19 as i64) << 2) as u64);
                if *is_64 {
                    self.load_gp(Reg::Rax, *rt);
                    self.a.test_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rt);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                }
                self.regs.flush_dirty(&mut self.a);
                self.emit_cond_static_link(Cond::E, target, next_pc, index + 1);
                true
            }
            A64Inst::Cbnz { rt, imm19, is_64 } => {
                let target = pc.wrapping_add(((*imm19 as i64) << 2) as u64);
                if *is_64 {
                    self.load_gp(Reg::Rax, *rt);
                    self.a.test_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.load_gp32(Reg::Rax, *rt);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                }
                self.regs.flush_dirty(&mut self.a);
                self.emit_cond_static_link(Cond::Ne, target, next_pc, index + 1);
                true
            }
            A64Inst::Tbz { rt, b40, imm14 } => {
                let target = pc.wrapping_add(((*imm14 as i64) << 2) as u64);
                let bit = (*b40 & 0x3F) as u32;
                self.load_gp(Reg::Rax, *rt);
                if bit < 31 {
                    self.a.test32_ri32(Reg::Rax, 1u32 << bit);
                } else {
                    self.a.mov_ri64(Reg::Rcx, 1u64 << bit);
                    self.a.test_rr(Reg::Rax, Reg::Rcx);
                }
                self.regs.flush_dirty(&mut self.a);
                self.emit_cond_static_link(Cond::E, target, next_pc, index + 1);
                true
            }
            A64Inst::Tbnz { rt, b40, imm14 } => {
                let target = pc.wrapping_add(((*imm14 as i64) << 2) as u64);
                let bit = (*b40 & 0x3F) as u32;
                self.load_gp(Reg::Rax, *rt);
                if bit < 31 {
                    self.a.test32_ri32(Reg::Rax, 1u32 << bit);
                } else {
                    self.a.mov_ri64(Reg::Rcx, 1u64 << bit);
                    self.a.test_rr(Reg::Rax, Reg::Rcx);
                }
                self.regs.flush_dirty(&mut self.a);
                self.emit_cond_static_link(Cond::Ne, target, next_pc, index + 1);
                true
            }

            // ===== System / Traps / Hints =====
            A64Inst::Nop
            | A64Inst::Dmb { .. }
            | A64Inst::Dsb { .. }
            | A64Inst::Isb
            | A64Inst::Hint { .. }
            | A64Inst::Yield
            | A64Inst::Wfe
            | A64Inst::Wfi
            | A64Inst::Sev => false,

            A64Inst::Mrs {
                rt,
                o0,
                op1,
                crn,
                crm,
                op2,
            } => {
                match (*o0, *op1, *crn, *crm, *op2) {
                    (3, 3, 13, 0, 2) => {
                        self.a.mov_rm(Reg::Rax, Reg::Rbx, offsets::STATE_TPIDR_EL0);
                    }
                    (3, 3, 13, 0, 3) => {
                        self.a
                            .mov_rm(Reg::Rax, Reg::Rbx, offsets::STATE_TPIDRRO_EL0);
                    }
                    (3, 3, 4, 2, 0) => {
                        self.a.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_NZCV);
                        self.a.and32_ri32(Reg::Rax, 0xF000_0000u32 as i32);
                    }
                    (3, 3, 4, 4, 0) => {
                        self.a.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_FPCR);
                    }
                    (3, 3, 4, 4, 1) => {
                        self.a.mov32_rm(Reg::Rax, Reg::Rbx, offsets::STATE_FPSR);
                    }
                    _ => {
                        self.regs.flush_and_clear(&mut self.a);
                        let packed = ((*o0 as u32) << 24)
                            | ((*op1 as u32) << 16)
                            | ((*crn as u32) << 12)
                            | ((*crm as u32) << 8)
                            | (*op2 as u32);
                        self.a.mov_rr(Reg::Rdi, Reg::R12);
                        self.a.mov_ri32(Reg::Rsi, packed);
                        self.a
                            .mov_rm(Reg::Rax, Reg::R14, offsets::HELPERS_READ_SYSREG);
                        self.a.call_r(Reg::Rax);
                    }
                }
                self.store_gp(*rt, Reg::Rax);
                false
            }
            A64Inst::Msr {
                rt,
                o0,
                op1,
                crn,
                crm,
                op2,
            } => {
                match (*o0, *op1, *crn, *crm, *op2) {
                    (3, 3, 4, 2, 0) => {
                        self.load_gp(Reg::Rax, *rt);
                        self.a.and32_ri32(Reg::Rax, 0xF000_0000u32 as i32);
                        self.a.mov32_mr(Reg::Rbx, offsets::STATE_NZCV, Reg::Rax);
                    }
                    (3, 3, 4, 4, 0) => {
                        self.load_gp(Reg::Rax, *rt);
                        self.a.mov32_mr(Reg::Rbx, offsets::STATE_FPCR, Reg::Rax);
                    }
                    (3, 3, 4, 4, 1) => {
                        self.load_gp(Reg::Rax, *rt);
                        self.a.mov32_mr(Reg::Rbx, offsets::STATE_FPSR, Reg::Rax);
                    }
                    (3, 3, 13, 0, 2) => {
                        self.load_gp(Reg::Rax, *rt);
                        self.a.mov_mr(Reg::Rbx, offsets::STATE_TPIDR_EL0, Reg::Rax);
                    }
                    _ => {
                        let packed = ((*o0 as u32) << 24)
                            | ((*op1 as u32) << 16)
                            | ((*crn as u32) << 12)
                            | ((*crm as u32) << 8)
                            | (*op2 as u32);
                        self.load_gp(Reg::Rdx, *rt);
                        self.regs.flush_and_clear(&mut self.a);
                        self.a.mov_rr(Reg::Rdi, Reg::R12);
                        self.a.mov_ri32(Reg::Rsi, packed);
                        self.a
                            .mov_rm(Reg::Rax, Reg::R14, offsets::HELPERS_WRITE_SYSREG);
                        self.a.call_r(Reg::Rax);
                    }
                }
                false
            }
            A64Inst::Svc { imm16 } => {
                self.regs.flush_dirty(&mut self.a);
                // Architectural PC remains at the SVC instruction.
                self.a.mov_ri64(Reg::Rax, pc);
                self.a.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
                self.a
                    .add64_mi32(Reg::R12, offsets::CTX_EXECUTED, (index + 1) as i32);
                self.a
                    .mov32_mi(Reg::R12, offsets::CTX_EXIT_IMM, *imm16 as u32);
                self.a.emit_exit(EXIT_SVC);
                true
            }
            A64Inst::Brk { imm16 } => {
                self.regs.flush_dirty(&mut self.a);
                self.a.mov_ri64(Reg::Rax, pc);
                self.a.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
                self.a
                    .add64_mi32(Reg::R12, offsets::CTX_EXECUTED, (index + 1) as i32);
                self.a
                    .mov32_mi(Reg::R12, offsets::CTX_EXIT_IMM, *imm16 as u32);
                self.a.emit_exit(EXIT_BRK);
                true
            }

            // ===== Remaining Scalar FP & NEON SIMD, then Interpreter Fallback =====
            inst if self.try_lower_fp_simd(inst) => false,
            _ => self.emit_fallback_op(op, index, pc, next_pc),
        }
    }
}
