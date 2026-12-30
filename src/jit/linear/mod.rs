//! Register-resident integer and memory regions for A32, Thumb and A64.
mod frontend;
mod regalloc;

use super::abi::{EXIT_SVC, offsets};
use super::x64_asm::{Assembler, Cond, Reg};
use crate::block::{BlockCache, DecodedBlock};
use crate::callback::PAGE_SIZE;
use crate::interp::GuestArch;
use crate::ir::arithmetic::{
    Arithmetic, Binary, Exit, Instruction, MemoryWindow, Operand, Operation,
};
use crate::ir::{
    Width,
    transfer::{Size, TransferOp},
};
use crate::state::Condition;
use regalloc::Allocation;

/// Subtraction inverts the x86 borrow flag. Addition uses carry directly.
fn branch_condition(cond: Condition, kind: Arithmetic) -> Option<Cond> {
    let sub = kind == Arithmetic::Sub;
    Some(match cond {
        Condition::Eq => Cond::E,
        Condition::Ne => Cond::Ne,
        Condition::Cs => {
            if sub {
                Cond::Ae
            } else {
                Cond::B
            }
        }
        Condition::Cc => {
            if sub {
                Cond::B
            } else {
                Cond::Ae
            }
        }
        Condition::Mi => Cond::S,
        Condition::Pl => Cond::Ns,
        Condition::Vs => Cond::O,
        Condition::Vc => Cond::No,
        Condition::Hi if sub => Cond::A,
        Condition::Ls if sub => Cond::Be,
        Condition::Ge => Cond::Ge,
        Condition::Lt => Cond::L,
        Condition::Gt => Cond::G,
        Condition::Le => Cond::Le,
        Condition::Hi | Condition::Ls | Condition::Al | Condition::Nv => return None,
    })
}

fn emit_op(a: &mut Assembler, regs: &Allocation, op: Operation) {
    let lhs = regs.host(op.lhs);
    let dst = op.dst.map(|reg| regs.host(reg));
    // Preserve the second operand when the destination aliases it.
    let work = if op.dst == Some(op.lhs) {
        lhs
    } else {
        Reg::Rax
    };
    a.mov_rr(work, lhs);
    use Arithmetic::{Add, Sub};
    use Width::{W32, W64};
    match op.rhs {
        Operand::Register(reg) => {
            let rhs = regs.host(reg);
            match (op.kind, op.width) {
                (Add, W32) => a.add32_rr(work, rhs),
                (Add, W64) => a.add_rr(work, rhs),
                (Sub, W32) => a.sub32_rr(work, rhs),
                (Sub, W64) => a.sub_rr(work, rhs),
            }
        }
        Operand::Immediate(imm) => match (op.kind, op.width) {
            (Add, W32) => a.add32_ri32(work, imm as i32),
            (Add, W64) => a.add_ri32(work, imm as i32),
            (Sub, W32) => a.sub32_ri32(work, imm as i32),
            (Sub, W64) => a.sub_ri32(work, imm as i32),
        },
    }
    if let Some(dst) = dst {
        a.mov_rr(dst, work);
    }
}

fn guard_memory(a: &mut Assembler, window: &MemoryWindow, retry: super::x64_asm::Label) {
    a.mov_rm(
        Reg::Rdi,
        Reg::Rbx,
        offsets::STATE_REGS + i32::from(window.base) * 8,
    );
    if window.wraps32 {
        a.lea32_disp(Reg::Rdi, Reg::Rdi, window.first);
        let span = (window.end - window.first) as u32;
        a.mov_ri32(Reg::Rcx, 0u32.wrapping_sub(span));
        a.cmp32_rr(Reg::Rdi, Reg::Rcx);
        a.jcc(Cond::A, retry);
    } else {
        a.add_ri32(Reg::Rdi, window.first);
    }
    a.probe_page(
        (window.end - window.first) as u32,
        window.permissions,
        retry,
    );
    // Keep the translated base in RBP until the next dispatch boundary.
    a.mov_rm(Reg::Rbp, Reg::Rax, offsets::TLB_HOST_ADDEND);
    a.add_rr(Reg::Rbp, Reg::Rdi);
    if !window.anchor_at_first {
        a.sub_ri32(Reg::Rbp, window.first);
    }
}

/// RDI still holds the first guest address after the probe. Bound the chain
/// to whole elements on this page before assigning guest registers.
fn limit_stream(a: &mut Assembler, size: Size, count: i32) {
    a.and32_ri32(Reg::Rdi, (PAGE_SIZE - 1) as i32);
    a.mov_ri32(Reg::Rax, PAGE_SIZE as u32);
    a.sub32_rr(Reg::Rax, Reg::Rdi);
    a.shr32_ri(Reg::Rax, size.bytes().trailing_zeros() as u8);
    a.mov_ri32(Reg::Rcx, count as u32);
    a.imul32_rr(Reg::Rax, Reg::Rcx);
    a.add_rr(Reg::Rax, Reg::R10);
    a.cmp_rr(Reg::Rax, Reg::R11);
    a.cmovcc(Cond::B, Reg::R11, Reg::Rax);
}

fn emit_body(
    a: &mut Assembler,
    regs: &Allocation,
    body: &[Instruction],
    memory: Option<&MemoryWindow>,
) {
    let mut base_offset = 0;
    for &inst in body {
        match inst {
            Instruction::Alu(op) => emit_op(a, regs, op),
            Instruction::Binary {
                kind,
                width,
                dst,
                lhs,
                rhs,
            } => {
                // Both operations commute. An aliased RHS can be the accumulator.
                let (lhs, rhs) = if dst == rhs { (rhs, lhs) } else { (lhs, rhs) };
                let dst = regs.host(dst);
                a.mov_rr(dst, regs.host(lhs));
                let rhs = regs.host(rhs);
                match (kind, width) {
                    (Binary::Xor, Width::W32) => a.xor32_rr(dst, rhs),
                    (Binary::Xor, Width::W64) => a.xor_rr(dst, rhs),
                    (Binary::MultiplyLow, Width::W32) => a.imul32_rr(dst, rhs),
                    (Binary::MultiplyLow, Width::W64) => a.imul_rr(dst, rhs),
                }
            }
            Instruction::Transfer(transfer) => {
                for (element, reg) in std::iter::once(transfer.rt).chain(transfer.rt2).enumerate() {
                    let value = regs.host(reg);
                    let offset = i32::from(transfer.access_offset())
                        + element as i32 * i32::from(transfer.size.bytes());
                    match transfer.op {
                        TransferOp::Store => match transfer.size {
                            Size::Byte => a.mov8_mr(Reg::Rbp, offset, value),
                            Size::Half => a.mov16_mr(Reg::Rbp, offset, value),
                            Size::Word => a.mov32_mr(Reg::Rbp, offset, value),
                            Size::Double => a.mov_mr(Reg::Rbp, offset, value),
                        },
                        TransferOp::Load | TransferOp::LoadSigned(_) => {
                            match transfer.size {
                                Size::Byte => a.movzx8_rm(value, Reg::Rbp, offset),
                                Size::Half => a.movzx16_rm(value, Reg::Rbp, offset),
                                Size::Word => a.mov32_rm(value, Reg::Rbp, offset),
                                Size::Double => a.mov_rm(value, Reg::Rbp, offset),
                            }
                            if let TransferOp::LoadSigned(width) = transfer.op {
                                match transfer.size {
                                    Size::Byte => a.movsx8_rr(value, value),
                                    Size::Half => a.movsx16_rr(value, value),
                                    Size::Word => a.movsx32_rr(value, value),
                                    Size::Double => {
                                        unreachable!("signed loads extend narrow values")
                                    }
                                }
                                if width == Width::W32 {
                                    a.mov32_rr(value, value);
                                }
                            }
                        }
                    }
                }
                if let Some(delta) = transfer.writeback() {
                    let stride = i32::from(delta);
                    let addr = regs.host(transfer.rn);
                    a.lea_disp(addr, addr, stride);
                    a.lea_disp(Reg::Rbp, Reg::Rbp, stride);
                }
            }
            Instruction::BlockTransfer(transfer) => {
                let count = transfer.register_list.count_ones() as i32;
                let start = match (transfer.p, transfer.u) {
                    (false, true) => 0,
                    (true, true) => 4,
                    (false, false) => -(count - 1) * 4,
                    (true, false) => -count * 4,
                };
                let window = memory.expect("block transfer has a guarded memory window");
                let mut offset = base_offset + start - window.first;
                for reg in 0..16u8 {
                    if transfer.register_list & (1 << reg) == 0 {
                        continue;
                    }
                    let value = regs.host(reg);
                    match transfer.op {
                        TransferOp::Store => a.mov32_mr(Reg::Rbp, offset, value),
                        TransferOp::Load => a.mov32_rm(value, Reg::Rbp, offset),
                        TransferOp::LoadSigned(_) => {
                            unreachable!("block transfers do not support signed loads")
                        }
                    }
                    offset += 4;
                }
                if transfer.writeback {
                    let delta = count * 4 * if transfer.u { 1 } else { -1 };
                    a.lea_disp(Reg::Rax, regs.host(transfer.rn), delta);
                    a.mov32_rr(regs.host(transfer.rn), Reg::Rax);
                    base_offset += delta;
                }
            }
        }
    }
}

/// Guard misses fall through to a precise entry appended by the compiler.
/// They occur before any register assignment, guest effect or retirement.
pub(super) fn compile(block: &DecodedBlock, cache: Option<&BlockCache>) -> Option<(Vec<u8>, bool)> {
    let (mut region, tail) = frontend::translate(block, cache)?;
    let back_edge = match region.exit {
        Exit::Branch { target, .. } if target == block.start_pc() => true,
        // Outside resident loops, the A64 lowerer can link both static successors
        // directly instead of dispatching on every conditional exit.
        Exit::Branch { .. } if block.key.arch == GuestArch::AArch64 => return None,
        _ => false,
    };
    let plan = region.optimize()?;
    let regs = Allocation::plan(&plan)?;
    let mut a = Assembler::with_capacity(192 + region.body.len() * 12);
    let retry = a.new_label();
    let mut count = block.insn_count() as i32;
    if let Some(tail) = tail {
        // Dispatch already checked the head. Deopt before any effects if the
        // caller could stop in the successor or lacks a full block budget.
        a.mov_rm(Reg::Rax, Reg::R12, offsets::CTX_EXECUTED);
        count += tail.insn_count() as i32;
        a.add_ri32(Reg::Rax, count);
        a.cmp_rm(Reg::Rax, Reg::R12, offsets::CTX_BUDGET);
        a.jcc(Cond::A, retry);
        a.mov_rm(Reg::Rax, Reg::R12, offsets::CTX_UNTIL_PC);
        a.mov_ri64(Reg::Rcx, tail.start_pc());
        a.sub_rr(Reg::Rax, Reg::Rcx);
        a.cmp_ri32(Reg::Rax, tail.byte_len as i32);
        a.jcc(Cond::B, retry);
    }
    if let Some(window) = &plan.memory {
        guard_memory(&mut a, window, retry);
    }
    // Repeated iterations may change the base or the pointed-to span, so a
    // loop is resident only when the net writeback is zero and base is stable.
    if back_edge
        && plan.memory.as_ref().is_some_and(|window| {
            window.wraps32 && (window.iteration_delta != 0 || window.base_redefined)
        })
    {
        return None;
    }
    if back_edge {
        a.mov_rm(Reg::R10, Reg::R12, offsets::CTX_EXECUTED);
        a.mov_rm(Reg::R11, Reg::R12, offsets::CTX_BUDGET);
        // The first iteration fits. Another fits iff retired < budget - count + 1.
        a.sub_ri32(Reg::R11, count - 1);
        if let Some(stride) = plan.memory.as_ref().and_then(|window| window.stride) {
            limit_stream(&mut a, stride, count);
        }
    }
    regs.load(&mut a);
    match region.exit {
        Exit::Svc { pc, imm } => {
            a.add64_mi32(Reg::R12, offsets::CTX_EXECUTED, count);
            emit_body(&mut a, &regs, &region.body, plan.memory.as_ref());
            regs.spill(&mut a);
            if let Some(kind) = plan.flags {
                a.pack_arith_flags(kind == Arithmetic::Sub);
            }
            a.mov_ri64(Reg::Rax, pc);
            a.mov32_mi(Reg::R12, offsets::CTX_EXIT_KIND, EXIT_SVC);
            a.mov32_mi(Reg::R12, offsets::CTX_EXIT_IMM, imm);
        }
        Exit::Branch { condition, target } => {
            let kind = plan.flags?;
            let condition = branch_condition(condition, kind)?;
            if back_edge {
                let (Instruction::Alu(last), prefix) = region.body.split_last()? else {
                    return None;
                };
                let entry = a.new_label();
                a.bind(entry);
                emit_body(&mut a, &regs, prefix, plan.memory.as_ref());
                a.add_ri32(Reg::R10, count);
                // Duplicate the final flag producer to preserve flags on budget exit.
                let final_iteration = a.new_label();
                let commit = a.new_label();
                a.mov_rm(Reg::Rax, Reg::R12, offsets::CTX_STOP_FLAG);
                a.movzx8_rm(Reg::Rax, Reg::Rax, 0);
                a.test32_rr(Reg::Rax, Reg::Rax);
                a.jcc(Cond::Ne, final_iteration);
                a.cmp_rr(Reg::R10, Reg::R11);
                a.jcc(Cond::Ae, final_iteration);
                emit_op(&mut a, &regs, *last);
                a.jcc(condition, entry);
                a.jmp(commit);
                a.bind(final_iteration);
                emit_op(&mut a, &regs, *last);
                a.bind(commit);
            } else {
                a.mov_rm(Reg::R10, Reg::R12, offsets::CTX_EXECUTED);
                a.add_ri32(Reg::R10, count);
                emit_body(&mut a, &regs, &region.body, plan.memory.as_ref());
            }
            regs.spill(&mut a);
            a.mov_mr(Reg::R12, offsets::CTX_EXECUTED, Reg::R10);
            a.setcc(condition, Reg::R11);
            a.pack_arith_flags(kind == Arithmetic::Sub);
            a.mov_ri64(Reg::Rax, tail.unwrap_or(block).end_pc());
            a.mov_ri64(Reg::Rcx, target);
            a.test32_ri32(Reg::R11, 1);
            a.cmovcc(Cond::Ne, Reg::Rax, Reg::Rcx);
        }
    }
    a.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
    match region.exit {
        Exit::Svc { .. } => a.jmp_m(Reg::R14, offsets::HELPERS_EXIT),
        Exit::Branch { .. } => a.dispatch(block.key.arch),
    }
    let needs_precise_entry = tail.is_some() || plan.memory.is_some();
    if needs_precise_entry {
        a.bind(retry);
    }
    Some((a.finish(), needs_precise_entry))
}
