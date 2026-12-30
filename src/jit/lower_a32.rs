//! Precise ARM and Thumb lowering for blocks outside the register-resident
//! subset. Each instruction commits to CpuState before the next can fault.
use super::abi::{EXIT_SVC, offsets};
use super::arm32;
use super::x64_asm::{Assembler, Reg};
use crate::block::{A32Op, DecodedBlock};
use crate::decoder::A32Inst;
use crate::interp::exec_a32::helpers::{REG_LR, REG_PC, REG_SP, decode_arm_imm};
use crate::ir::arithmetic::{Arithmetic, Binary, Instruction, Operand};
use crate::ir::transfer::TransferOp;
use crate::state::CpuState;

fn slot(reg: u8) -> i32 {
    match reg {
        REG_SP => offsets::STATE_SP,
        REG_PC => offsets::STATE_PC,
        _ => offsets::STATE_REGS + i32::from(reg) * 8,
    }
}

fn emit_scalar(
    a: &mut Assembler,
    inst: Instruction,
    index: usize,
    pc: u64,
    pc_pipeline: u64,
) -> bool {
    let mut loads_pc = false;
    match inst {
        Instruction::Alu(op) => {
            a.mov32_rm(Reg::Rax, Reg::Rbx, slot(op.lhs));
            match op.rhs {
                Operand::Immediate(value) => match op.kind {
                    Arithmetic::Add => a.add32_ri32(Reg::Rax, value as i32),
                    Arithmetic::Sub => a.sub32_ri32(Reg::Rax, value as i32),
                },
                Operand::Register(rhs) => {
                    a.mov32_rm(Reg::Rcx, Reg::Rbx, slot(rhs));
                    match op.kind {
                        Arithmetic::Add => a.add32_rr(Reg::Rax, Reg::Rcx),
                        Arithmetic::Sub => a.sub32_rr(Reg::Rax, Reg::Rcx),
                    }
                }
            }
            if let Some(dst) = op.dst {
                a.mov_mr(Reg::Rbx, slot(dst), Reg::Rax);
            }
            if op.sets_flags {
                a.pack_arith_flags(op.kind == Arithmetic::Sub);
            }
        }
        Instruction::Binary {
            kind,
            dst,
            lhs,
            rhs,
            ..
        } => {
            a.mov32_rm(Reg::Rax, Reg::Rbx, slot(lhs));
            a.mov32_rm(Reg::Rcx, Reg::Rbx, slot(rhs));
            match kind {
                Binary::Xor => a.xor32_rr(Reg::Rax, Reg::Rcx),
                Binary::MultiplyLow => a.imul32_rr(Reg::Rax, Reg::Rcx),
            }
            a.mov_mr(Reg::Rbx, slot(dst), Reg::Rax);
        }
        Instruction::BlockTransfer(transfer) => {
            let count = transfer.register_list.count_ones() as i32;
            let start_offset = match (transfer.p, transfer.u) {
                (false, true) => 0,
                (true, true) => 4,
                (false, false) => -4 * (count - 1),
                (true, false) => -4 * count,
            };
            a.mov32_rm(Reg::Rbp, Reg::Rbx, slot(transfer.rn));
            let slow = a.new_label();
            let done = a.new_label();
            a.mov32_rr(Reg::Rdi, Reg::Rbp);
            a.add32_ri32(Reg::Rdi, start_offset);
            let permission = match transfer.op {
                TransferOp::Store => crate::callback::FAST_PERM_WRITE,
                TransferOp::Load => crate::callback::FAST_PERM_READ,
                TransferOp::LoadSigned(_) => unreachable!("block transfers are unsigned"),
            };
            // No guest effects precede the guard. A miss retains the precise
            // per-element path for page crossings, MMIO, faults and code stores.
            a.probe_page((count * 4) as u32, permission, slow);
            a.mov_rm(Reg::Rdx, Reg::Rax, offsets::TLB_HOST_ADDEND);
            for fast in [true, false] {
                if !fast {
                    a.bind(slow);
                }
                let mut offset = start_offset;
                for reg in 0..16u8 {
                    if transfer.register_list & (1 << reg) == 0 {
                        continue;
                    }
                    if !fast {
                        a.mov32_rr(Reg::Rdi, Reg::Rbp);
                        a.add32_ri32(Reg::Rdi, offset);
                    }
                    match transfer.op {
                        TransferOp::Store => {
                            if reg == REG_PC {
                                a.mov_ri32(Reg::Rsi, pc.wrapping_add(pc_pipeline) as u32);
                            } else {
                                a.mov32_rm(Reg::Rsi, Reg::Rbx, slot(reg));
                            }
                            if fast {
                                a.emit_fast_mem_store(4);
                            } else {
                                a.emit_store_element(4, index, pc);
                            }
                        }
                        TransferOp::Load => {
                            if fast {
                                a.emit_fast_mem_load(4, false);
                            } else {
                                a.emit_mem_load(4, false, index, pc);
                            }
                            if reg == REG_PC {
                                loads_pc = true;
                                a.mov32_rr(Reg::Rcx, Reg::Rax);
                                a.and32_ri32(Reg::Rcx, 1);
                                a.mov8_mr(Reg::Rbx, offsets::STATE_THUMB, Reg::Rcx);
                                a.and32_ri32(Reg::Rax, -2);
                                a.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
                            } else {
                                a.mov_mr(Reg::Rbx, slot(reg), Reg::Rax);
                            }
                        }
                        TransferOp::LoadSigned(_) => unreachable!("block transfers are unsigned"),
                    }
                    offset += 4;
                    if fast && offset < start_offset + count * 4 {
                        a.add32_ri32(Reg::Rdi, 4);
                    }
                }
                if fast {
                    a.jmp(done);
                }
            }
            a.bind(done);
            if transfer.writeback {
                let delta = if transfer.u { count * 4 } else { -count * 4 };
                a.add32_ri32(Reg::Rbp, delta);
                a.mov_mr(Reg::Rbx, slot(transfer.rn), Reg::Rbp);
            }
        }
        Instruction::Transfer(transfer) => {
            let bytes = transfer.size.bytes();
            let register_addressing = transfer.register_addressing();
            a.mov32_rm(Reg::Rbp, Reg::Rbx, slot(transfer.rn));
            if let Some(addressing) = register_addressing {
                let (rm, shift_type, shift_imm, add, post) = match addressing {
                    crate::ir::transfer::RegisterAddressing::Offset {
                        rm,
                        shift_type,
                        shift_imm,
                        add,
                    } => (rm, shift_type, shift_imm, add, false),
                    crate::ir::transfer::RegisterAddressing::Pre {
                        rm,
                        shift_type,
                        shift_imm,
                        add,
                    } => (rm, shift_type, shift_imm, add, false),
                    crate::ir::transfer::RegisterAddressing::Post {
                        rm,
                        shift_type,
                        shift_imm,
                        add,
                    } => (rm, shift_type, shift_imm, add, true),
                };
                a.mov32_rm(Reg::Rcx, Reg::Rbx, slot(rm));
                match (shift_type, shift_imm) {
                    (0, 0) => {}
                    (0, amount) => a.shl32_ri(Reg::Rcx, amount),
                    (1, 0) => a.xor32_rr(Reg::Rcx, Reg::Rcx),
                    (1, amount) => a.shr32_ri(Reg::Rcx, amount),
                    (2, 0) => a.sar32_ri(Reg::Rcx, 31),
                    (2, amount) => a.sar32_ri(Reg::Rcx, amount),
                    (3, amount) => a.ror32_ri(Reg::Rcx, amount),
                    _ => unreachable!("ARM32 register offset shift type"),
                }
                a.mov_rr(Reg::Rdi, Reg::Rbp);
                if !post {
                    if add {
                        a.add32_rr(Reg::Rdi, Reg::Rcx);
                    } else {
                        a.sub32_rr(Reg::Rdi, Reg::Rcx);
                    }
                }
            } else {
                a.lea32_disp(Reg::Rdi, Reg::Rbp, i32::from(transfer.access_offset()));
            }
            match transfer.op {
                TransferOp::Store => {
                    a.mov32_rm(Reg::Rsi, Reg::Rbx, slot(transfer.rt));
                    a.emit_store_element(bytes, index, pc);
                }
                TransferOp::Load => {
                    a.emit_mem_load(bytes, false, index, pc);
                }
                TransferOp::LoadSigned(_) => {
                    a.emit_mem_load(bytes, true, index, pc);
                    a.mov32_rr(Reg::Rax, Reg::Rax);
                }
            }
            if let Some(addressing) = register_addressing {
                let (rm, shift_type, shift_imm, add) = match addressing {
                    crate::ir::transfer::RegisterAddressing::Offset {
                        rm,
                        shift_type,
                        shift_imm,
                        add,
                    }
                    | crate::ir::transfer::RegisterAddressing::Pre {
                        rm,
                        shift_type,
                        shift_imm,
                        add,
                    }
                    | crate::ir::transfer::RegisterAddressing::Post {
                        rm,
                        shift_type,
                        shift_imm,
                        add,
                    } => (rm, shift_type, shift_imm, add),
                };
                if transfer.has_writeback() {
                    a.mov32_rm(Reg::Rcx, Reg::Rbx, slot(rm));
                    match (shift_type, shift_imm) {
                        (0, 0) => {}
                        (0, amount) => a.shl32_ri(Reg::Rcx, amount),
                        (1, 0) => a.xor32_rr(Reg::Rcx, Reg::Rcx),
                        (1, amount) => a.shr32_ri(Reg::Rcx, amount),
                        (2, 0) => a.sar32_ri(Reg::Rcx, 31),
                        (2, amount) => a.sar32_ri(Reg::Rcx, amount),
                        (3, amount) => a.ror32_ri(Reg::Rcx, amount),
                        _ => unreachable!("ARM32 register offset shift type"),
                    }
                    if add {
                        a.add32_rr(Reg::Rbp, Reg::Rcx);
                    } else {
                        a.sub32_rr(Reg::Rbp, Reg::Rcx);
                    }
                    a.mov_mr(Reg::Rbx, slot(transfer.rn), Reg::Rbp);
                }
            } else if let Some(delta) = transfer.writeback() {
                a.add32_ri32(Reg::Rbp, i32::from(delta));
                a.mov_mr(Reg::Rbx, slot(transfer.rn), Reg::Rbp);
            }
            if matches!(transfer.op, TransferOp::Load | TransferOp::LoadSigned(_)) {
                a.mov_mr(Reg::Rbx, slot(transfer.rt), Reg::Rax);
            }
        }
    }
    loads_pc
}

pub(super) fn compile(block: &DecodedBlock, ops: &[A32Op]) -> Option<Vec<u8>> {
    use A32Inst::*;
    let mut a = Assembler::with_capacity(ops.len() * 56);
    let mut it = block.key.itstate;
    let mut writes_pc = false;
    let finish = a.new_label();
    for (index, op) in ops.iter().enumerate() {
        let pc = block.start_pc().wrapping_add(u64::from(op.offset));
        let next = pc.wrapping_add(u64::from(op.size));
        // Thumb IT carries its own predicate. Skipped instructions still retire.
        let cond = if op.in_it {
            if op.cond != 14 {
                return None;
            }
            it >> 4
        } else {
            match op.inst {
                Bcond { cond, .. } | Bcond32 { cond, .. } => cond,
                _ => op.cond,
            }
        };
        let skip = (cond < 14).then(|| {
            let label = a.new_label();
            a.emit_jcc_arm(cond ^ 1, label);
            label
        });
        let mut store = false;
        match op.inst {
            MovReg {
                rd,
                rm,
                shift_type: 0,
                shift_imm: 0,
                s: false,
            } if rd != REG_PC && rm != REG_PC => {
                a.mov32_rm(Reg::Rax, Reg::Rbx, slot(rm));
                a.mov_mr(Reg::Rbx, slot(rd), Reg::Rax);
            }
            MovImm {
                rd,
                imm,
                rotate,
                s: false,
            } if rd != REG_PC => {
                a.mov_ri32(Reg::Rax, decode_arm_imm(imm, rotate));
                a.mov_mr(Reg::Rbx, slot(rd), Reg::Rax);
            }
            MovWide { rd, imm16 } if rd != REG_PC => {
                a.mov64_mi32(Reg::Rbx, slot(rd), i32::from(imm16));
            }
            MovTop { rd, imm16 } if rd != REG_PC => {
                a.movzx16_rm(Reg::Rax, Reg::Rbx, slot(rd));
                a.or32_ri32(Reg::Rax, i32::from(imm16) << 16);
                a.mov_mr(Reg::Rbx, slot(rd), Reg::Rax);
            }
            It { first_cond, mask } if !op.in_it => {
                a.mov_ri32(Reg::Rax, u32::from((first_cond << 4) | mask));
                a.mov8_mr(Reg::Rbx, offsets::STATE_IT, Reg::Rax);
            }
            B { .. } | BThumb { .. } | Bcond { .. } | Bcond32 { .. } if !op.in_it => {
                let displacement = match op.inst {
                    B { imm24 } => 8 + (imm24 << 2),
                    BThumb { imm } => 4 + imm,
                    Bcond { imm8, .. } => 4 + (i32::from(imm8) << 1),
                    Bcond32 { imm32, .. } => 4 + imm32,
                    _ => unreachable!(),
                };
                a.mov_ri64(Reg::Rax, pc.wrapping_add_signed(i64::from(displacement)));
                a.jmp(finish);
            }
            Bx { rm } | Blx { rm } if !op.in_it && rm != REG_PC => {
                // BLX LR must capture its target before overwriting LR.
                a.mov32_rm(Reg::Rax, Reg::Rbx, slot(rm));
                if matches!(op.inst, Blx { .. }) {
                    a.mov_ri64(Reg::Rcx, next | u64::from(block.key.thumb_mode));
                    a.mov_mr(Reg::Rbx, slot(REG_LR), Reg::Rcx);
                }
                a.mov32_rr(Reg::Rcx, Reg::Rax);
                a.and32_ri32(Reg::Rcx, 1);
                a.mov8_mr(Reg::Rbx, offsets::STATE_THUMB, Reg::Rcx);
                a.and32_ri32(Reg::Rax, -2);
                a.jmp(finish);
            }
            Swi { imm24 } if !op.in_it => {
                a.mov32_mi(Reg::R12, offsets::CTX_EXIT_KIND, EXIT_SVC);
                a.mov32_mi(Reg::R12, offsets::CTX_EXIT_IMM, imm24);
                a.mov_ri64(Reg::Rax, pc);
                a.jmp(finish);
            }
            _ => {
                if matches!(
                    op.inst,
                    Ldm { register_list, .. } if register_list & (1 << REG_PC) != 0
                ) && (op.in_it || op.cond != 14)
                {
                    return None;
                }
                let inst = arm32::scalar(&op.inst)?;
                store = matches!(
                    inst,
                    Instruction::Transfer(transfer) if transfer.op == TransferOp::Store
                ) || matches!(
                    inst,
                    Instruction::BlockTransfer(transfer) if transfer.op == TransferOp::Store
                );
                writes_pc |= emit_scalar(
                    &mut a,
                    inst,
                    index,
                    pc,
                    if block.key.thumb_mode { 4 } else { 8 },
                );
            }
        }
        if let Some(label) = skip {
            a.bind(label);
        }
        if op.in_it {
            it = CpuState::next_itstate(it);
            a.mov_ri32(Reg::Rax, u32::from(it));
            a.mov8_mr(Reg::Rbx, offsets::STATE_IT, Reg::Rax);
        }
        if store {
            // A successful store must commit IT and writeback before SMC exit.
            a.commit_store(index, next);
        }
    }
    if !writes_pc {
        a.mov_ri64(Reg::Rax, block.end_pc());
    }
    a.bind(finish);
    a.mov_mr(Reg::Rbx, offsets::STATE_PC, Reg::Rax);
    a.add64_mi32(Reg::R12, offsets::CTX_EXECUTED, ops.len() as i32);
    if matches!(ops.last().expect("nonempty block").inst, Swi { .. }) {
        a.jmp_m(Reg::R14, offsets::HELPERS_EXIT);
    } else {
        a.dispatch(block.key.arch);
    }
    Some(a.finish())
}
