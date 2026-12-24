use crate::block::{A32Op, A64Op, BlockCache, BlockKey, BlockOps, DecodedBlock, MAX_BLOCK_INSNS};
use crate::decoder::{A32Inst, A64Inst};
use crate::interp::exec_a32::helpers::REG_SP;
use crate::ir::arithmetic::{Arithmetic, Binary, Exit, Instruction, Operand, Operation, Region};
use crate::ir::{IntegerOp, LogicalOp, Product, Width};
use crate::state::Condition;

/// Only follow an already decoded, same-page edge. No speculative instruction
/// fetches or additional invalidation dependencies are needed. The two blocks
/// keep independent cache entries for direct entry, stepping and short budgets.
pub(super) fn translate<'a>(
    block: &DecodedBlock,
    cache: Option<&'a BlockCache>,
) -> Option<(Region, Option<&'a DecodedBlock>)> {
    let mut region = decode(block)?;
    let Exit::Branch {
        condition: Condition::Al,
        target,
    } = region.exit
    else {
        return Some((region, None));
    };
    if target == block.start_pc() || block.spans_next_page {
        return None;
    }
    let tail = cache?.find(BlockKey {
        pc: target,
        ..block.key
    })?;
    if tail.page() != block.page()
        || tail.spans_next_page
        || block.insn_count() + tail.insn_count() > MAX_BLOCK_INSNS
    {
        return None;
    }
    let successor = decode(tail)?;
    if !matches!(successor.exit, Exit::Branch {target, ..} if target == block.start_pc()) {
        return None;
    }
    region.body.extend(successor.body);
    region.exit = successor.exit;
    Some((region, Some(tail)))
}

fn decode(block: &DecodedBlock) -> Option<Region> {
    match &block.ops {
        BlockOps::A32(ops) => arm32(block.start_pc(), ops),
        BlockOps::A64(ops) => arm64(block.start_pc(), ops),
    }
}

fn branch_exit(pc: u64, cond: u8, displacement: i32) -> Exit {
    Exit::Branch {
        condition: Condition::from_bits(cond),
        target: pc.wrapping_add_signed(i64::from(displacement)),
    }
}

fn arm32(start: u64, ops: &[A32Op]) -> Option<Region> {
    let (branch, body) = ops.split_last()?;
    if branch.in_it {
        return None;
    }
    let pc = start.wrapping_add(u64::from(branch.offset));
    let exit = match branch.inst {
        A32Inst::Swi { imm24 } if branch.cond == 14 => Exit::Svc { pc, imm: imm24 },
        A32Inst::BThumb { imm } if branch.cond == 14 => branch_exit(pc, 14, 4 + imm),
        A32Inst::B { imm24 } => branch_exit(pc, branch.cond, 8 + (imm24 << 2)),
        A32Inst::Bcond { cond, imm8 } if branch.cond == 14 => {
            branch_exit(pc, cond, 4 + (i32::from(imm8) << 1))
        }
        A32Inst::Bcond32 { cond, imm32 } if branch.cond == 14 => branch_exit(pc, cond, 4 + imm32),
        _ => return None,
    };
    let mut operations = Vec::with_capacity(body.len());
    for op in body {
        if op.in_it || op.cond != 14 {
            return None;
        }
        let inst = crate::jit::arm32::scalar(&op.inst)?;
        let (reads, writes) = inst.effects();
        // The region allocator addresses ordinary registers in the GPR array.
        if (reads | writes) & (1 << REG_SP) != 0 {
            return None;
        }
        operations.push(inst);
    }
    Some(Region {
        body: operations,
        exit,
    })
}

fn arm64(start: u64, ops: &[A64Op]) -> Option<Region> {
    use A64Inst::*;
    let (branch, body) = ops.split_last()?;
    let pc = start.wrapping_add(u64::from(branch.offset));
    let exit = match branch.inst {
        B { imm26 } => branch_exit(pc, 14, imm26 << 2),
        Bcond { cond, imm19 } => branch_exit(pc, cond, imm19 << 2),
        Svc { imm16 } => Exit::Svc {
            pc,
            imm: u32::from(imm16),
        },
        _ => return None,
    };
    let mut operations = Vec::with_capacity(body.len());
    for op in body {
        if let Transfer(transfer) = op.inst {
            if transfer.rt == 31 || transfer.rt2 == Some(31) || transfer.rn == 31 {
                return None;
            }
            operations.push(Instruction::Transfer(transfer));
            continue;
        }
        let binary = match op.inst {
            LogicalReg {
                op: LogicalOp::Eor,
                width,
                rd,
                rn,
                rm,
                amount: 0,
                ..
            } => Some((Binary::Xor, width, rd, rn, rm)),
            Integer {
                op:
                    IntegerOp::MultiplyAccumulate {
                        product: Product::Low(width),
                        accumulator: 31,
                        subtract: false,
                    },
                rd,
                rn,
                rm,
            } => Some((Binary::MultiplyLow, width, rd, rn, rm)),
            _ => None,
        };
        if let Some((kind, width, dst, lhs, rhs)) = binary {
            if dst == 31 || lhs == 31 || rhs == 31 {
                return None;
            }
            operations.push(Instruction::Binary {
                kind,
                width,
                dst,
                lhs,
                rhs,
            });
            continue;
        }
        let (rd, lhs, rhs, is_64) = match op.inst {
            AddReg {
                rd,
                rn,
                rm,
                amount: 0,
                is_64,
                ..
            }
            | SubReg {
                rd,
                rn,
                rm,
                amount: 0,
                is_64,
                ..
            }
            | AddsReg {
                rd,
                rn,
                rm,
                amount: 0,
                is_64,
                ..
            }
            | SubsReg {
                rd,
                rn,
                rm,
                amount: 0,
                is_64,
                ..
            } => (rd, rn, Operand::Register(rm), is_64),
            AddImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            }
            | SubImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            }
            | AddsImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            }
            | SubsImm {
                rd,
                rn,
                imm12,
                shift,
                is_64,
            } => {
                let imm = u32::from(imm12) << if shift { 12 } else { 0 };
                (rd, rn, Operand::Immediate(imm), is_64)
            }
            _ => return None,
        };
        let sets_flags = matches!(
            op.inst,
            AddsReg { .. } | SubsReg { .. } | AddsImm { .. } | SubsImm { .. }
        );
        if lhs == 31 || matches!(rhs, Operand::Register(31)) || (rd == 31 && !sets_flags) {
            return None;
        }
        let kind = match op.inst {
            AddReg { .. } | AddImm { .. } | AddsReg { .. } | AddsImm { .. } => Arithmetic::Add,
            _ => Arithmetic::Sub,
        };
        let width = if is_64 { Width::W64 } else { Width::W32 };
        operations.push(Instruction::Alu(Operation {
            kind,
            width,
            dst: (rd != 31).then_some(rd),
            lhs,
            rhs,
            sets_flags,
        }));
    }
    Some(Region {
        body: operations,
        exit,
    })
}
