use std::sync::Arc;

use super::{A32Op, A64Op, BlockKey, BlockOps, DecodedBlock};
use crate::callback::{MemoryCallbacks, PAGE_MASK, PAGE_SIZE};
use crate::decoder::{
    A32Inst, A64Inst, decode_a32, decode_a64, decode_thumb16_in_it, decode_thumb32,
};
use crate::error::Result;
use crate::interp::GuestArch;
use crate::interp::exec_a32::{self, A32OpGroup};
use crate::interp::exec_a64::{self, A64OpGroup};

/// Maximum guest instructions translated into a single basic block.
pub const MAX_BLOCK_INSNS: usize = 64;

/// Translate one guest basic block starting at `key`.
///
/// Translation stops after any control-flow, trapping, or state-serializing
/// instruction, or at a 4 KiB page boundary so page-level invalidation stays
/// exact and cheap.
pub fn translate_block(key: BlockKey, mem: &dyn MemoryCallbacks) -> Result<DecodedBlock> {
    match key.arch {
        GuestArch::AArch64 => translate_a64_block(key, mem),
        GuestArch::AArch32 => translate_a32_block(key, mem),
    }
}

fn translate_a64_block(key: BlockKey, mem: &dyn MemoryCallbacks) -> Result<DecodedBlock> {
    let start_pc = key.pc;
    let start_page = start_pc & PAGE_MASK;
    let mut ops = Vec::with_capacity(16);
    let mut offset = 0u32;

    while ops.len() < MAX_BLOCK_INSNS {
        let cur_pc = start_pc.wrapping_add(offset as u64);
        let next_end_offset = offset + 4;
        // Stop before crossing into the next 4 KiB page once we have at least
        // one instruction. A misaligned 4-byte fetch straddling a page boundary
        // is still allowed as a 1-instruction block.
        let crosses_page = (cur_pc & PAGE_MASK) != start_page
            || (cur_pc.wrapping_add(3) & PAGE_MASK) != start_page;
        if crosses_page && !ops.is_empty() {
            break;
        }

        let raw = match mem.fetch_u32(cur_pc) {
            Ok(word) => word,
            Err(err) => {
                if ops.is_empty() {
                    return Err(err);
                }
                break;
            }
        };

        let inst = decode_a64(raw)?;
        if matches!(inst, A64Inst::Unimplemented(_)) && !ops.is_empty() {
            break;
        }
        let group = exec_a64::classify_a64(&inst);
        let terminates = a64_terminates_block(&inst, group);

        ops.push(A64Op {
            offset: offset as u16,
            inst,
            group,
        });
        offset = next_end_offset;

        if terminates || crosses_page {
            break;
        }
    }

    let spans_next_page =
        offset > 0 && (start_pc.wrapping_add(offset as u64 - 1) & PAGE_MASK) != start_page;

    Ok(DecodedBlock {
        key,
        byte_len: offset,
        spans_next_page,
        ops: BlockOps::A64(Arc::from(ops)),
        hits: 0,
        #[cfg(feature = "jit")]
        jit_entry: None,
    })
}

fn translate_a32_block(key: BlockKey, mem: &dyn MemoryCallbacks) -> Result<DecodedBlock> {
    let start_pc = key.pc;
    let start_page = start_pc & PAGE_MASK;
    let mut ops = Vec::with_capacity(16);
    let mut offset = 0u32;
    let mut cur_itstate = if key.thumb_mode { key.itstate } else { 0 };

    while ops.len() < MAX_BLOCK_INSNS {
        let cur_pc = start_pc.wrapping_add(offset as u64);
        if (cur_pc & PAGE_MASK) != start_page && !ops.is_empty() {
            break;
        }

        let in_it = key.thumb_mode && cur_itstate != 0;
        let (raw_inst, size, crosses_page) = if key.thumb_mode {
            let hw = match mem.fetch_u16(cur_pc) {
                Ok(hw) => hw,
                Err(err) => {
                    if ops.is_empty() {
                        return Err(err);
                    }
                    break;
                }
            };
            if exec_a32::is_thumb32(hw) {
                let crosses = ((cur_pc & (PAGE_SIZE - 1)) + 4) > PAGE_SIZE;
                if crosses && !ops.is_empty() {
                    break;
                }
                let hw2 = match mem.fetch_u16(cur_pc.wrapping_add(2)) {
                    Ok(hw2) => hw2,
                    Err(err) => {
                        if ops.is_empty() {
                            return Err(err);
                        }
                        break;
                    }
                };
                let raw = ((hw as u32) << 16) | hw2 as u32;
                (decode_thumb32(raw)?, 4u8, crosses)
            } else {
                let crosses = ((cur_pc & (PAGE_SIZE - 1)) + 2) > PAGE_SIZE;
                (decode_thumb16_in_it(hw, in_it)?, 2u8, crosses)
            }
        } else {
            let crosses = ((cur_pc & (PAGE_SIZE - 1)) + 4) > PAGE_SIZE;
            if crosses && !ops.is_empty() {
                break;
            }
            let raw = match mem.fetch_u32(cur_pc) {
                Ok(word) => word,
                Err(err) => {
                    if ops.is_empty() {
                        return Err(err);
                    }
                    break;
                }
            };
            (decode_a32(raw)?, 4u8, crosses)
        };

        let (cond, inst, group) = exec_a32::normalize_a32(raw_inst);
        if matches!(inst, A32Inst::Unimplemented(_)) && !ops.is_empty() {
            break;
        }
        let terminates = a32_terminates_block(&inst, group);

        ops.push(A32Op {
            offset: offset as u16,
            size,
            cond,
            in_it,
            inst,
            group,
        });
        offset += size as u32;

        if in_it {
            cur_itstate = crate::state::CpuState::next_itstate(cur_itstate);
        }

        if terminates || crosses_page {
            break;
        }
    }

    let spans_next_page =
        offset > 0 && (start_pc.wrapping_add(offset as u64 - 1) & PAGE_MASK) != start_page;

    Ok(DecodedBlock {
        key,
        byte_len: offset,
        spans_next_page,
        ops: BlockOps::A32(Arc::from(ops)),
        hits: 0,
        #[cfg(feature = "jit")]
        jit_entry: None,
    })
}

#[inline(always)]
fn a64_terminates_block(inst: &A64Inst, group: A64OpGroup) -> bool {
    if group == A64OpGroup::Branch {
        return true;
    }
    matches!(
        inst,
        A64Inst::Svc { .. } | A64Inst::Brk { .. } | A64Inst::Msr { .. } | A64Inst::Unimplemented(_)
    )
}

#[inline]
fn a32_terminates_block(inst: &A32Inst, group: A32OpGroup) -> bool {
    if group == A32OpGroup::Branch {
        return true;
    }
    match inst {
        A32Inst::Swi { .. }
        | A32Inst::Bkpt { .. }
        | A32Inst::It { .. }
        | A32Inst::Msr { .. }
        | A32Inst::MsrReg { .. }
        | A32Inst::Mcr { .. }
        | A32Inst::Unimplemented(_) => true,

        // Any ARM/Thumb instruction that can write R15 (PC) ends the block.
        A32Inst::DataProcessing { rd: 15, .. }
        | A32Inst::AndReg { rd: 15, .. }
        | A32Inst::EorReg { rd: 15, .. }
        | A32Inst::SubReg { rd: 15, .. }
        | A32Inst::RsbReg { rd: 15, .. }
        | A32Inst::AddReg { rd: 15, .. }
        | A32Inst::AdcReg { rd: 15, .. }
        | A32Inst::SbcReg { rd: 15, .. }
        | A32Inst::RscReg { rd: 15, .. }
        | A32Inst::OrrReg { rd: 15, .. }
        | A32Inst::MovReg { rd: 15, .. }
        | A32Inst::BicReg { rd: 15, .. }
        | A32Inst::MvnReg { rd: 15, .. }
        | A32Inst::AndImm { rd: 15, .. }
        | A32Inst::EorImm { rd: 15, .. }
        | A32Inst::SubImm { rd: 15, .. }
        | A32Inst::RsbImm { rd: 15, .. }
        | A32Inst::AddImm { rd: 15, .. }
        | A32Inst::AdcImm { rd: 15, .. }
        | A32Inst::SbcImm { rd: 15, .. }
        | A32Inst::RscImm { rd: 15, .. }
        | A32Inst::OrrImm { rd: 15, .. }
        | A32Inst::MovImm { rd: 15, .. }
        | A32Inst::MovWide { rd: 15, .. }
        | A32Inst::MovTop { rd: 15, .. }
        | A32Inst::BicImm { rd: 15, .. }
        | A32Inst::MvnImm { rd: 15, .. }
        | A32Inst::LdrImm { rt: 15, .. }
        | A32Inst::LdrReg { rt: 15, .. }
        | A32Inst::Ldrd { rt: 14 | 15, .. } => true,

        A32Inst::Ldm { register_list, .. } => (register_list & (1 << 15)) != 0,

        _ => false,
    }
}
