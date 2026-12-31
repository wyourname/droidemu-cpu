mod alu;
mod branch;
mod data;
pub(crate) mod helpers;
mod load_store;
mod neon;
mod system;
mod vfp;

use crate::callback::MemoryCallbacks;
use crate::decoder::A32Inst;
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::Condition;
use crate::state::CpuState;

/// Execution module hint attached to cached A32/Thumb instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum A32OpGroup {
    Alu,
    LoadStore,
    Branch,
    System,
    Neon,
    Vfp,
}

/// Normalize condition wrapper and LDM/STM alias variants once at block decode
/// time so the execution loop never heap-dereferences `WithCond` or recurses.
pub(crate) fn normalize_a32(inst: A32Inst) -> (u8, A32Inst, A32OpGroup) {
    let (cond, inner) = match inst {
        A32Inst::WithCond { cond, inst } => (cond, *inst),
        other => (0xE, other),
    };
    let normalized = match inner {
        A32Inst::Ldmia {
            rn,
            register_list,
            w,
        } => A32Inst::Ldm {
            rn,
            register_list,
            p: false,
            u: true,
            s: false,
            w,
        },
        A32Inst::Stmia {
            rn,
            register_list,
            w,
        } => A32Inst::Stm {
            rn,
            register_list,
            p: false,
            u: true,
            s: false,
            w,
        },
        A32Inst::Ldmdb {
            rn,
            register_list,
            w,
        } => A32Inst::Ldm {
            rn,
            register_list,
            p: true,
            u: false,
            s: false,
            w,
        },
        A32Inst::Stmdb {
            rn,
            register_list,
            w,
        } => A32Inst::Stm {
            rn,
            register_list,
            p: true,
            u: false,
            s: false,
            w,
        },
        other => other,
    };
    let group = classify_a32(&normalized);
    (cond, normalized, group)
}

#[inline]
pub(crate) fn classify_a32(inst: &A32Inst) -> A32OpGroup {
    match inst {
        A32Inst::B { .. }
        | A32Inst::BThumb { .. }
        | A32Inst::Bl { .. }
        | A32Inst::BlThumb { .. }
        | A32Inst::Bx { .. }
        | A32Inst::Blx { .. }
        | A32Inst::BlxImm { .. }
        | A32Inst::Bxj { .. }
        | A32Inst::Bcond { .. }
        | A32Inst::Bcond32 { .. }
        | A32Inst::Cbz { .. }
        | A32Inst::Cbnz { .. }
        | A32Inst::Tbb { .. }
        | A32Inst::Tbh { .. } => A32OpGroup::Branch,

        A32Inst::Swi { .. }
        | A32Inst::Bkpt { .. }
        | A32Inst::Wfi
        | A32Inst::Wfe
        | A32Inst::Yield
        | A32Inst::It { .. }
        | A32Inst::Dmb
        | A32Inst::Dsb
        | A32Inst::Isb
        | A32Inst::Mrs { .. }
        | A32Inst::Msr { .. }
        | A32Inst::MsrReg { .. }
        | A32Inst::Mrc { .. }
        | A32Inst::Mcr { .. }
        | A32Inst::Mcrr { .. }
        | A32Inst::Mrrc { .. }
        | A32Inst::Unimplemented(_) => A32OpGroup::System,

        A32Inst::NeonThreeSame { .. }
        | A32Inst::NeonNarrow { .. }
        | A32Inst::NeonAes { .. }
        | A32Inst::NeonSha256Three { .. }
        | A32Inst::NeonSha256Schedule0 { .. }
        | A32Inst::NeonSha1Three { .. }
        | A32Inst::NeonSha1Two { .. }
        | A32Inst::NeonLoadStoreStructures { .. } => A32OpGroup::Neon,

        A32Inst::VfpAdd { .. }
        | A32Inst::VfpSub { .. }
        | A32Inst::VfpMul { .. }
        | A32Inst::VfpDiv { .. }
        | A32Inst::VfpSqrt { .. }
        | A32Inst::VfpAbs { .. }
        | A32Inst::VfpNeg { .. }
        | A32Inst::VfpMov { .. }
        | A32Inst::VfpMovImm { .. }
        | A32Inst::VfpMovFromGp { .. }
        | A32Inst::VfpMovToGp { .. }
        | A32Inst::VfpMovCorePair { .. }
        | A32Inst::VfpCmp { .. }
        | A32Inst::VfpCmpe { .. }
        | A32Inst::VfpCmpz { .. }
        | A32Inst::VfpCmpez { .. }
        | A32Inst::VfpCvtFloatInt { .. }
        | A32Inst::VfpCvtFloatFloat { .. }
        | A32Inst::VfpCvtFloatFixedPoint { .. }
        | A32Inst::VfpCvtHalf { .. }
        | A32Inst::VfpFma { .. }
        | A32Inst::VfpFms { .. }
        | A32Inst::VldrVfp { .. }
        | A32Inst::VstrVfp { .. }
        | A32Inst::VfpLoadStoreMultiple { .. }
        | A32Inst::Vmrs { .. }
        | A32Inst::Vmsr { .. }
        | A32Inst::NeonShrImm { .. } => A32OpGroup::Vfp,

        A32Inst::LdrImm { .. }
        | A32Inst::StrImm { .. }
        | A32Inst::LdrbImm { .. }
        | A32Inst::StrbImm { .. }
        | A32Inst::LdrReg { .. }
        | A32Inst::StrReg { .. }
        | A32Inst::LdrbReg { .. }
        | A32Inst::StrbReg { .. }
        | A32Inst::LdrhImm { .. }
        | A32Inst::StrhImm { .. }
        | A32Inst::LdrhReg { .. }
        | A32Inst::StrhReg { .. }
        | A32Inst::LdrsbImm { .. }
        | A32Inst::LdrsbReg { .. }
        | A32Inst::LdrshImm { .. }
        | A32Inst::LdrshReg { .. }
        | A32Inst::Ldrd { .. }
        | A32Inst::Strd { .. }
        | A32Inst::Ldm { .. }
        | A32Inst::Stm { .. }
        | A32Inst::Ldmia { .. }
        | A32Inst::Stmia { .. }
        | A32Inst::Ldmdb { .. }
        | A32Inst::Stmdb { .. }
        | A32Inst::Ldrex { .. }
        | A32Inst::Strex { .. }
        | A32Inst::Ldrexh { .. }
        | A32Inst::Strexh { .. }
        | A32Inst::Ldrexd { .. }
        | A32Inst::Strexd { .. } => A32OpGroup::LoadStore,

        _ => A32OpGroup::Alu,
    }
}

/// Execute a pre-normalized, pre-classified A32/Thumb instruction.
#[inline]
pub(crate) fn execute_normalized_a32(
    state: &mut CpuState,
    cond: u8,
    inst: &A32Inst,
    group: A32OpGroup,
    mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<ExecResult> {
    if cond != 0xE && !state.eval_cond(Condition::from_bits(cond)) {
        return Ok(ExecResult::Continue);
    }
    let direct = match group {
        A32OpGroup::Alu => alu::execute(state, inst, mem, current_pc)?,
        A32OpGroup::LoadStore => load_store::execute(state, inst, mem, current_pc)?,
        A32OpGroup::Branch => branch::execute(state, inst, mem, current_pc)?,
        A32OpGroup::System => system::execute(state, inst, mem, current_pc)?,
        A32OpGroup::Neon => neon::execute(state, inst, mem, current_pc)?,
        A32OpGroup::Vfp => vfp::execute(state, inst, mem, current_pc)?,
    };
    if let Some(result) = direct {
        return Ok(result);
    }
    execute_one_a32(state, inst, mem, current_pc)
}

/// Execute a single decoded A32 instruction.
pub fn execute_one_a32(
    state: &mut CpuState,
    inst: &A32Inst,
    mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<ExecResult> {
    // Handle condition wrapper
    if let A32Inst::WithCond { cond, inst: inner } = inst {
        if *cond != 0xE {
            let cond_enum = Condition::from_bits(*cond);
            if !state.eval_cond(cond_enum) {
                return Ok(ExecResult::Continue);
            }
        }
        return execute_one_a32(state, inner, mem, current_pc);
    }

    // Handle LDM/STM aliases that delegate to the generic LDM/STM forms
    match inst {
        A32Inst::Ldmia {
            rn,
            register_list,
            w,
        } => {
            return execute_one_a32(
                state,
                &A32Inst::Ldm {
                    rn: *rn,
                    register_list: *register_list,
                    p: false,
                    u: true,
                    s: false,
                    w: *w,
                },
                mem,
                current_pc,
            );
        }
        A32Inst::Stmia {
            rn,
            register_list,
            w,
        } => {
            return execute_one_a32(
                state,
                &A32Inst::Stm {
                    rn: *rn,
                    register_list: *register_list,
                    p: false,
                    u: true,
                    s: false,
                    w: *w,
                },
                mem,
                current_pc,
            );
        }
        A32Inst::Ldmdb {
            rn,
            register_list,
            w,
        } => {
            return execute_one_a32(
                state,
                &A32Inst::Ldm {
                    rn: *rn,
                    register_list: *register_list,
                    p: true,
                    u: false,
                    s: false,
                    w: *w,
                },
                mem,
                current_pc,
            );
        }
        A32Inst::Stmdb {
            rn,
            register_list,
            w,
        } => {
            return execute_one_a32(
                state,
                &A32Inst::Stm {
                    rn: *rn,
                    register_list: *register_list,
                    p: true,
                    u: false,
                    s: false,
                    w: *w,
                },
                mem,
                current_pc,
            );
        }
        _ => {}
    }

    if let Some(result) = alu::execute(state, inst, mem, current_pc)? {
        return Ok(result);
    }
    if let Some(result) = load_store::execute(state, inst, mem, current_pc)? {
        return Ok(result);
    }
    if let Some(result) = branch::execute(state, inst, mem, current_pc)? {
        return Ok(result);
    }
    if let Some(result) = system::execute(state, inst, mem, current_pc)? {
        return Ok(result);
    }
    if let Some(result) = neon::execute(state, inst, mem, current_pc)? {
        return Ok(result);
    }
    if let Some(result) = vfp::execute(state, inst, mem, current_pc)? {
        return Ok(result);
    }
    unreachable!("Unhandled A32 instruction: {:?}", inst)
}

/// Run the ARM32 interpreter loop (supports both ARM and Thumb modes).
pub fn run_a32(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    begin: u64,
    until: u64,
) -> ExecResult {
    super::run(state, mem, super::GuestArch::AArch32, begin, until)
}

/// Check if a Thumb halfword is the first half of a 32-bit Thumb instruction.
pub(crate) fn is_thumb32(hw: u16) -> bool {
    let top5 = (hw >> 11) & 0x1F;
    top5 == 0b11101 || top5 == 0b11110 || top5 == 0b11111
}
