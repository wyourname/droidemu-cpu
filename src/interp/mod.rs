use crate::callback::MemoryCallbacks;
use crate::decoder::{
    A32Inst, A64Inst, decode_a32, decode_a64, decode_thumb16_in_it, decode_thumb32,
};
use crate::error::Result;
use crate::state::CpuState;

mod crypto;
pub mod exec_a32;
pub mod exec_a64;

pub use exec_a32::execute_one_a32;
pub use exec_a64::{ExecResult, execute_one};

/// Guest instruction set selected by the embedding backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestArch {
    AArch64,
    AArch32,
}

/// Result metadata for one fetched, decoded, and executed instruction.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutcome {
    /// Address used for instruction fetch.
    pub pc: u64,
    /// Encoded instruction size in bytes.
    pub inst_size: u8,
    /// Architectural execution result.
    pub result: ExecResult,
}

/// Decoded instruction selected by the guest execution mode.
#[derive(Debug, Clone, PartialEq)]
enum DecodedInstruction {
    AArch64(A64Inst),
    AArch32(A32Inst),
}

/// A fetched and decoded instruction ready for execution.
///
/// Keeping fetch/decode separate from execution lets callers run code hooks
/// between the two stages without decoding the instruction a second time when
/// the hook leaves code and execution mode unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedInstruction {
    pc: u64,
    inst_size: u8,
    instruction: DecodedInstruction,
    thumb_mode: bool,
    itstate: u8,
}

impl PreparedInstruction {
    /// Address from which the instruction was fetched.
    pub fn pc(&self) -> u64 {
        self.pc
    }

    /// Encoded size of the fetched instruction.
    pub fn inst_size(&self) -> u8 {
        self.inst_size
    }

    /// Whether the prepared decode still matches the state's execution mode.
    pub fn matches_state(&self, state: &CpuState) -> bool {
        state.pc == self.pc
            && state.thumb_mode == self.thumb_mode
            && (!self.thumb_mode || state.itstate == self.itstate)
    }
}

/// Fetch and decode the instruction at `state.pc` without changing CPU state.
pub fn prepare_instruction(
    state: &CpuState,
    mem: &dyn MemoryCallbacks,
    arch: GuestArch,
) -> Result<PreparedInstruction> {
    prepare_at(crate::block::BlockKey::from_state(state, arch), mem)
}

/// Fetch using a snapshot of the decode context. No CPU borrow is held while
/// the memory provider invokes fetch hooks.
pub fn prepare_at(
    key: crate::block::BlockKey,
    mem: &dyn MemoryCallbacks,
) -> Result<PreparedInstruction> {
    let crate::block::BlockKey {
        pc,
        arch,
        thumb_mode,
        itstate,
    } = key;
    let (instruction, inst_size) = match arch {
        GuestArch::AArch64 => (
            DecodedInstruction::AArch64(decode_a64(mem.fetch_u32(pc)?)?),
            4,
        ),
        GuestArch::AArch32 if !thumb_mode => (
            DecodedInstruction::AArch32(decode_a32(mem.fetch_u32(pc)?)?),
            4,
        ),
        GuestArch::AArch32 => {
            let hw = mem.fetch_u16(pc)?;
            if exec_a32::is_thumb32(hw) {
                let hw2 = mem.fetch_u16(pc.wrapping_add(2))?;
                let raw = ((hw as u32) << 16) | hw2 as u32;
                (DecodedInstruction::AArch32(decode_thumb32(raw)?), 4)
            } else {
                (
                    DecodedInstruction::AArch32(decode_thumb16_in_it(hw, itstate != 0)?),
                    2,
                )
            }
        }
    };

    Ok(PreparedInstruction {
        pc,
        inst_size,
        instruction,
        thumb_mode,
        itstate,
    })
}

/// Execute an instruction produced by [`prepare_instruction`].
pub fn execute_prepared(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    prepared: &PreparedInstruction,
) -> Result<StepOutcome> {
    if state.halted {
        return Ok(StepOutcome {
            pc: state.pc,
            inst_size: 0,
            result: ExecResult::Fault("Execution halted".to_string()),
        });
    }

    let pc = prepared.pc;
    let result = match &prepared.instruction {
        DecodedInstruction::AArch64(inst) => exec_a64::execute_one(state, inst, mem)?,
        DecodedInstruction::AArch32(inst) => {
            let in_it_block = prepared.itstate != 0;
            let execute = !in_it_block || state.eval_cond(state.current_it_condition());
            let result = if execute {
                exec_a32::execute_one_a32(state, inst, mem, pc)?
            } else {
                ExecResult::Continue
            };
            if in_it_block {
                state.advance_it_state();
            }
            result
        }
    };

    if result == ExecResult::Continue && state.pc == pc {
        state.pc = pc.wrapping_add(prepared.inst_size as u64);
    }

    Ok(StepOutcome {
        pc,
        inst_size: prepared.inst_size,
        result,
    })
}

/// Return the encoded size of the instruction at `state.pc` without decoding it.
pub fn instruction_size(
    state: &CpuState,
    mem: &dyn MemoryCallbacks,
    arch: GuestArch,
) -> Result<u8> {
    match arch {
        GuestArch::AArch64 => {
            mem.fetch_u32(state.pc)?;
            Ok(4)
        }
        GuestArch::AArch32 if !state.thumb_mode => {
            mem.fetch_u32(state.pc)?;
            Ok(4)
        }
        GuestArch::AArch32 => {
            let hw = mem.fetch_u16(state.pc)?;
            if exec_a32::is_thumb32(hw) {
                Ok(4)
            } else {
                Ok(2)
            }
        }
    }
}

/// Fetch, decode, execute, and advance PC for one guest instruction.
///
/// Trap-like results such as SVC/BRK leave `state.pc` at the trapping
/// instruction. Plain `Continue` advances PC only when execution did not
/// explicitly write PC.
pub fn step(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    arch: GuestArch,
) -> Result<StepOutcome> {
    if state.halted {
        return Ok(StepOutcome {
            pc: state.pc,
            inst_size: 0,
            result: ExecResult::Fault("Execution halted".to_string()),
        });
    }

    let prepared = prepare_instruction(state, mem, arch)?;
    execute_prepared(state, mem, &prepared)
}

/// Run the interpreter until it traps, faults, halts, or reaches `until`.
pub fn run(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    arch: GuestArch,
    begin: u64,
    until: u64,
) -> ExecResult {
    state.pc = begin;

    loop {
        if state.pc == until {
            return ExecResult::Continue;
        }

        match step(state, mem, arch) {
            Ok(StepOutcome {
                result: ExecResult::Continue | ExecResult::BranchTaken,
                ..
            }) => {}
            Ok(outcome) => return outcome.result,
            Err(e) => return ExecResult::Fault(format!("{}", e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::CpuError;
    use std::cell::RefCell;

    struct TestMemory {
        base: u64,
        data: RefCell<Vec<u8>>,
    }

    impl TestMemory {
        fn new(base: u64, data: &[u8]) -> Self {
            Self {
                base,
                data: RefCell::new(data.to_vec()),
            }
        }

        fn checked_offset(&self, addr: u64, len: usize) -> Result<usize> {
            let offset = addr
                .checked_sub(self.base)
                .ok_or_else(|| CpuError::MemoryFault {
                    addr,
                    msg: "address below mapping".to_string(),
                })? as usize;
            if offset + len > self.data.borrow().len() {
                return Err(CpuError::MemoryFault {
                    addr,
                    msg: "address outside mapping".to_string(),
                });
            }
            Ok(offset)
        }
    }

    impl MemoryCallbacks for TestMemory {
        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> Result<()> {
            let offset = self.checked_offset(addr, buf.len())?;
            buf.copy_from_slice(&self.data.borrow()[offset..offset + buf.len()]);
            Ok(())
        }

        fn write_bytes(&self, addr: u64, buf: &[u8]) -> Result<()> {
            let offset = self.checked_offset(addr, buf.len())?;
            self.data.borrow_mut()[offset..offset + buf.len()].copy_from_slice(buf);
            Ok(())
        }
    }

    #[test]
    fn step_advances_pc_for_plain_a64_instruction() {
        let mem = TestMemory::new(0x1000, &[0x40, 0x05, 0x80, 0xD2]); // mov x0, #42
        let mut state = CpuState {
            pc: 0x1000,
            ..Default::default()
        };

        let outcome = step(&mut state, &mem, GuestArch::AArch64).unwrap();

        assert_eq!(outcome.pc, 0x1000);
        assert_eq!(outcome.inst_size, 4);
        assert_eq!(outcome.result, ExecResult::Continue);
        assert_eq!(state.pc, 0x1004);
        assert_eq!(state.read_reg(0), 42);
    }

    #[test]
    fn step_keeps_pc_on_a64_svc() {
        let mem = TestMemory::new(0x1000, &[0x61, 0x24, 0x00, 0xD4]); // svc #0x123
        let mut state = CpuState {
            pc: 0x1000,
            ..Default::default()
        };

        let outcome = step(&mut state, &mem, GuestArch::AArch64).unwrap();

        assert_eq!(outcome.result, ExecResult::Svc(0x123));
        assert_eq!(state.pc, 0x1000);
    }

    #[test]
    fn step_preserves_a32_swi_imm24() {
        let mem = TestMemory::new(0x1000, &[0x56, 0x34, 0x12, 0xEF]); // swi #0x123456
        let mut state = CpuState {
            pc: 0x1000,
            ..Default::default()
        };

        let outcome = step(&mut state, &mem, GuestArch::AArch32).unwrap();

        assert_eq!(outcome.result, ExecResult::Svc(0x12_3456));
        assert_eq!(state.pc, 0x1000);
    }

    #[test]
    fn thumb_ite_executes_then_or_else_and_preserves_cmp_flags() {
        // cmp r1, #2; ite ls; movls r0, #0; movhi r0, #22
        let mem = TestMemory::new(0x1000, &[0x02, 0x29, 0x94, 0xbf, 0x00, 0x20, 0x16, 0x20]);

        let mut lower = CpuState {
            thumb_mode: true,
            pc: 0x1000,
            ..CpuState::default()
        };
        lower.regs[1] = 1;
        assert_eq!(
            run(&mut lower, &mem, GuestArch::AArch32, 0x1000, 0x1008),
            ExecResult::Continue
        );
        assert_eq!(lower.regs[0], 0);
        assert!(!lower.c_flag());
        assert!(!lower.in_it_block());

        let mut higher = CpuState {
            thumb_mode: true,
            pc: 0x1000,
            ..CpuState::default()
        };
        higher.regs[1] = 3;
        assert_eq!(
            run(&mut higher, &mem, GuestArch::AArch32, 0x1000, 0x1008),
            ExecResult::Continue
        );
        assert_eq!(higher.regs[0], 22);
        assert!(higher.c_flag());
        assert!(!higher.in_it_block());
    }

    #[test]
    fn thumb32_imm12_load_keeps_base_register_unchanged() {
        // ldrh.w r0, [r1, #4]
        let mem = TestMemory::new(0x1000, &[0xb1, 0xf8, 0x04, 0x00, 0, 0, 0, 0, 0x34, 0x12]);
        let mut state = CpuState {
            thumb_mode: true,
            pc: 0x1000,
            ..CpuState::default()
        };
        state.regs[1] = 0x1004;

        let outcome = step(&mut state, &mem, GuestArch::AArch32).unwrap();
        assert_eq!(outcome.result, ExecResult::Continue);
        assert_eq!(state.regs[0], 0x1234);
        assert_eq!(state.regs[1], 0x1004);
    }

    #[test]
    fn thumb_register_add_reads_unaligned_pipelined_pc() {
        // nop; add r0, pc.  At 0x1002 the architectural PC value is 0x1006,
        // even though literal-addressing instructions align that value.
        let mem = TestMemory::new(0x1000, &[0x00, 0xbf, 0x78, 0x44]);
        let mut state = CpuState {
            thumb_mode: true,
            pc: 0x1002,
            ..CpuState::default()
        };
        state.regs[0] = 0x20;

        let outcome = step(&mut state, &mem, GuestArch::AArch32).unwrap();

        assert_eq!(outcome.result, ExecResult::Continue);
        assert_eq!(state.regs[0], 0x1026);
    }

    #[test]
    fn thumb_literal_load_and_adr_align_pipelined_pc() {
        // nop; ldr r0, [pc, #4]; adr r1, #0; nop; literal
        let mem = TestMemory::new(
            0x1000,
            &[
                0x00, 0xbf, 0x01, 0x48, 0x00, 0xa1, 0x00, 0xbf, 0x78, 0x56, 0x34, 0x12,
            ],
        );
        let mut state = CpuState {
            thumb_mode: true,
            pc: 0x1002,
            ..CpuState::default()
        };

        let ldr = step(&mut state, &mem, GuestArch::AArch32).unwrap();
        let adr = step(&mut state, &mem, GuestArch::AArch32).unwrap();

        assert_eq!(ldr.result, ExecResult::Continue);
        assert_eq!(adr.result, ExecResult::Continue);
        assert_eq!(state.regs[0], 0x1234_5678);
        assert_eq!(state.regs[1], 0x1008);
    }

    #[test]
    fn thumb_neon_vshr_s64_shifts_raw_integer_lanes() {
        // vshr.s64 d16, d17, #12
        let mem = TestMemory::new(0x1000, &[0xf4, 0xef, 0xb1, 0x00]);
        let mut state = CpuState {
            thumb_mode: true,
            pc: 0x1000,
            ..CpuState::default()
        };
        state.write_vreg(17, (-0x1234_5000i64) as u64);

        let outcome = step(&mut state, &mem, GuestArch::AArch32).unwrap();

        assert_eq!(outcome.result, ExecResult::Continue);
        assert_eq!(state.read_vreg(16), (-0x1_2345i64) as u64);
    }

    #[test]
    fn thumb_blx_register_preserves_thumb_return_state_in_lr() {
        let mut code = vec![0u8; 0x14];
        code[0..2].copy_from_slice(&[0x98, 0x47]); // blx r3
        code[0x10..0x14].copy_from_slice(&[0x1e, 0xff, 0x2f, 0xe1]); // bx lr (ARM)
        let mem = TestMemory::new(0x1000, &code);
        let mut state = CpuState {
            thumb_mode: true,
            pc: 0x1000,
            ..CpuState::default()
        };
        state.regs[3] = 0x1010;

        let call = step(&mut state, &mem, GuestArch::AArch32).unwrap();
        assert_eq!(call.result, ExecResult::BranchTaken);
        assert_eq!(state.pc, 0x1010);
        assert!(!state.thumb_mode);
        assert_eq!(state.regs[14], 0x1003);

        let ret = step(&mut state, &mem, GuestArch::AArch32).unwrap();
        assert_eq!(ret.result, ExecResult::BranchTaken);
        assert_eq!(state.pc, 0x1002);
        assert!(state.thumb_mode);
    }
}
