use super::helpers::{read_a32_reg, write_a32_reg};
use crate::callback::MemoryCallbacks;
use crate::decoder::A32Inst;
use crate::error::Result;
use crate::interp::ExecResult;
use crate::state::CpuState;

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    _mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<Option<ExecResult>> {
    match inst {
        // ===== System =====
        A32Inst::Swi { imm24 } => Ok(Some(ExecResult::Svc(*imm24))),
        A32Inst::Bkpt { imm } => Ok(Some(ExecResult::Brk(*imm))),
        A32Inst::Wfi | A32Inst::Wfe | A32Inst::Yield => Ok(Some(ExecResult::Continue)),
        A32Inst::It { first_cond, mask } => {
            state.start_it_block(*first_cond, *mask);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Dmb | A32Inst::Dsb | A32Inst::Isb => Ok(Some(ExecResult::Continue)),

        // ===== Status Register =====
        A32Inst::Mrs { rd, r } => {
            let value = if *r { 0 } else { u64::from(state.read_cpsr()) };
            write_a32_reg(state, *rd, value);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Msr {
            r: _,
            mask,
            field_mask,
        } => {
            if *field_mask & 0x8 != 0 && *mask & 0x1 != 0 {
                let val = read_a32_reg(state, 0, current_pc) as u32;
                state.nzcv = val
                    & (crate::state::N_FLAG
                        | crate::state::Z_FLAG
                        | crate::state::C_FLAG
                        | crate::state::V_FLAG);
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::MsrReg { rm, mask } => {
            if *mask & 0x1 != 0 {
                let val = read_a32_reg(state, *rm, current_pc) as u32;
                state.nzcv = val
                    & (crate::state::N_FLAG
                        | crate::state::Z_FLAG
                        | crate::state::C_FLAG
                        | crate::state::V_FLAG);
            }
            Ok(Some(ExecResult::Continue))
        }

        // ===== Coprocessor =====
        A32Inst::Mrc {
            cp,
            opc1,
            rt,
            crn,
            crm,
            opc2,
        } => {
            let value = match (*cp, *opc1, *crn, *crm, *opc2) {
                // TPIDRURW and TPIDRURO. The embedding backend exposes these
                // through its ARM32 C13_C0_2/C13_C0_3 register contract.
                (15, 0, 13, 0, 2) => state.tpidrro_el0,
                (15, 0, 13, 0, 3) => state.tpidr_el0,
                encoding => {
                    log::warn!("Unimplemented A32 MRC CP15 encoding: {encoding:?}");
                    0
                }
            };
            write_a32_reg(state, *rt, value);
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Mcr {
            cp,
            opc1,
            rt,
            crn,
            crm,
            opc2,
        } => {
            let value = read_a32_reg(state, *rt, current_pc);
            match (*cp, *opc1, *crn, *crm, *opc2) {
                (15, 0, 13, 0, 2) => state.tpidrro_el0 = value,
                (15, 0, 13, 0, 3) => state.tpidr_el0 = value,
                encoding => log::warn!("Unimplemented A32 MCR CP15 encoding: {encoding:?}"),
            }
            Ok(Some(ExecResult::Continue))
        }
        A32Inst::Mcrr { .. } | A32Inst::Mrrc { .. } => {
            log::warn!("Coprocessor dual-register instruction not implemented");
            Ok(Some(ExecResult::Continue))
        }

        A32Inst::Unimplemented(raw) => Err(crate::error::CpuError::Unimplemented(format!(
            "A32 0x{:08X}",
            raw
        ))),

        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoMemory;

    impl MemoryCallbacks for NoMemory {
        fn read_bytes(&self, addr: u64, _buf: &mut [u8]) -> Result<()> {
            Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: "no memory".to_string(),
            })
        }

        fn write_bytes(&self, addr: u64, _buf: &[u8]) -> Result<()> {
            Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: "no memory".to_string(),
            })
        }
    }

    #[test]
    fn unimplemented_a32_instruction_traps() {
        let mut state = CpuState::default();
        let err = execute(
            &mut state,
            &A32Inst::Unimplemented(0xE7F0_00F0),
            &NoMemory,
            0x1000,
        )
        .unwrap_err();

        assert!(matches!(err, crate::error::CpuError::Unimplemented(_)));
    }

    #[test]
    fn mrs_msr_and_sel_preserve_cpsr_extra_bits() {
        let mut state = CpuState::default();
        state.write_cpsr(0xa80a_0010);
        state.regs[0] = 0x5000_0000;
        state.regs[2] = 0xc000_0000;
        let mrs = crate::decoder::decode_a32(0xe10f_3000).unwrap(); // mrs r3, cpsr
        execute(&mut state, &mrs, &NoMemory, 0x1000).unwrap();
        assert_eq!(state.regs[3], 0xa80a_0010);

        for (inst, expected) in [
            (
                A32Inst::Msr {
                    r: 0,
                    mask: 1,
                    field_mask: 8,
                },
                0x580a_0010,
            ),
            (A32Inst::MsrReg { rm: 2, mask: 1 }, 0xc80a_0010),
            (A32Inst::MsrReg { rm: 0, mask: 0 }, 0xc80a_0010),
        ] {
            execute(&mut state, &inst, &NoMemory, 0x1000).unwrap();
            execute(&mut state, &mrs, &NoMemory, 0x1004).unwrap();
            assert_eq!(state.regs[3], expected);
            assert_eq!(state.cpsr_extra, 0x080a_0010);
        }
        execute(
            &mut state,
            &A32Inst::Mrs { rd: 3, r: true },
            &NoMemory,
            0x1008,
        )
        .unwrap();
        assert_eq!(state.regs[3], 0); // Preserve the existing unmodeled SPSR behavior.
        assert_eq!(state.read_cpsr(), 0xc80a_0010);

        state.regs[1] = 0x1122_3344;
        state.regs[2] = 0xaabb_ccdd;
        let sel = crate::decoder::decode_a32(0xe681_4fb2).unwrap(); // sel r4,r1,r2
        super::super::execute_one_a32(&mut state, &sel, &NoMemory, 0x100c).unwrap();
        assert_eq!(state.regs[4], 0x11bb_33dd);
        assert_eq!(state.read_cpsr(), 0xc80a_0010);
    }

    #[test]
    fn mrc_reads_arm32_thread_pointer_registers() {
        let mut state = CpuState {
            tpidr_el0: 0x1234_5000,
            ..CpuState::default()
        };
        execute(
            &mut state,
            &A32Inst::Mrc {
                cp: 15,
                opc1: 0,
                rt: 2,
                crn: 13,
                crm: 0,
                opc2: 3,
            },
            &NoMemory,
            0x1000,
        )
        .unwrap();
        assert_eq!(state.regs[2], 0x1234_5000);
    }
}
