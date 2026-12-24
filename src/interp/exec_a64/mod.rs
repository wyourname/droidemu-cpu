mod alu;
mod branch;
mod helpers;
mod load_store;
mod simd_fp;
mod system;

use crate::callback::MemoryCallbacks;
use crate::decoder::A64Inst;
use crate::error::Result;
use crate::state::CpuState;

/// Result of executing a single instruction.
#[derive(Debug, Clone, PartialEq)]
pub enum ExecResult {
    /// Continue to next instruction.
    Continue,
    /// Branch was taken (PC already updated).
    BranchTaken,
    /// Supervisor call (SVC) with immediate.
    Svc(u32),
    /// Breakpoint (BRK) with immediate.
    Brk(u16),
    /// Memory access fault.
    Fault(String),
}

/// Execution module hint attached to cached A64 instructions for direct dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum A64OpGroup {
    Alu,
    LoadStore,
    Branch,
    SimdFp,
    System,
}

/// Fast coarse classification of an `A64Inst` into its execution module.
#[inline]
pub(crate) fn classify_a64(inst: &A64Inst) -> A64OpGroup {
    match inst {
        A64Inst::B { .. }
        | A64Inst::Bl { .. }
        | A64Inst::Br { .. }
        | A64Inst::Blr { .. }
        | A64Inst::Ret { .. }
        | A64Inst::Bcond { .. }
        | A64Inst::Cbz { .. }
        | A64Inst::Cbnz { .. }
        | A64Inst::Tbz { .. }
        | A64Inst::Tbnz { .. } => A64OpGroup::Branch,

        A64Inst::Svc { .. }
        | A64Inst::Brk { .. }
        | A64Inst::Mrs { .. }
        | A64Inst::Msr { .. }
        | A64Inst::Dmb { .. }
        | A64Inst::Dsb { .. }
        | A64Inst::Isb
        | A64Inst::Hint { .. }
        | A64Inst::Yield
        | A64Inst::Wfe
        | A64Inst::Wfi
        | A64Inst::Sev
        | A64Inst::Clrex { .. }
        | A64Inst::Unimplemented(_) => A64OpGroup::System,

        A64Inst::LdrReg { .. }
        | A64Inst::StrReg { .. }
        | A64Inst::LdrsbReg { .. }
        | A64Inst::LdrshReg { .. }
        | A64Inst::LdrswReg { .. }
        | A64Inst::Transfer(_)
        | A64Inst::LdpFp { .. }
        | A64Inst::StpFp { .. }
        | A64Inst::LdpFpPost { .. }
        | A64Inst::StpFpPost { .. }
        | A64Inst::LdpFpPre { .. }
        | A64Inst::StpFpPre { .. }
        | A64Inst::LdrFpImm { .. }
        | A64Inst::StrFpImm { .. }
        | A64Inst::LdrFpReg { .. }
        | A64Inst::StrFpReg { .. }
        | A64Inst::LdrFpPre { .. }
        | A64Inst::StrFpPre { .. }
        | A64Inst::LdrFpPost { .. }
        | A64Inst::StrFpPost { .. }
        | A64Inst::LdrFpUnscaled { .. }
        | A64Inst::StrFpUnscaled { .. }
        | A64Inst::LdrLit { .. }
        | A64Inst::LdrswLit { .. }
        | A64Inst::LdrFpLit { .. }
        | A64Inst::SimdLdStMulti { .. }
        | A64Inst::Ldxr { .. }
        | A64Inst::Stxr { .. }
        | A64Inst::Ldaxr { .. }
        | A64Inst::Stlxr { .. }
        | A64Inst::Ldar { .. }
        | A64Inst::Stlr { .. }
        | A64Inst::AtomicOp { .. } => A64OpGroup::LoadStore,

        A64Inst::Movz { .. }
        | A64Inst::Movk { .. }
        | A64Inst::Movn { .. }
        | A64Inst::AddImm { .. }
        | A64Inst::SubImm { .. }
        | A64Inst::AddsImm { .. }
        | A64Inst::SubsImm { .. }
        | A64Inst::AddReg { .. }
        | A64Inst::SubReg { .. }
        | A64Inst::AddsReg { .. }
        | A64Inst::SubsReg { .. }
        | A64Inst::AddExt { .. }
        | A64Inst::SubExt { .. }
        | A64Inst::AddsExt { .. }
        | A64Inst::SubsExt { .. }
        | A64Inst::Adc { .. }
        | A64Inst::AndImm { .. }
        | A64Inst::OrrImm { .. }
        | A64Inst::EorImm { .. }
        | A64Inst::AndsImm { .. }
        | A64Inst::LogicalReg { .. }
        | A64Inst::Lslv { .. }
        | A64Inst::Lsrv { .. }
        | A64Inst::Asrv { .. }
        | A64Inst::Rorv { .. }
        | A64Inst::Crc32 { .. }
        | A64Inst::Rbit { .. }
        | A64Inst::Rev16 { .. }
        | A64Inst::Rev32 { .. }
        | A64Inst::Rev64 { .. }
        | A64Inst::Clz { .. }
        | A64Inst::Cls { .. }
        | A64Inst::Integer { .. }
        | A64Inst::Smulh { .. }
        | A64Inst::Umulh { .. }
        | A64Inst::Sdiv { .. }
        | A64Inst::Udiv { .. }
        | A64Inst::Csel { .. }
        | A64Inst::Csinc { .. }
        | A64Inst::Csinv { .. }
        | A64Inst::Csneg { .. }
        | A64Inst::Sbfm { .. }
        | A64Inst::Bfm { .. }
        | A64Inst::Ubfm { .. }
        | A64Inst::Adr { .. }
        | A64Inst::Adrp { .. }
        | A64Inst::AddImmSP { .. }
        | A64Inst::CcmnImm { .. }
        | A64Inst::CcmpImm { .. }
        | A64Inst::CcmnReg { .. }
        | A64Inst::CcmpReg { .. }
        | A64Inst::Nop => A64OpGroup::Alu,

        _ => A64OpGroup::SimdFp,
    }
}

/// Execute a decoded A64 instruction directly in its pre-classified group.
#[inline]
pub(crate) fn execute_grouped(
    state: &mut CpuState,
    inst: &A64Inst,
    group: A64OpGroup,
    mem: &dyn MemoryCallbacks,
) -> Result<ExecResult> {
    let direct = match group {
        A64OpGroup::Alu => alu::execute(state, inst)?,
        A64OpGroup::LoadStore => load_store::execute(state, inst, mem)?,
        A64OpGroup::Branch => branch::execute(state, inst)?,
        A64OpGroup::SimdFp => simd_fp::execute(state, inst, mem)?,
        A64OpGroup::System => system::execute(state, inst)?,
    };
    if let Some(result) = direct {
        return Ok(result);
    }
    execute_one(state, inst, mem)
}

/// Execute a single decoded A64 instruction.
pub fn execute_one(
    state: &mut CpuState,
    inst: &A64Inst,
    mem: &dyn MemoryCallbacks,
) -> Result<ExecResult> {
    if let Some(result) = alu::execute(state, inst)? {
        return Ok(result);
    }
    if let Some(result) = load_store::execute(state, inst, mem)? {
        return Ok(result);
    }
    if let Some(result) = branch::execute(state, inst)? {
        return Ok(result);
    }
    if let Some(result) = simd_fp::execute(state, inst, mem)? {
        return Ok(result);
    }
    if let Some(result) = system::execute(state, inst)? {
        return Ok(result);
    }
    unreachable!("Unhandled A64 instruction: {:?}", inst)
}

/// Main interpreter execution loop.
pub fn run(state: &mut CpuState, mem: &dyn MemoryCallbacks, begin: u64, until: u64) -> ExecResult {
    super::run(state, mem, super::GuestArch::AArch64, begin, until)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_a64;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    struct TestMemory {
        data: RefCell<BTreeMap<u64, Vec<u8>>>,
    }

    impl TestMemory {
        fn new() -> Self {
            Self {
                data: RefCell::new(BTreeMap::new()),
            }
        }

        fn map(&mut self, addr: u64, size: usize) {
            self.data.get_mut().insert(addr, vec![0u8; size]);
        }

        fn write_code(&mut self, addr: u64, code: &[u8]) {
            let map = self.data.get_mut();
            for (base, region) in map.iter_mut() {
                let end = *base + region.len() as u64;
                if addr >= *base && addr + code.len() as u64 <= end {
                    let offset = (addr - *base) as usize;
                    region[offset..offset + code.len()].copy_from_slice(code);
                    return;
                }
            }
            panic!("Address 0x{:x} not mapped", addr);
        }
    }

    impl MemoryCallbacks for TestMemory {
        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> crate::error::Result<()> {
            let map = self.data.borrow();
            for (base, region) in map.iter() {
                let end = *base + region.len() as u64;
                if addr >= *base && addr + buf.len() as u64 <= end {
                    let offset = (addr - *base) as usize;
                    buf.copy_from_slice(&region[offset..offset + buf.len()]);
                    return Ok(());
                }
            }
            Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: "not mapped".to_string(),
            })
        }

        fn write_bytes(&self, addr: u64, buf: &[u8]) -> crate::error::Result<()> {
            let mut map = self.data.borrow_mut();
            for (base, region) in map.iter_mut() {
                let end = *base + region.len() as u64;
                if addr >= *base && addr + buf.len() as u64 <= end {
                    let offset = (addr - *base) as usize;
                    region[offset..offset + buf.len()].copy_from_slice(buf);
                    return Ok(());
                }
            }
            Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: "not mapped".to_string(),
            })
        }
    }

    #[test]
    fn test_basic_a64_mov_add_brk() {
        let code: [u8; 12] = [
            0x40, 0x05, 0x80, 0xD2, // mov x0, #42
            0x00, 0x04, 0x00, 0x91, // add x0, x0, #1
            0x00, 0x00, 0x20, 0xD4, // brk #0
        ];

        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);
        mem.write_code(0x1000000, &code);

        let mut state = CpuState::default();
        let result = run(&mut state, &mem, 0x1000000, 0x100000C);

        match result {
            ExecResult::Brk(0) => {}
            _ => panic!("Expected Brk(0), got {:?}", result),
        }
        assert_eq!(state.read_reg(0), 43);
    }

    #[test]
    fn test_a64_sub_sets_flags() {
        let code: [u8; 4] = [
            0x20, 0x00, 0x02, 0xEB, // subs x0, x1, x2
        ];

        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);
        mem.write_code(0x1000000, &code);

        let mut state = CpuState::default();
        state.write_reg(1, 10);
        state.write_reg(2, 3);

        let result = execute_one(
            &mut state,
            &A64Inst::SubsReg {
                rd: 0,
                rn: 1,
                rm: 2,
                shift: 0,
                amount: 0,
                is_64: true,
            },
            &mem,
        );

        assert_eq!(result.unwrap(), ExecResult::Continue);
        assert_eq!(state.read_reg(0), 7);
        assert!(!state.z_flag());
        assert!(!state.n_flag());
    }

    #[test]
    fn a64_add_extended_register_sign_extends_word_source() {
        let mut state = CpuState::default();
        let mem = TestMemory::new();
        state.write_reg(0, 0x7fff_ffff_ffff_f570);
        state.write_reg(30, 0xffff_ffff_ffff_ffe8);

        execute_one(
            &mut state,
            &A64Inst::AddExt {
                rd: 9,
                rn: 0,
                rm: 30,
                extend: 0b110,
                amount: 0,
                is_64: true,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_reg(9), 0x7fff_ffff_ffff_f558);
    }

    #[test]
    fn a64_cmn_word_uses_32bit_signed_flags() {
        let mut state = CpuState::default();
        let mem = TestMemory::new();
        state.write_reg(30, 0xffff_ffff_ffff_ffe8);

        execute_one(
            &mut state,
            &A64Inst::AddsImm {
                rd: 31,
                rn: 30,
                imm12: 7,
                shift: false,
                is_64: false,
            },
            &mem,
        )
        .unwrap();

        assert!(state.n_flag());
        assert!(!state.v_flag());
        assert_ne!(state.n_flag(), state.v_flag());
    }

    #[test]
    fn a64_cmp_extended_zero_destination_does_not_modify_sp() {
        let mut state = CpuState::default();
        let mem = TestMemory::new();
        state.sp = 0x8000_0000;
        state.write_reg(0, 2);
        state.write_reg(5, 1);

        execute_one(
            &mut state,
            &A64Inst::SubsExt {
                rd: 31,
                rn: 0,
                rm: 5,
                extend: 0b001,
                amount: 0,
                is_64: false,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.sp, 0x8000_0000);
        assert!(!state.z_flag());
    }

    #[test]
    fn test_a64_movz_movk() {
        let mut state = CpuState::default();
        let mem = TestMemory::new();

        execute_one(
            &mut state,
            &A64Inst::Movz {
                rd: 0,
                imm16: 0x1234,
                shift: 0,
            },
            &mem,
        )
        .unwrap();
        assert_eq!(state.read_reg(0), 0x1234);

        execute_one(
            &mut state,
            &A64Inst::Movk {
                rd: 0,
                imm16: 0xABCD,
                shift: 16,
                is_64: true,
            },
            &mem,
        )
        .unwrap();
        assert_eq!(state.read_reg(0), 0xABCD1234);
    }

    #[test]
    fn test_a64_branch() {
        let code: [u8; 12] = [
            0x02, 0x00, 0x00, 0x14, // b +8
            0x00, 0x05, 0x80, 0xD2, // mov x0, #42 (skipped)
            0x01, 0x05, 0x80, 0xD2, // mov x1, #42 (target)
        ];

        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);
        mem.write_code(0x1000000, &code);

        let mut state = CpuState {
            pc: 0x1000000,
            ..Default::default()
        };
        let result = execute_one(&mut state, &A64Inst::B { imm26: 2 }, &mem);
        assert_eq!(result.unwrap(), ExecResult::BranchTaken);
        assert_eq!(state.pc, 0x1000008);
    }

    #[test]
    fn test_a64_ldr_str() {
        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);

        let mut state = CpuState::default();
        state.write_reg(1, 0x1000100);

        execute_one(&mut state, &decode_a64(0xf9000020).unwrap(), &mem).unwrap();

        state.write_reg(0, 42);
        execute_one(&mut state, &decode_a64(0xf9000020).unwrap(), &mem).unwrap();
        execute_one(&mut state, &decode_a64(0xf9400022).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(2), 42);
    }

    #[test]
    fn a64_flag_setting_xzr_destination_does_not_modify_sp() {
        let mem = TestMemory::new();
        let mut state = CpuState {
            sp: 0x8000_0000,
            ..Default::default()
        };
        state.write_reg(0, 0x2000_0100);

        let result = execute_one(
            &mut state,
            &A64Inst::SubsImm {
                rd: 31,
                rn: 0,
                imm12: 0x28,
                shift: false,
                is_64: true,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(result, ExecResult::Continue);
        assert_eq!(state.sp, 0x8000_0000);
        assert!(!state.z_flag());
    }

    #[test]
    fn a64_store_xzr_uses_zero_not_sp() {
        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);

        let mut state = CpuState {
            sp: 0x1000100,
            ..Default::default()
        };

        execute_one(&mut state, &decode_a64(0xf90003ff).unwrap(), &mem).unwrap();

        assert_eq!(mem.read_u64(0x1000100).unwrap(), 0);
        assert_eq!(state.sp, 0x1000100);
    }

    #[test]
    fn a64_load_xzr_discards_value_and_preserves_sp() {
        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);
        mem.write_u64(0x1000100, 0xDEAD_BEEF_CAFE_BABE).unwrap();

        let mut state = CpuState {
            sp: 0x1000100,
            ..Default::default()
        };

        execute_one(&mut state, &decode_a64(0xf94003ff).unwrap(), &mem).unwrap();

        assert_eq!(state.sp, 0x1000100);
        assert_eq!(state.read_reg(31), 0x1000100);
    }

    #[test]
    fn a64_atomic_ldadd_64_updates_memory_and_returns_old_value() {
        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);
        mem.write_u64(0x1000100, 10).unwrap();

        let mut state = CpuState::default();
        state.write_reg(1, 5);
        state.write_reg(2, 0x1000100);

        execute_one(
            &mut state,
            &A64Inst::AtomicOp {
                op: 1,
                rs: 1,
                rt: 0,
                rn: 2,
                size: 8,
                aq: false,
                rl: false,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_reg(0), 10);
        assert_eq!(mem.read_u64(0x1000100).unwrap(), 15);
    }

    #[test]
    fn a64_stur_ldur_unscaled_negative_offset() {
        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);

        let mut state = CpuState::default();
        state.write_reg(8, 0x0123_4567_89AB_CDEF);
        state.write_reg(29, 0x1000180);

        execute_one(&mut state, &decode_a64(0xf81a83a8).unwrap(), &mem).unwrap();

        state.write_reg(10, 0);
        execute_one(&mut state, &decode_a64(0xf85a83aa).unwrap(), &mem).unwrap();

        assert_eq!(mem.read_u64(0x1000128).unwrap(), 0x0123_4567_89AB_CDEF);
        assert_eq!(state.read_reg(10), 0x0123_4567_89AB_CDEF);
        assert_eq!(state.read_reg(29), 0x1000180);
    }

    #[test]
    fn a64_mrs_tpidr_el0_reads_thread_pointer() {
        let mem = TestMemory::new();
        let mut state = CpuState {
            tpidr_el0: 0x7000_1234_5678,
            ..Default::default()
        };

        execute_one(
            &mut state,
            &A64Inst::Mrs {
                rt: 26,
                o0: 3,
                op1: 3,
                crn: 13,
                crm: 0,
                op2: 2,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_reg(26), 0x7000_1234_5678);
    }

    #[test]
    fn a64_ccmp_imm_compares_when_condition_passes() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_reg(5, 0);
        state.write_nzcv(crate::state::Z_FLAG);

        execute_one(
            &mut state,
            &A64Inst::CcmpImm {
                rn: 5,
                imm5: 0,
                nzcv: 0,
                cond: 0,
                sf: true,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(
            state.read_nzcv(),
            crate::state::Z_FLAG | crate::state::C_FLAG
        );
    }

    #[test]
    fn a64_ccmp_imm_uses_fallback_nzcv_when_condition_fails() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_reg(5, 0);
        state.write_nzcv(crate::state::Z_FLAG);

        execute_one(
            &mut state,
            &A64Inst::CcmpImm {
                rn: 5,
                imm5: 0,
                nzcv: 0b1010,
                cond: 1,
                sf: true,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(
            state.read_nzcv(),
            crate::state::N_FLAG | crate::state::C_FLAG
        );
    }

    #[test]
    fn a64_clz_counts_64bit_leading_zeroes() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_reg(6, 0x0000_1000_0000_0000);

        execute_one(
            &mut state,
            &A64Inst::Clz {
                rd: 12,
                rn: 6,
                sf: true,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_reg(12), 19);
    }

    #[test]
    fn a64_rev32_zero_extends_32bit_result() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_reg(1, 0xFFFF_FFFF_1122_3344);

        execute_one(
            &mut state,
            &A64Inst::Rev32 {
                rd: 0,
                rn: 1,
                sf: false,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_reg(0), 0x4433_2211);
    }

    #[test]
    fn a64_fmov_single_from_gp_moves_raw_bits_and_zeroes_upper_vector() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_reg(2, 0xFFFF_FFFF_3F80_0000);
        state.write_vreg128(8, 0xAAAA_AAAA_AAAA_AAAA, 0xBBBB_BBBB_BBBB_BBBB);

        execute_one(
            &mut state,
            &A64Inst::FmovFromGp {
                rd: 8,
                rn: 2,
                is_64: false,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_vreg128(8), (0x3F80_0000, 0));
    }

    #[test]
    fn a64_fmov_single_to_gp_zero_extends_raw_bits() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_vreg128(8, 0xFFFF_FFFF_3F80_0000, 0xBBBB_BBBB_BBBB_BBBB);

        execute_one(
            &mut state,
            &A64Inst::FmovToGp {
                rd: 2,
                rn: 8,
                is_64: false,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(state.read_reg(2), 0x3F80_0000);
    }

    #[test]
    fn a64_ldp_q_signed_offset_loads_two_vector_registers() {
        let mut mem = TestMemory::new();
        mem.map(0x1000000, 0x1000);
        let addr = 0x1000120;
        mem.write_u64(addr, 0x1111_2222_3333_4444).unwrap();
        mem.write_u64(addr + 8, 0x5555_6666_7777_8888).unwrap();
        mem.write_u64(addr + 16, 0x9999_AAAA_BBBB_CCCC).unwrap();
        mem.write_u64(addr + 24, 0xDDDD_EEEE_FFFF_0000).unwrap();

        let mut state = CpuState::default();
        state.write_reg(9, 0x1000100);

        execute_one(
            &mut state,
            &A64Inst::LdpFp {
                rt: 0,
                rt2: 1,
                rn: 9,
                simm7: 2,
                size: 16,
            },
            &mem,
        )
        .unwrap();

        assert_eq!(
            state.read_vreg128(0),
            (0x1111_2222_3333_4444, 0x5555_6666_7777_8888)
        );
        assert_eq!(
            state.read_vreg128(1),
            (0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0000)
        );
    }

    #[test]
    fn a64_scalar_fp_immediates_expand_to_llvm_reference_values() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();

        for (word, rd, value, is_64) in [
            (0x1e2e_3000, 0, 1.0625f64, false),
            (0x1e2e_5001, 1, 1.125f64, false),
            (0x1e20_1002, 2, 2.0f64, false),
            (0x1e2c_1003, 3, 0.5f64, false),
            (0x1e3e_3004, 4, -1.0625f64, false),
            (0x1e6e_3005, 5, 1.0625f64, true),
        ] {
            let instruction = decode_a64(word).unwrap();
            assert_eq!(
                execute_one(&mut state, &instruction, &mem).unwrap(),
                ExecResult::Continue
            );
            let actual = if is_64 {
                state.read_dreg(rd)
            } else {
                state.read_sreg(rd) as f64
            };
            assert_eq!(actual, value, "{word:#010x}");
        }
    }

    #[test]
    fn a64_scalar_fp_compare_sets_unordered_nzcv_and_signaling_ioc() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();
        state.write_vreg(1, 0x7fc0_0000);
        state.write_vreg(6, 1.0f32.to_bits() as u64);

        execute_one(&mut state, &decode_a64(0x1e26_2020).unwrap(), &mem).unwrap();
        assert_eq!(state.nzcv, crate::state::C_FLAG | crate::state::V_FLAG);
        assert_eq!(state.fpsr & 1, 0);

        execute_one(&mut state, &decode_a64(0x1e26_2030).unwrap(), &mem).unwrap();
        assert_eq!(state.nzcv, crate::state::C_FLAG | crate::state::V_FLAG);
        assert_eq!(state.fpsr & 1, 1);

        state.fpsr = 0;
        execute_one(&mut state, &decode_a64(0x1e20_2028).unwrap(), &mem).unwrap();
        assert_eq!(state.nzcv, crate::state::C_FLAG | crate::state::V_FLAG);
        assert_eq!(state.fpsr & 1, 0);

        execute_one(&mut state, &decode_a64(0x1e20_2038).unwrap(), &mem).unwrap();
        assert_eq!(state.nzcv, crate::state::C_FLAG | crate::state::V_FLAG);
        assert_eq!(state.fpsr & 1, 1);

        state.nzcv = crate::state::Z_FLAG;
        state.fpsr = 0;
        execute_one(&mut state, &decode_a64(0x1e26_1425).unwrap(), &mem).unwrap();
        assert_eq!(state.nzcv, 5 << 28);
        assert_eq!(state.fpsr & 1, 0);

        state.nzcv = 0;
        execute_one(&mut state, &decode_a64(0x1e26_1435).unwrap(), &mem).unwrap();
        assert_eq!(state.nzcv, crate::state::C_FLAG | crate::state::V_FLAG);
        assert_eq!(state.fpsr & 1, 1);
    }

    #[test]
    fn a64_scalar_fp_conversions_use_independent_integer_and_fp_widths() {
        let mem = TestMemory::new();
        let mut state = CpuState::default();

        state.write_reg(1, 0xffff_ffff_8000_0001);
        execute_one(&mut state, &decode_a64(0x9e22_0020).unwrap(), &mem).unwrap(); // scvtf s0, x1
        assert_eq!(state.read_sreg(0), -2_147_483_647.0f32);

        state.write_reg(3, 0xffff_ffff_8000_0000);
        execute_one(&mut state, &decode_a64(0x1e62_0062).unwrap(), &mem).unwrap(); // scvtf d2, w3
        assert_eq!(state.read_dreg(2), -2_147_483_648.0f64);

        state.write_sreg(5, -3.75);
        execute_one(&mut state, &decode_a64(0x9e38_00a4).unwrap(), &mem).unwrap(); // fcvtzs x4, s5
        assert_eq!(state.read_reg(4), (-3i64) as u64);

        state.write_dreg(7, 4.9);
        execute_one(&mut state, &decode_a64(0x1e78_00e6).unwrap(), &mem).unwrap(); // fcvtzs w6, d7
        assert_eq!(state.read_reg(6), 4);

        state.write_sreg(9, -2.5);
        execute_one(&mut state, &decode_a64(0x1e24_0128).unwrap(), &mem).unwrap(); // fcvtas w8, s9
        assert_eq!(state.read_reg(8), (-3i32) as u32 as u64);

        state.write_dreg(11, 4.5);
        execute_one(&mut state, &decode_a64(0x9e65_016a).unwrap(), &mem).unwrap(); // fcvtau x10, d11
        assert_eq!(state.read_reg(10), 5);

        state.write_sreg(27, 1.25);
        execute_one(&mut state, &decode_a64(0x1e22_c37a).unwrap(), &mem).unwrap(); // fcvt d26, s27
        assert_eq!(state.read_dreg(26), 1.25);

        state.write_dreg(29, -10.75);
        execute_one(&mut state, &decode_a64(0x1e62_43bc).unwrap(), &mem).unwrap(); // fcvt s28, d29
        assert_eq!(state.read_sreg(28), -10.75f32);
    }

    #[test]
    fn a64_fmaxnm_and_fminnm_decode_to_their_architectural_operations() {
        assert!(matches!(
            decode_a64(0x1e22_6820).unwrap(),
            A64Inst::Fmaxnm { .. }
        ));
        assert!(matches!(
            decode_a64(0x1e62_7820).unwrap(),
            A64Inst::Fminnm { .. }
        ));
    }

    #[test]
    fn a64_literal_loads_and_32bit_alu_width_semantics() {
        let mut state = CpuState::default();
        let mut mem = TestMemory::new();
        mem.map(0x1000, 0x1000);
        mem.write_u32(0x1020, 0xFFFF_FF80).unwrap();
        state.pc = 0x1000;

        // ldrsw x9, #0x20 (0x98000109)
        execute_one(&mut state, &decode_a64(0x9800_0109).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(9), (-128i64) as u64);

        // movn w0, #0 (0x12800000) must zero-extend 32-bit 0xFFFF_FFFF
        state.write_reg(0, 0xDEAD_BEEF_1234_5678);
        execute_one(&mut state, &decode_a64(0x1280_0000).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(0), 0xFFFF_FFFF);

        // rorv w0, w1, w2 (0x1AC22C20) must rotate 32-bit value, not 64-bit
        state.write_reg(1, 0xDEAD_BEEF_0000_0001);
        state.write_reg(2, 1);
        execute_one(&mut state, &decode_a64(0x1AC2_2C20).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(0), 0x8000_0000);

        // sdiv w0, w1, w2 (0x1AC20C20) with negative 32-bit dividend
        state.write_reg(1, 0x0000_0000_FFFF_FFF8); // -8i32
        state.write_reg(2, 2);
        execute_one(&mut state, &decode_a64(0x1AC2_0C20).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(0), (-4i32) as u32 as u64);

        // csinv w0, wzr, wzr, eq (0x5A9F03E0) with Z=0 -> 0xFFFF_FFFF (not u64::MAX)
        state.nzcv = 0;
        execute_one(&mut state, &decode_a64(0x5A9F_03E0).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(0), 0xFFFF_FFFF);

        // sbfiz x0, x1, #3, #8 (0x937D1C20): -1i8 << 3 = -8i64 (bits [10:8] must stay intact)
        state.write_reg(1, 0x80); // -128i8 -> -1024i64 = 0xFFFF_FFFF_FFFF_FC00
        execute_one(&mut state, &decode_a64(0x937D_1C20).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(0), (-1024i64) as u64);

        // adcs x11, x11, x13 (0xBA0D016B) with carry in
        state.write_reg(11, u64::MAX);
        state.write_reg(13, 0);
        state.nzcv = crate::state::C_FLAG;
        execute_one(&mut state, &decode_a64(0xBA0D_016B).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(11), 0);
        assert!(state.z_flag() && state.c_flag());

        // context_restore must clear local exclusive monitor
        state.exclusive.set(0x1000, 0);
        let snap = state.context_save();
        state.context_restore(&snap);
        assert!(!state.exclusive.is_valid());
    }

    #[test]
    fn a64_simd_movi_copy_shift_cmp_bsl_and_st2_ld2() {
        let mut state = CpuState::default();
        let mut mem = TestMemory::new();
        mem.map(0x2000, 0x1000);

        // movi d0, #0 (0x6F00E400) clears full 128-bit v0
        state.write_vreg128(0, 0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
        execute_one(&mut state, &decode_a64(0x6F00_E400).unwrap(), &mem).unwrap();
        assert_eq!(state.read_vreg128(0), (0, 0));

        // umov w5, v8.h[0] (0x0E023D05)
        state.write_vreg128(8, 0xDEAD_BEEF_1234_ABCD, 0);
        execute_one(&mut state, &decode_a64(0x0E02_3D05).unwrap(), &mem).unwrap();
        assert_eq!(state.read_reg(5), 0xABCD);

        // ushr v7.8b, v5.8b, #4 (0x2F0C04A7)
        state.write_vreg128(5, 0xF1E2_D3C4_B5A6_9788, 0xFFFF_FFFF_FFFF_FFFF);
        execute_one(&mut state, &decode_a64(0x2F0C_04A7).unwrap(), &mem).unwrap();
        assert_eq!(state.read_vreg128(7), (0x0F0E_0D0C_0B0A_0908, 0));

        // cmhi v17.8b, v5.8b, v1.8b (0x2E2134B1)
        state.write_vreg128(1, 0x9F9F_9F9F_9F9F_9F9F, 0);
        execute_one(&mut state, &decode_a64(0x2E21_34B1).unwrap(), &mem).unwrap();
        assert_eq!(state.read_vreg128(17), (0xFFFF_FFFF_FFFF_0000, 0));

        // bsl v6.8b, v18.8b, v16.8b (0x2E701E46): v6 is the selector mask
        state.write_vreg128(6, 0xFF00_FF00_00FF_00FF, 0xAAAA_AAAA_AAAA_AAAA);
        state.write_vreg128(18, 0x1111_1111_1111_1111, 0);
        state.write_vreg128(16, 0x2222_2222_2222_2222, 0);
        execute_one(&mut state, &decode_a64(0x2E70_1E46).unwrap(), &mem).unwrap();
        assert_eq!(state.read_vreg128(6), (0x1122_1122_2211_2211, 0));

        // st2 {v5.8b-v6.8b}, [x9] (0x0C008125) interleaves bytes of v5 and v6
        state.write_reg(9, 0x2000);
        state.write_vreg128(5, 0x0706_0504_0302_0100, 0);
        state.write_vreg128(6, 0x1716_1514_1312_1110, 0);
        execute_one(&mut state, &decode_a64(0x0C00_8125).unwrap(), &mem).unwrap();
        assert_eq!(mem.read_u64(0x2000).unwrap(), 0x1303_1202_1101_1000);
        assert_eq!(mem.read_u64(0x2008).unwrap(), 0x1707_1606_1505_1404);

        // shll2 v4.4s, v6.8h, #16 (0x6E6138C4)
        state.write_vreg128(6, 0, 0x0004_0003_0002_0001);
        execute_one(&mut state, &decode_a64(0x6E61_38C4).unwrap(), &mem).unwrap();
        assert_eq!(
            state.read_vreg128(4),
            (0x0002_0000_0001_0000, 0x0004_0000_0003_0000)
        );

        // scvtf d0, d0 (0x5E61D800) and fabd d0, d0, d8 (0x7EE8D400)
        state.write_vreg128(0, (-12i64) as u64, 0);
        execute_one(&mut state, &decode_a64(0x5E61_D800).unwrap(), &mem).unwrap();
        assert_eq!(state.read_dreg(0), -12.0f64);
        state.write_dreg(8, 5.5f64);
        execute_one(&mut state, &decode_a64(0x7EE8_D400).unwrap(), &mem).unwrap();
        assert_eq!(state.read_dreg(0), 17.5f64);
    }

    #[test]
    fn test_a64_svc() {
        let mut state = CpuState::default();
        let mem = TestMemory::new();

        let result = execute_one(&mut state, &A64Inst::Svc { imm16: 0x123 }, &mem).unwrap();
        assert_eq!(result, ExecResult::Svc(0x123));
    }
}
