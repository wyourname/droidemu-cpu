use super::*;

const BASE: u64 = 0x1_0000;

#[test]
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
fn native_counters_exclude_interpreter_helpers_and_faulting_operations() {
    let mem = FastTestMemory::new(BASE, 1, false);
    // CRC32B uses the grouped helper, ADD is native, and the last load faults.
    mem.write_words(BASE, &[0x1ac2_4020, 0x9100_0400, 0xf940_00a4]);
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[1] = 0;
    state.regs[2] = 1;
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 3);
    assert!(matches!(exit, RunExit::Fault { pc, .. } if pc == BASE + 8));
    assert_eq!(ran, 2);
    assert_eq!(state.regs[0], 0xf26b_8304);

    // Fault in the helper itself. The reset must preserve lifetime counters.
    state.pc = BASE + 12;
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 1);
    assert!(matches!(exit, RunExit::Fault { pc, .. } if pc == BASE + 12));
    assert_eq!(ran, 0);
    let stats = engine.stats();
    assert_eq!(stats.jit_entries, 2);
    assert_eq!(stats.executed_instructions, 2);
    assert_eq!(stats.native_instructions, 1);
    assert_eq!(stats.helper_instructions, 1);
}

#[test]
fn native_back_edges_observe_every_budget_boundary_and_materialize_flags() {
    // Independent encodings of add, subs, bne. Thumb ADD also sets flags.
    for (arch, thumb, code) in [
        (
            GuestArch::AArch64,
            false,
            &[0x8b01_0000, 0xf100_0421, 0x54ff_ffc1][..],
        ),
        (
            GuestArch::AArch32,
            false,
            &[0xe080_0001, 0xe251_1001, 0x1aff_fffc][..],
        ),
        (GuestArch::AArch32, true, &[0x3901_1840, 0x0000_d1fc][..]),
    ] {
        let mem = FastTestMemory::new(BASE, 1, false);
        mem.write_words(BASE, code);
        let until = BASE + if thumb { 6 } else { 12 };
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        for limit in [1, 2, 3, 4, 63, 64, 65, 66, 67, 127, 128, 129, 149, 150, 151] {
            let mut state = CpuState {
                pc: BASE,
                thumb_mode: thumb,
                ..Default::default()
            };
            state.regs[0] = 0xffff_fffe;
            state.regs[1] = 50;
            let mut reference = state.clone();
            for _ in 0..limit.min(150) {
                interp::step(&mut reference, &mem, arch).unwrap();
            }
            let before = engine.stats().jit_entries;
            let (exit, ran) = engine.run(&mut state, &mem, arch, until, limit);
            assert_eq!(ran, limit.min(150));
            if limit >= 150 {
                assert!(matches!(exit, RunExit::ReachedUntil));
                assert_eq!(state.nzcv, 0x6000_0000);
            } else {
                assert!(matches!(exit, RunExit::BudgetExhausted));
            }
            assert_cpu_eq(&state, &reference, "native arithmetic budget");
            assert_eq!(state.thumb_mode, thumb);
            if cfg!(all(
                feature = "jit",
                target_arch = "x86_64",
                any(unix, windows)
            )) && limit >= 3
            {
                assert!(
                    engine.stats().jit_entries > before,
                    "{arch:?} thumb={thumb} limit={limit}"
                );
            }
        }
    }
}

#[test]
fn indirect_call_reads_the_old_link_register_before_writing_the_return_pc() {
    let mut state = CpuState::default();
    state.regs[30] = BASE + 8;
    let (result, _) = run_differential(
        &[0xd63f_03c0, 0xd280_0020], // blr x30; mov x0,#1 (skipped)
        &state,
        &[],
        BASE + 8,
    );
    assert_eq!(result.regs[30], BASE + 4);
    assert_eq!(result.regs[0], 0);
}

#[test]
fn forward_conditional_branches_preserve_aliased_operands_and_nzcv() {
    let mem = FastTestMemory::new(BASE, 1, false);
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    for cond in 0..14 {
        // subs w1,w0,w1; b.cond +8. The destination aliases the second input.
        mem.write_words(BASE, &[0x6b01_0001, 0x5400_0040 | cond]);
        for (lhs, rhs, expected, flags) in [
            (0, 1, 0xffff_ffff, 0x8000_0000),
            (5, 5, 0, 0x6000_0000),
            (0x8000_0000, 1, 0x7fff_ffff, 0x3000_0000),
            (0x7fff_ffff, 0xffff_ffff, 0x8000_0000, 0x9000_0000),
        ] {
            let mut state = CpuState {
                pc: BASE,
                ..Default::default()
            };
            state.regs[0] = lhs;
            state.regs[1] = rhs;
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 2);
            assert!(matches!(exit, RunExit::BudgetExhausted));
            assert_eq!((ran, state.regs[1], state.nzcv), (2, expected, flags));
            let taken = state.eval_cond(crate::state::Condition::from_bits(cond as u8));
            assert_eq!(state.pc, BASE + if taken { 12 } else { 8 }, "cond={cond}");
        }
    }
}
