use super::*;

const BASE: u64 = 0x1_0000;

#[test]
fn scalar_a64_fp_operations_run_natively_with_architectural_lane_commit() {
    let code = [
        0x9e67_0000, // fmov d0, x0
        0x9e67_0021, // fmov d1, x1
        0x1e61_2802, // fadd d2, d0, d1
        0x9e66_0042, // fmov x2, d2
        0x1e27_0063, // fmov s3, w3
        0x1e27_0084, // fmov s4, w4
        0x1e24_3865, // fsub s5, s3, s4
        0x1e26_00a5, // fmov w5, s5
        0x1e24_08a6, // fmul s6, s5, s4
        0x1e24_18c7, // fdiv s7, s6, s4
        0x1e26_00c6, // fmov w6, s6
        0x1e26_00e7, // fmov w7, s7
        0x1e60_4128, // fmov d8, d9
        0x9e66_0108, // fmov x8, d8
    ];
    for instruction in code {
        assert!(crate::decoder::decode_a64(instruction).is_ok());
    }
    let mem = FastTestMemory::new(BASE, 1, true);
    mem.write_words(BASE, &code);
    let mut state = CpuState::default();
    state.pc = BASE;
    state.regs[0] = 7.5f64.to_bits();
    state.regs[1] = 2.5f64.to_bits();
    state.regs[3] = 3.5f32.to_bits() as u64;
    state.regs[4] = 2.0f32.to_bits() as u64;
    state.vregs[2][1] = 0xdead_beef_cafe_babe;
    state.vregs[5][0] = 0xfeed_face_1234_5678;
    state.vregs[9] = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];

    let mut expected = state.clone();
    let reference_mem = FastTestMemory::new(BASE, 1, false);
    reference_mem.write_words(BASE, &code);
    let result = interp::run(
        &mut expected,
        &reference_mem,
        GuestArch::AArch64,
        BASE,
        BASE + (code.len() as u64) * 4,
    );
    assert_eq!(result, ExecResult::Continue);

    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let (exit, ran) = engine.run(
        &mut state,
        &mem,
        GuestArch::AArch64,
        BASE + (code.len() as u64) * 4,
        0,
    );
    assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
    assert_eq!(ran, code.len());
    assert_eq!(state.regs, expected.regs);
    assert_eq!(state.pc, expected.pc);
    assert_eq!(state.vregs, expected.vregs);
    assert_eq!(state.regs[2], 10.0f64.to_bits());
    assert_eq!(state.regs[5], 1.5f32.to_bits() as u64);
    assert_eq!(state.regs[6], 3.0f32.to_bits() as u64);
    assert_eq!(state.regs[7], 1.5f32.to_bits() as u64);
    assert_eq!(state.regs[8], 0x0123_4567_89ab_cdef);
    assert_eq!(state.vregs[2][1], 0xdead_beef_cafe_babe);
    assert_eq!(state.vregs[5][0], 0xfeed_face_3fc0_0000);
    assert_eq!(state.vregs[3], [3.5f32.to_bits() as u64, 0]);

    let stats = engine.stats();
    if stats.jit.native_enabled {
        assert_eq!(stats.native_instructions, code.len() as u64);
        assert_eq!(stats.helper_instructions, 0);
    }
}

#[test]
fn scalar_a64_fp_unary_operations_run_natively_with_lane_preservation() {
    let code = [
        0x1e20_c020, // fabs s0, s1
        0x1e21_4062, // fneg s2, s3
        0x1e21_c0a4, // fsqrt s4, s5
        0x1e60_c0e6, // fabs d6, d7
        0x1e61_4128, // fneg d8, d9
        0x1e61_c16a, // fsqrt d10, d11
    ];
    for instruction in code {
        assert!(crate::decoder::decode_a64(instruction).is_ok());
    }

    let mem = FastTestMemory::new(BASE, 1, true);
    mem.write_words(BASE, &code);
    let mut state = CpuState::default();
    state.pc = BASE;
    state.vregs[0][1] = 0x1111_2222_3333_4444;
    state.vregs[1][0] = (-3.5f32).to_bits() as u64 | (0xaaaa_aaaau64 << 32);
    state.vregs[2][1] = 0x5555_6666_7777_8888;
    state.vregs[3][0] = 1.25f32.to_bits() as u64 | (0xbbbb_bbbbu64 << 32);
    state.vregs[4][1] = 0x9999_aaaa_bbbb_cccc;
    state.vregs[5][0] = 9.0f32.to_bits() as u64 | (0xcccc_ccccu64 << 32);
    state.vregs[6][1] = 0xdddd_eeee_ffff_0000;
    state.vregs[7][0] = (-7.5f64).to_bits();
    state.vregs[8][1] = 0x0123_4567_89ab_cdef;
    state.vregs[9][0] = 2.25f64.to_bits();
    state.vregs[10][1] = 0xfedc_ba98_7654_3210;
    state.vregs[11][0] = 16.0f64.to_bits();

    let mut expected = state.clone();
    let reference_mem = FastTestMemory::new(BASE, 1, false);
    reference_mem.write_words(BASE, &code);
    let result = interp::run(
        &mut expected,
        &reference_mem,
        GuestArch::AArch64,
        BASE,
        BASE + (code.len() as u64) * 4,
    );
    assert_eq!(result, ExecResult::Continue);

    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let (exit, ran) = engine.run(
        &mut state,
        &mem,
        GuestArch::AArch64,
        BASE + (code.len() as u64) * 4,
        0,
    );
    assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
    assert_eq!(ran, code.len());
    assert_eq!(state.regs, expected.regs);
    assert_eq!(state.pc, expected.pc);
    assert_eq!(state.vregs, expected.vregs);
    assert_eq!(state.vregs[0][0], 3.5f32.to_bits() as u64);
    assert_eq!(state.vregs[2][0], (-1.25f32).to_bits() as u64);
    assert_eq!(state.vregs[4][0], 3.0f32.to_bits() as u64);
    assert_eq!(state.vregs[6][0], 7.5f64.to_bits());
    assert_eq!(state.vregs[8][0], (-2.25f64).to_bits());
    assert_eq!(state.vregs[10][0], 4.0f64.to_bits());

    let stats = engine.stats();
    if stats.jit.native_enabled {
        assert_eq!(stats.native_instructions, code.len() as u64);
        assert_eq!(stats.helper_instructions, 0);
    }
}
