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
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[0] = 7.5f64.to_bits();
    state.regs[1] = 2.5f64.to_bits();
    state.regs[3] = 3.5f32.to_bits() as u64;
    state.regs[4] = 2.0f32.to_bits() as u64;
    state.vregs[2][1] = 0xdead_beef_cafe_babe;
    state.vregs[5][0] = 0xfeed_face_1234_5678;
    state.vregs[5][1] = u64::MAX;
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
    assert_eq!(state.vregs[2], [10.0f64.to_bits(), 0]);
    assert_eq!(state.vregs[5], [1.5f32.to_bits() as u64, 0]);
    assert_eq!(state.vregs[8], [0x0123_4567_89ab_cdef, 0]);
    assert_eq!(state.vregs[3], [3.5f32.to_bits() as u64, 0]);

    let stats = engine.stats();
    if stats.jit.native_enabled {
        assert_eq!(stats.native_instructions, code.len() as u64);
        assert_eq!(stats.helper_instructions, 0);
    }
}

#[test]
fn scalar_a64_fp_unary_operations_run_natively_with_architectural_lane_commit() {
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
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    for reg in [0, 2, 4] {
        state.vregs[reg][0] = u64::MAX;
    }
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
    assert_eq!(state.vregs[0], [3.5f32.to_bits() as u64, 0]);
    assert_eq!(state.vregs[2], [(-1.25f32).to_bits() as u64, 0]);
    assert_eq!(state.vregs[4], [3.0f32.to_bits() as u64, 0]);
    assert_eq!(state.vregs[6], [7.5f64.to_bits(), 0]);
    assert_eq!(state.vregs[8], [(-2.25f64).to_bits(), 0]);
    assert_eq!(state.vregs[10], [4.0f64.to_bits(), 0]);

    let stats = engine.stats();
    if stats.jit.native_enabled {
        assert_eq!(stats.native_instructions, code.len() as u64);
        assert_eq!(stats.helper_instructions, 0);
    }
}

fn assert_a64_jit_parity(code: &[u32], init: CpuState, helpers: u64) {
    for &instruction in code {
        let decoded = crate::decoder::decode_a64(instruction).unwrap();
        assert!(
            !matches!(decoded, crate::decoder::A64Inst::Unimplemented(_)),
            "unimplemented encoding {instruction:#010x}"
        );
    }
    let end = BASE + (code.len() as u64) * 4;
    let mut expected = init.clone();
    expected.pc = BASE;
    let ref_mem = FastTestMemory::new(BASE, 1, false);
    ref_mem.write_words(BASE, code);
    let result = interp::run(&mut expected, &ref_mem, GuestArch::AArch64, BASE, end);
    assert_eq!(result, ExecResult::Continue);

    let mut actual = init;
    actual.pc = BASE;
    let jit_mem = FastTestMemory::new(BASE, 1, true);
    jit_mem.write_words(BASE, code);
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let (exit, ran) = engine.run(&mut actual, &jit_mem, GuestArch::AArch64, end, 0);
    assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
    assert_eq!(ran, code.len());
    assert_eq!(actual.regs, expected.regs);
    assert_eq!(actual.vregs, expected.vregs);
    assert_eq!(actual.nzcv, expected.nzcv);
    assert_eq!(actual.fpsr, expected.fpsr);
    assert_eq!(actual.pc, expected.pc);

    let stats = engine.stats();
    if stats.jit.native_enabled {
        assert!(stats.jit_entries > 0);
        assert_eq!(stats.native_instructions, code.len() as u64 - helpers);
        assert_eq!(stats.helper_instructions, helpers);
    }
}

#[test]
fn scalar_a64_bitops_and_fp_conversions_match_interpreter_through_jit() {
    // RBIT, REV16, CLS (32/64)
    let bitops = [
        0xdac0_0020, // rbit x0, x1
        0x5ac0_0042, // rbit w2, w2
        0xdac0_0463, // rev16 x3, x3
        0x5ac0_0484, // rev16 w4, w4
        0xdac0_14a5, // cls x5, x5
        0xdac0_14c6, // cls x6, x6
        0x5ac0_14e7, // cls w7, w7
        0x5ac0_1508, // cls w8, w8
    ];
    let mut state = CpuState::default();
    state.regs[1] = 0x8000_0001_00f0_55aa;
    state.regs[2] = 0xdead_beef_8000_0003;
    state.regs[3] = 0x0123_4567_89ab_cdef;
    state.regs[4] = 0x1122_3344_aabb_ccdd;
    state.regs[5] = 0; // cls = 63
    state.regs[6] = u64::MAX; // cls = 63
    state.regs[7] = 0x8000_0000; // cls32 = 0
    state.regs[8] = 0x00ff_ffff; // cls32 = 7
    assert_a64_jit_parity(&bitops, state, 0);

    // FMOV imm, FCVT, FCMP/FCMPE/FCMP #0, FCSEL. Fused ops are tested below.
    let fp_misc = [
        0x1e60_1000, // fmov d0, #2.0
        0x1e20_9001, // fmov s1, #2.25
        0x1e62_4005, // fcvt s5, d0
        0x1e22_c026, // fcvt d6, s1
        0x1e61_2000, // fcmp d0, d1
        0x1e61_0c07, // fcsel d7, d0, d1, eq
        0x1e61_1c08, // fcsel d8, d0, d1, ne
        0x1e60_2008, // fcmp d0, #0.0
        0x1e69_2010, // fcmpe d0, d9 (d9 = NaN -> unordered + IOC)
    ];
    let mut fp_state = CpuState::default();
    fp_state.vregs[1][0] = 3.5f64.to_bits();
    fp_state.vregs[3][0] = 1.25f64.to_bits();
    fp_state.vregs[9][0] = f64::NAN.to_bits();
    assert_a64_jit_parity(&fp_misc, fp_state, 2);

    // SCVTF / UCVTF / FCVTZS / FCVTZU across normal, negative, NaN, Inf, >= 2^63, >= 2^64
    let convs = [
        0x9e62_0020, // scvtf d0, x1
        0x1e22_0041, // scvtf s1, w2
        0x9e63_0062, // ucvtf d2, x3 (x3 >= 2^63)
        0x9e23_0063, // ucvtf s3, x3 (x3 >= 2^63)
        0x1e63_0084, // ucvtf d4, w4
        0x9e78_00a5, // fcvtzs x5, d5
        0x1e78_00c6, // fcvtzs w6, d6
        0x9e38_00e7, // fcvtzs x7, s7
        0x1e38_0108, // fcvtzs w8, s8
        0x9e79_0129, // fcvtzu x9, d9
        0x1e79_014a, // fcvtzu w10, d10
        0x9e39_016b, // fcvtzu x11, s11
        0x1e39_018c, // fcvtzu w12, s12
    ];
    let edge_f64s = [
        0.0f64,
        -0.0,
        -0.5,
        -1.5,
        42.9,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -2_147_483_648.0,
        2_147_483_648.0,
        4_294_967_295.0,
        4_294_967_296.0,
        9_223_372_036_854_775_808.0,
        18_446_744_073_709_551_616.0,
    ];
    for val in edge_f64s {
        let mut s = CpuState::default();
        s.regs[1] = (-123456789i64) as u64;
        s.regs[2] = (-42i32) as u32 as u64;
        s.regs[3] = 0xffff_ffff_ffff_fd01u64;
        s.regs[4] = 0xffff_fffeu64;
        for idx in [5, 6, 9, 10] {
            s.vregs[idx][0] = val.to_bits();
        }
        for idx in [7, 8, 11, 12] {
            s.vregs[idx][0] = (val as f32).to_bits() as u64;
        }
        // Only W32 -> D64 is always exact and can avoid the semantic helper.
        assert_a64_jit_parity(&convs, s, 12);
    }
}

#[test]
fn neon_a64_simd_operations_match_interpreter_natively() {
    let code = [
        // MOVI / MVNI / ORR imm / BIC imm / FMOV imm
        0x4f00_e440, // movi v0.16b, #0x02
        0x6f00_0461, // mvni v1.4s, #0x03
        0x4f00_1420, // orr v0.4s, #0x01
        0x6f00_1421, // bic v1.4s, #0x01
        0x4f00_f402, // fmov v2.4s, #2.0
        // Bitwise: ORR (MOV), ORR, EOR (zero), EOR, AND, BIC, ORN, NOT, BSL, BIT, BIF
        0x4ea0_1c03, // mov v3.16b, v0.16b
        0x4ea1_1c04, // orr v4.16b, v0.16b, v1.16b
        0x6e23_1c65, // eor v5.16b, v3.16b, v3.16b
        0x6e21_1c06, // eor v6.16b, v0.16b, v1.16b
        0x4e21_1c07, // and v7.16b, v0.16b, v1.16b
        0x4e61_1c08, // bic v8.16b, v0.16b, v1.16b
        0x4ee1_1c09, // orn v9.16b, v0.16b, v1.16b
        0x6e20_580a, // not v10.16b, v0.16b
        0x6e61_1c0b, // bsl v11.16b, v0.16b, v1.16b
        0x6ea1_1c0c, // bit v12.16b, v0.16b, v1.16b
        0x6ee1_1c0d, // bif v13.16b, v0.16b, v1.16b
        // 64-bit q=0 bitwise (must zero upper 64 bits)
        0x0ea1_1c0e, // orr v14.8b, v0.8b, v1.8b
        0x2e21_1c0f, // eor v15.8b, v0.8b, v1.8b
        // Add / Sub / Cmeq / Cmgt
        0x4e21_8410, // add v16.16b, v0.16b, v1.16b
        0x6ea1_8411, // sub v17.4s, v0.4s, v1.4s
        0x6ee1_8412, // sub v18.2d, v0.2d, v1.2d
        0x6ea1_8c13, // cmeq v19.4s, v0.4s, v1.4s
        0x4e21_3414, // cmgt v20.16b, v0.16b, v1.16b
        // Element moves: UMOV, SMOV, INS, INS elem, DUP, DUP elem (vec + scalar)
        0x0e01_3c00, // umov w0, v0.b[0]
        0x4e08_3c01, // umov x1, v0.d[0]
        0x4e03_2c22, // smov x2, v1.b[1]
        0x4e04_1c63, // ins v3.s[0], w3
        0x6e0c_0424, // ins v4.s[1], v1.s[0]
        0x4e01_0c85, // dup v5.16b, w4
        0x4e04_0426, // dup v6.4s, v1.s[0]
        0x5e08_0427, // dup d7, v1.d[0]
        // Permutes: EXT, ZIP1/ZIP2, UZP1/UZP2, REV16/REV32/REV64
        0x6e01_3808, // ext v8.16b, v0.16b, v1.16b, #7
        0x2e01_1809, // ext v9.8b, v0.8b, v1.8b, #3
        0x4e01_380a, // zip1 v10.16b, v0.16b, v1.16b
        0x4e01_780b, // zip2 v11.16b, v0.16b, v1.16b
        0x0e41_380c, // zip1 v12.4h, v0.4h, v1.4h
        0x0e41_780d, // zip2 v13.4h, v0.4h, v1.4h
        0x4e01_180e, // uzp1 v14.16b, v0.16b, v1.16b
        0x4e01_580f, // uzp2 v15.16b, v0.16b, v1.16b
        0x4e41_1810, // uzp1 v16.8h, v0.8h, v1.8h
        0x4e41_5811, // uzp2 v17.8h, v0.8h, v1.8h
        0x4e81_1812, // uzp1 v18.4s, v0.4s, v1.4s
        0x4e81_5813, // uzp2 v19.4s, v0.4s, v1.4s
        0x0e81_1814, // uzp1 v20.2s, v0.2s, v1.2s
        0x4e20_0815, // rev64 v21.16b, v0.16b
        0x6e20_0816, // rev32 v22.16b, v0.16b
        0x4e20_1817, // rev16 v23.16b, v0.16b
        // Shifts: SHL imm, USHR imm, SSHR imm, USHLL, SSHLL
        0x4f0b_5418, // shl v24.16b, v0.16b, #3
        0x6f15_0439, // ushr v25.8h, v1.8h, #11
        0x4f30_043a, // sshr v26.4s, v1.4s, #16
        0x2f0a_a41b, // ushll v27.8h, v0.8b, #2
        0x4f12_a43c, // sshll2 v28.4s, v1.8h, #2
    ];

    let mut state = CpuState::default();
    state.regs[3] = 0x1234_5678;
    state.regs[4] = 0xab;
    for (i, slot) in state.vregs.iter_mut().enumerate() {
        *slot = [
            0x0123_4567_89ab_cdefu64.wrapping_add((i as u64).wrapping_mul(0x1111_2222_3333_4444)),
            0xfedc_ba98_7654_3210u64.wrapping_sub((i as u64).wrapping_mul(0x0102_0304_0506_0708)),
        ];
    }
    assert_a64_jit_parity(&code, state, 0);
}

fn assert_a64_vreg_result(opcode: u32, initial: &CpuState, expected: [u64; 2], helper: bool) {
    let mut expected_state = initial.clone();
    expected_state.vregs[(opcode & 31) as usize] = expected;
    assert_a64_fp_execution(opcode, initial, &expected_state, helper);
}

fn assert_a64_fp_execution(opcode: u32, initial: &CpuState, expected: &CpuState, helper: bool) {
    // A terminating branch keeps `until` out of the block interior, so the JIT
    // case executes compiled code rather than the bounded interpreter path.
    let code = [opcode, 0x1400_0001];
    for enable_jit in [false, true] {
        let mem = FastTestMemory::new(BASE, 1, enable_jit);
        mem.write_words(BASE, &code);
        let mut state = initial.clone();
        state.pc = BASE;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, BASE + 8, 0);
        assert!(
            matches!(exit, RunExit::ReachedUntil),
            "{opcode:#010x}: {exit:?}"
        );
        assert_eq!(ran, code.len());
        assert_eq!(
            state.regs, expected.regs,
            "GPR opcode={opcode:#010x}, jit={enable_jit}"
        );
        assert_eq!(
            state.vregs, expected.vregs,
            "V opcode={opcode:#010x}, jit={enable_jit}"
        );
        assert_eq!(
            state.fpsr, expected.fpsr,
            "FPSR opcode={opcode:#010x}, jit={enable_jit}"
        );
        assert_eq!(state.fpcr, expected.fpcr);
        assert_eq!(state.nzcv, expected.nzcv);
        assert_eq!(state.sp, expected.sp);
        assert_eq!(state.pc, BASE + 8);
        let stats = engine.stats();
        if enable_jit && stats.jit.native_enabled {
            assert!(stats.jit_entries > 0);
            assert_eq!(stats.helper_instructions, u64::from(helper));
            assert_eq!(stats.native_instructions, 2 - u64::from(helper));
        }
    }
}

#[test]
fn scalar_a64_fp_commits_clear_high_lanes_across_instruction_classes() {
    let single = 3.5f32.to_bits() as u64 | 0xfeed_face_0000_0000;
    let double = 3.5f64.to_bits();
    let cases = [
        (0x1e20_1000, 0, 2.0f32.to_bits() as u64, false), // fmov s0, #2.0
        (0x1e60_1000, 0, 2.0f64.to_bits(), false),        // fmov d0, #2.0
        (0x1e20_4020, single, 3.5f32.to_bits() as u64, false), // fmov s0, s1
        (0x1e60_4020, double, 3.5f64.to_bits(), false),   // fmov d0, d1
        (0x1e62_4020, double, 3.5f32.to_bits() as u64, true), // fcvt s0, d1
        (0x1e22_c020, single, 3.5f64.to_bits(), true),    // fcvt d0, s1
        (0x9e22_0020, 0, 7.0f32.to_bits() as u64, true),  // scvtf s0, x1
        (0x1e63_0020, 0, 7.0f64.to_bits(), false),        // ucvtf d0, w1
        (0x1e24_4020, single, 4.0f32.to_bits() as u64, true), // frintn s0, s1
    ];
    for (opcode, source, result, helper) in cases {
        let mut state = CpuState::default();
        state.regs[1] = 7;
        state.vregs[0] = [u64::MAX; 2];
        state.vregs[1] = [source, u64::MAX];
        assert_a64_vreg_result(opcode, &state, [result, 0], helper);
    }
}

#[test]
fn scalar_a64_fused_ops_use_architectural_signs_and_single_rounding() {
    for is_64 in [false, true] {
        let ftype = if is_64 { 1 << 22 } else { 0 };
        let epsilon = 2.0f64.powi(if is_64 { -27 } else { -13 });
        let residual = 2.0f64.powi(if is_64 { -54 } else { -26 });
        // (1 + epsilon) * (1 - epsilon) rounds to 1 in both formats before
        // addition, but a fused operation must retain the signed residual.
        for (opcode, simple_result, addend, sign) in [
            (0x1f02_0c20, 16.0, -1.0, -1.0), // fmadd v0, v1, v2, v3
            (0x1f02_8c20, 4.0, 1.0, 1.0),    // fmsub
            (0x1f22_0c20, -16.0, -1.0, 1.0), // fnmadd
            (0x1f22_8c20, -4.0, 1.0, -1.0),  // fnmsub
        ] {
            for (n, m, a, result) in [
                (2.0, 3.0, 10.0, simple_result),
                (1.0 + epsilon, 1.0 - epsilon, addend, sign * residual),
            ] {
                let mut state = CpuState::default();
                state.vregs[0] = [u64::MAX; 2];
                let result_bits = if is_64 {
                    state.write_dreg(1, n);
                    state.write_dreg(2, m);
                    state.write_dreg(3, a);
                    result.to_bits()
                } else {
                    state.write_sreg(1, n as f32);
                    state.write_sreg(2, m as f32);
                    state.write_sreg(3, a as f32);
                    (result as f32).to_bits() as u64
                };
                assert_a64_vreg_result(opcode | ftype, &state, [result_bits, 0], true);
            }
        }
    }
}

#[test]
fn scalar_a64_saturating_shifts_touch_only_one_lane() {
    for (opcode, source) in [
        (0x5f09_7420, 0x0101),                // sqshl b0, b1, #1
        (0x7f09_7420, 0x0101),                // uqshl b0, b1, #1
        (0x7f09_6420, 0x0101),                // sqshlu b0, b1, #1
        (0x5f11_7420, 0x0001_0001),           // sqshl h0, h1, #1
        (0x7f11_7420, 0x0001_0001),           // uqshl h0, h1, #1
        (0x7f11_6420, 0x0001_0001),           // sqshlu h0, h1, #1
        (0x5f21_7420, 0x0000_0001_0000_0001), // sqshl s0, s1, #1
        (0x7f21_7420, 0x0000_0001_0000_0001), // uqshl s0, s1, #1
        (0x7f21_6420, 0x0000_0001_0000_0001), // sqshlu s0, s1, #1
    ] {
        let mut state = CpuState::default();
        state.vregs[0] = [u64::MAX; 2];
        state.vregs[1] = [source, source];
        assert_a64_vreg_result(opcode, &state, [2, 0], true);

        // The same operations must still process all vector lanes for Q=0/1.
        let vector_opcode = opcode & !0x5000_0000;
        assert_a64_vreg_result(vector_opcode, &state, [source << 1, 0], true);
        assert_a64_vreg_result(
            vector_opcode | 0x4000_0000,
            &state,
            [source << 1, source << 1],
            true,
        );
    }
}

#[test]
fn a32_vfp_scalar_writes_preserve_other_lanes() {
    let mem = FastTestMemory::new(BASE, 1, false);
    for is_64 in [false, true] {
        let mut state = CpuState::default();
        state.vregs[0] = [0xfeed_face_1234_5678, 0xdead_beef_cafe_babe];
        let expected = if is_64 {
            state.write_dreg(1, 2.0);
            state.write_dreg(2, 3.5);
            5.5f64.to_bits()
        } else {
            state.write_sreg(1, 2.0);
            state.write_sreg(2, 3.5);
            0xfeed_face_0000_0000 | 5.5f32.to_bits() as u64
        };
        let instruction = crate::decoder::A32Inst::VfpAdd {
            dd: 0,
            dn: 1,
            dm: 2,
            is_64,
        };
        let result = interp::execute_one_a32(&mut state, &instruction, &mem, BASE).unwrap();
        assert_eq!(result, ExecResult::Continue);
        assert_eq!(state.vregs[0], [expected, 0xdead_beef_cafe_babe]);
    }
}

fn fp_test_state(fpcr: u32) -> CpuState {
    let mut state = CpuState {
        fpcr,
        fpsr: (1 << 27) | (1 << 1), // Existing QC/DZC must survive every operation.
        nzcv: 0xa000_0000,
        ..Default::default()
    };
    state.regs.fill(0xfeed_face_dead_beef);
    state
        .vregs
        .fill([0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]);
    state
}

fn fp_test_bits(value: f64, is_64: bool) -> u64 {
    if is_64 {
        value.to_bits()
    } else {
        (value as f32).to_bits() as u64
    }
}

#[test]
fn a64_fcvt_integer_modes_cover_single_double_and_w_x_destinations() {
    // The expected integers are architectural constants, not another backend's
    // output. The FPCR mode deliberately disagrees with each instruction mode.
    for (mode, selector) in [0u32, 4, 8, 16, 24].into_iter().enumerate() {
        for fp_is_64 in [false, true] {
            for int_is_64 in [false, true] {
                for unsigned in [false, true] {
                    let opcode = 0x1e20_0020
                        | (u32::from(int_is_64) << 31)
                        | (u32::from(fp_is_64) << 22)
                        | ((selector + u32::from(unsigned)) << 16);
                    for (input, rounded) in [
                        (2.5, [2i64, 3, 3, 2, 2]),
                        (-2.5, [-2, -3, -2, -3, -2]),
                        (1.5, [2, 2, 2, 1, 1]),
                        (-0.25, [0, 0, 0, -1, 0]),
                        (-0.5, [0, -1, 0, -1, 0]),
                    ] {
                        let mut state = fp_test_state((((mode + 1) & 3) as u32) << 22);
                        state.vregs[1][0] = fp_test_bits(input, fp_is_64);
                        let mut expected = state.clone();
                        let invalid = unsigned && rounded[mode] < 0;
                        expected.regs[0] = if invalid {
                            0
                        } else if int_is_64 {
                            rounded[mode] as u64
                        } else {
                            rounded[mode] as u32 as u64
                        };
                        expected.fpsr |= if invalid { 0x01 } else { 0x10 };
                        assert_a64_fp_execution(opcode, &state, &expected, true);
                    }
                }
            }
        }
    }

    let mut state = fp_test_state(3 << 22);
    state.vregs[0][0] = 0xfeed_face_0000_0000 | 3.25f32.to_bits() as u64;
    let mut expected = state.clone();
    expected.regs[9] = 4;
    expected.fpsr |= 0x10;
    assert_a64_fp_execution(0x9e29_0009, &state, &expected, true); // qtfb FCVTPU X9,S0
}

#[test]
fn a64_fcvt_integer_nan_range_and_flush_flags_are_architectural() {
    for fp_is_64 in [false, true] {
        let infinity = if fp_is_64 {
            0x7ff0_0000_0000_0000
        } else {
            0x7f80_0000
        };
        let quiet = if fp_is_64 { 1u64 << 51 } else { 1u64 << 22 };
        let sign = if fp_is_64 { 1u64 << 63 } else { 1u64 << 31 };
        for int_is_64 in [false, true] {
            for unsigned in [false, true] {
                let integer_bits = if int_is_64 { 64 } else { 32 };
                let integer_mask = if int_is_64 { u64::MAX } else { u32::MAX as u64 };
                let maximum = if unsigned {
                    integer_mask
                } else {
                    integer_mask >> 1
                };
                let minimum = if unsigned {
                    0
                } else {
                    1u64 << (integer_bits - 1)
                };
                let limit = 2.0f64.powi(if unsigned {
                    integer_bits
                } else {
                    integer_bits - 1
                });
                let opcode = 0x1e38_0020
                    | (u32::from(int_is_64) << 31)
                    | (u32::from(fp_is_64) << 22)
                    | (u32::from(unsigned) << 16);
                for (input, output, flags) in [
                    (0, 0, 0),
                    (sign, 0, 0),
                    (infinity | quiet | 0x123, 0, 0x01),
                    (infinity | 0x123, 0, 0x01),
                    (infinity, maximum, 0x01),
                    (infinity | sign, minimum, 0x01),
                    (fp_test_bits(limit, fp_is_64), maximum, 0x01),
                    (
                        fp_test_bits(-limit, fp_is_64),
                        minimum,
                        if unsigned { 0x01 } else { 0 },
                    ),
                ] {
                    let mut state = fp_test_state(1 << 25);
                    state.vregs[1][0] = input;
                    let mut expected = state.clone();
                    expected.regs[0] = output;
                    expected.fpsr |= flags;
                    assert_a64_fp_execution(opcode, &state, &expected, true);
                }
                for input in [1, sign | 1] {
                    for flush in [false, true] {
                        let mut state = fp_test_state(u32::from(flush) << 24);
                        state.vregs[1][0] = input;
                        let mut expected = state.clone();
                        expected.regs[0] = 0;
                        expected.fpsr |= if flush { 0x80 } else { 0x10 };
                        assert_a64_fp_execution(opcode, &state, &expected, true);
                    }
                }
            }
        }
    }
    // Saturation is checked after rounding; it must not add IXC alongside IOC.
    for (opcode, input, output, flags) in [
        (0x1e60_0020, 2_147_483_647.5f64, 0x7fff_ffff, 0x01),
        (0x1e78_0020, 2_147_483_647.5, 0x7fff_ffff, 0x10),
        (0x1e61_0020, 4_294_967_295.5, 0xffff_ffff, 0x01),
        (0x1e79_0020, 4_294_967_295.5, 0xffff_ffff, 0x10),
    ] {
        let mut state = fp_test_state(0);
        state.vregs[1][0] = input.to_bits();
        let mut expected = state.clone();
        expected.regs[0] = output;
        expected.fpsr |= flags;
        assert_a64_fp_execution(opcode, &state, &expected, true);
        state.fpsr |= 0x10;
        expected.fpsr |= 0x10;
        assert_a64_fp_execution(opcode, &state, &expected, true);
    }
}

#[test]
fn a64_frint_current_and_fixed_modes_observe_exact_flag_semantics() {
    for is_64 in [false, true] {
        for (mode, current_positive, current_negative) in [
            (0, 2.0, -2.0),
            (1, 3.0, -2.0),
            (2, 2.0, -3.0),
            (3, 2.0, -2.0),
        ] {
            for (selector, positive, negative, flags) in [
                (8, 2.0, -2.0, 0),                              // FRINTN
                (9, 3.0, -2.0, 0),                              // FRINTP
                (10, 2.0, -3.0, 0),                             // FRINTM
                (11, 2.0, -2.0, 0),                             // FRINTZ
                (12, 3.0, -3.0, 0),                             // FRINTA
                (14, current_positive, current_negative, 0x10), // FRINTX
                (15, current_positive, current_negative, 0),    // FRINTI
            ] {
                let opcode = 0x1e20_4020 | (u32::from(is_64) << 22) | (selector << 15);
                for (input, output) in [(2.5, positive), (-2.5, negative)] {
                    let mut state = fp_test_state(mode << 22);
                    state.vregs[1][0] = fp_test_bits(input, is_64);
                    let mut expected = state.clone();
                    expected.vregs[0] = [fp_test_bits(output, is_64), 0];
                    expected.fpsr |= flags;
                    assert_a64_fp_execution(opcode, &state, &expected, true);
                }
            }
        }
    }
}

#[test]
fn a64_frint_nan_signed_zero_and_flush_controls_preserve_flags() {
    for is_64 in [false, true] {
        let infinity = if is_64 {
            0x7ff0_0000_0000_0000
        } else {
            0x7f80_0000
        };
        let quiet = if is_64 { 1u64 << 51 } else { 1u64 << 22 };
        let sign = if is_64 { 1u64 << 63 } else { 1u64 << 31 };
        for default_nan in [false, true] {
            for flush in [false, true] {
                let nan_result = if default_nan {
                    infinity | quiet
                } else {
                    sign | infinity | quiet | 0x123
                };
                for (selector, exact) in [(14, true), (15, false)] {
                    let opcode = 0x1e20_4020 | (u32::from(is_64) << 22) | (selector << 15);
                    let fraction_flags = if exact { 0x10 } else { 0 };
                    for (input, output, flags) in [
                        (0, 0, 0),
                        (sign, sign, 0),
                        (infinity, infinity, 0),
                        (infinity | sign, infinity | sign, 0),
                        (sign | infinity | quiet | 0x123, nan_result, 0),
                        (sign | infinity | 0x123, nan_result, 0x01),
                        (
                            1,
                            if flush { 0 } else { fp_test_bits(1.0, is_64) },
                            if flush { 0x80 } else { fraction_flags },
                        ),
                        (sign | 1, sign, if flush { 0x80 } else { fraction_flags }),
                        (fp_test_bits(-0.25, is_64), sign, fraction_flags),
                    ] {
                        let mut state = fp_test_state(
                            (1 << 22) | (u32::from(flush) << 24) | (u32::from(default_nan) << 25),
                        );
                        state.vregs[1][0] = input;
                        let mut expected = state.clone();
                        expected.vregs[0] = [output, 0];
                        expected.fpsr |= flags;
                        assert_a64_fp_execution(opcode, &state, &expected, true);
                    }
                }
            }
        }
    }
}

#[test]
fn a64_fcvt_precision_nan_payloads_and_signed_specials() {
    for (opcode, input, output) in [
        (0x1e22_c020, 0, 0),
        (0x1e22_c020, 0x8000_0000, 0x8000_0000_0000_0000),
        (0x1e22_c020, 0x7f80_0000, 0x7ff0_0000_0000_0000),
        (0x1e22_c020, 0xff80_0000, 0xfff0_0000_0000_0000),
        (0x1e62_4020, 0, 0),
        (0x1e62_4020, 0x8000_0000_0000_0000, 0x8000_0000),
        (0x1e62_4020, 0x7ff0_0000_0000_0000, 0x7f80_0000),
        (0x1e62_4020, 0xfff0_0000_0000_0000, 0xff80_0000),
    ] {
        let mut state = fp_test_state((3 << 22) | (1 << 24) | (1 << 25));
        state.vregs[1][0] = input;
        let mut expected = state.clone();
        expected.vregs[0] = [output, 0];
        assert_a64_fp_execution(opcode, &state, &expected, true);
    }
    for (opcode, input, payload_result, default_result, flags) in [
        (
            0x1e22_c020,
            0xffc1_2345,
            0xfff8_2468_a000_0000,
            0x7ff8_0000_0000_0000,
            0,
        ),
        (
            0x1e22_c020,
            0xff81_2345,
            0xfff8_2468_a000_0000,
            0x7ff8_0000_0000_0000,
            0x01,
        ),
        (
            0x1e62_4020,
            0xfff8_2468_a000_0001,
            0xffc1_2345,
            0x7fc0_0000,
            0,
        ),
        (
            0x1e62_4020,
            0xfff0_2468_a000_0001,
            0xffc1_2345,
            0x7fc0_0000,
            0x01,
        ),
        // Discarding the entire low NaN payload is not an inexact conversion.
        (
            0x1e62_4020,
            0x7ff0_0000_0000_0001,
            0x7fc0_0000,
            0x7fc0_0000,
            0x01,
        ),
    ] {
        for default_nan in [false, true] {
            let mut state = fp_test_state(u32::from(default_nan) << 25);
            state.vregs[1][0] = input;
            let mut expected = state.clone();
            expected.vregs[0] = [
                if default_nan {
                    default_result
                } else {
                    payload_result
                },
                0,
            ];
            expected.fpsr |= flags;
            assert_a64_fp_execution(opcode, &state, &expected, true);
        }
    }
}

#[test]
fn a64_fcvt_precision_rounding_overflow_and_tininess_flags() {
    for (input, outputs, flags) in [
        (
            0x3ff0_0000_1000_0000,
            [0x3f80_0000, 0x3f80_0001, 0x3f80_0000, 0x3f80_0000],
            [0x10; 4],
        ),
        (
            0xbff0_0000_1000_0000,
            [0xbf80_0000, 0xbf80_0000, 0xbf80_0001, 0xbf80_0000],
            [0x10; 4],
        ),
        (
            0x47f0_0000_0000_0000,
            [0x7f80_0000, 0x7f80_0000, 0x7f7f_ffff, 0x7f7f_ffff],
            [0x14; 4],
        ),
        (
            0xc7f0_0000_0000_0000,
            [0xff80_0000, 0xff7f_ffff, 0xff80_0000, 0xff7f_ffff],
            [0x14; 4],
        ),
        // Just above max-finite, only rounding upward actually overflows.
        (
            0x47ef_ffff_e000_0001,
            [0x7f7f_ffff, 0x7f80_0000, 0x7f7f_ffff, 0x7f7f_ffff],
            [0x10, 0x14, 0x10, 0x10],
        ),
        (1, [0, 1, 0, 0], [0x18; 4]),
        (
            0x8000_0000_0000_0001,
            [0x8000_0000, 0x8000_0000, 0x8000_0001, 0x8000_0000],
            [0x18; 4],
        ),
    ] {
        for mode in 0..4 {
            let mut state = fp_test_state((mode as u32) << 22);
            state.vregs[1][0] = input;
            let mut expected = state.clone();
            expected.vregs[0] = [outputs[mode], 0];
            expected.fpsr |= flags[mode];
            assert_a64_fp_execution(0x1e62_4020, &state, &expected, true);
        }
    }
    for (opcode, input, normal, normal_flags, flushed, flush_flags) in [
        (0x1e62_4020, 0x36a0_0000_0000_0000, 1, 0, 0, 0x08), // exact S subnormal
        (0x1e62_4020, 0x3690_0000_0000_0000, 0, 0x18, 0, 0x08), // half minimum S subnormal
        (
            0x1e62_4020,
            0x380f_ffff_e000_0000,
            0x0080_0000,
            0x18,
            0,
            0x08,
        ), // round to min-normal
        (
            0x1e62_4020,
            0x3810_0000_0000_0000,
            0x0080_0000,
            0,
            0x0080_0000,
            0,
        ),
        (
            0x1e62_4020,
            0xb6a0_0000_0000_0000,
            0x8000_0001,
            0,
            0x8000_0000,
            0x08,
        ),
        (
            0x1e62_4020,
            0xb690_0000_0000_0000,
            0x8000_0000,
            0x18,
            0x8000_0000,
            0x08,
        ),
        (0x1e62_4020, 1, 0, 0x18, 0, 0x80), // input flush precedes output underflow
        (0x1e22_c020, 1, 0x36a0_0000_0000_0000, 0, 0, 0x80),
        (
            0x1e22_c020,
            0x8000_0001,
            0xb6a0_0000_0000_0000,
            0,
            0x8000_0000_0000_0000,
            0x80,
        ),
    ] {
        for flush in [false, true] {
            let mut state = fp_test_state((u32::from(flush) << 24) | (1 << 25));
            state.vregs[1][0] = input;
            let mut expected = state.clone();
            expected.vregs[0] = [if flush { flushed } else { normal }, 0];
            expected.fpsr |= if flush { flush_flags } else { normal_flags };
            assert_a64_fp_execution(opcode, &state, &expected, true);
        }
    }
}

#[test]
fn a64_integer_to_fp_rounding_flags_and_exact_native_cases() {
    for (opcode, input, outputs, flags, helper) in [
        (
            0x1e22_0020,
            0xdead_beef_0100_0001,
            [0x4b80_0000, 0x4b80_0001, 0x4b80_0000, 0x4b80_0000],
            0x10,
            true,
        ),
        (
            0x1e22_0020,
            0xdead_beef_feff_ffff,
            [0xcb80_0000, 0xcb80_0000, 0xcb80_0001, 0xcb80_0000],
            0x10,
            true,
        ),
        (
            0x1e23_0020,
            u64::MAX,
            [0x4f80_0000, 0x4f80_0000, 0x4f7f_ffff, 0x4f7f_ffff],
            0x10,
            true,
        ),
        (
            0x9e23_0020,
            u64::MAX,
            [0x5f80_0000, 0x5f80_0000, 0x5f7f_ffff, 0x5f7f_ffff],
            0x10,
            true,
        ),
        (
            0x9e63_0020,
            u64::MAX,
            [
                0x43f0_0000_0000_0000,
                0x43f0_0000_0000_0000,
                0x43ef_ffff_ffff_ffff,
                0x43ef_ffff_ffff_ffff,
            ],
            0x10,
            true,
        ),
        (
            0x9e62_0020,
            i64::MAX as u64,
            [
                0x43e0_0000_0000_0000,
                0x43e0_0000_0000_0000,
                0x43df_ffff_ffff_ffff,
                0x43df_ffff_ffff_ffff,
            ],
            0x10,
            true,
        ),
        (
            0x9e62_0020,
            0x8000_0000_0000_0000,
            [0xc3e0_0000_0000_0000; 4],
            0,
            true,
        ),
        (
            0x9e22_0020,
            0x8000_0000_0000_0000,
            [0xdf00_0000; 4],
            0,
            true,
        ),
        // An intermediate f64 would lose the +1 and round this f32 result down.
        (
            0x9e23_0020,
            0x8000_0080_0000_0001,
            [0x5f00_0001, 0x5f00_0001, 0x5f00_0000, 0x5f00_0000],
            0x10,
            true,
        ),
        (
            0x1e62_0020,
            0xffff_ffff_8000_0000,
            [0xc1e0_0000_0000_0000; 4],
            0,
            false,
        ),
        (0x1e63_0020, u64::MAX, [0x41ef_ffff_ffe0_0000; 4], 0, false),
    ] {
        for (mode, output) in outputs.into_iter().enumerate() {
            let mut state = fp_test_state(((mode as u32) << 22) | (1 << 24) | (1 << 25));
            state.regs[1] = input;
            let mut expected = state.clone();
            expected.vregs[0] = [output, 0];
            expected.fpsr |= flags;
            assert_a64_fp_execution(opcode, &state, &expected, helper);
        }
    }
    for (opcode, input, output) in [
        (0x7e21_d820, u32::MAX as u64, 0x4f80_0000),
        (0x7e61_d820, u64::MAX, 0x43f0_0000_0000_0000),
    ] {
        let mut state = fp_test_state(0);
        state.vregs[1][0] = input;
        let mut expected = state.clone();
        expected.vregs[0] = [output, 0];
        expected.fpsr |= 0x10;
        assert_a64_fp_execution(opcode, &state, &expected, true);
    }
}

#[test]
fn a64_addlv_widens_all_legal_arrangements_and_preserves_fp_state() {
    assert_eq!(
        crate::decoder::decode_a64(0x2e30_3800).unwrap(),
        crate::decoder::A64Inst::SimdAddlv {
            rd: 0,
            rn: 0,
            q: 0,
            size: 0,
            unsigned: true,
        }
    );
    for (size, q, unsigned_sum, signed_sum) in [
        (0u8, 0u8, 0x07f8u64, 0xfff8u64),
        (0, 1, 0x0ff0, 0xfff0),
        (1, 0, 0x0003_fffc, 0xffff_fffc),
        (1, 1, 0x0007_fff8, 0xffff_fff8),
        (2, 1, 0x0000_0003_ffff_fffc, 0xffff_ffff_ffff_fffc),
    ] {
        for unsigned in [false, true] {
            for (rd, rn) in [(0u8, 1u8), (0, 0), (31, 31)] {
                for fpsr in [0, 0x0800_009f] {
                    let opcode = 0x0e30_3800
                        | (u32::from(q) << 30)
                        | (u32::from(unsigned) << 29)
                        | (u32::from(size) << 22)
                        | (u32::from(rn) << 5)
                        | u32::from(rd);
                    let mut state = fp_test_state((3 << 22) | (1 << 24) | (1 << 25));
                    state.fpsr = fpsr;
                    state.vregs[rn as usize] = [u64::MAX; 2];
                    let mut expected = state.clone();
                    expected.vregs[rd as usize] =
                        [if unsigned { unsigned_sum } else { signed_sum }, 0];
                    assert_a64_fp_execution(opcode, &state, &expected, true);
                }
            }
        }
    }
}

#[test]
fn a64_addlv_mixed_lanes_sign_extend_and_accumulate_both_halves() {
    for (size, q, unsigned, low, high, result) in [
        (
            0u8,
            0u8,
            true,
            0x0807_0605_0403_0201,
            0x100f_0e0d_0c0b_0a09,
            36u64,
        ),
        (
            0,
            1,
            true,
            0x0807_0605_0403_0201,
            0x100f_0e0d_0c0b_0a09,
            136,
        ),
        (1, 0, true, 0x0004_0003_0002_0001, 0x0008_0007_0006_0005, 10),
        (1, 1, true, 0x0004_0003_0002_0001, 0x0008_0007_0006_0005, 36),
        (2, 1, true, 0x0000_0002_0000_0001, 0x0000_0004_0000_0003, 10),
        (0, 0, false, 0x03fe_0200_01ff_7f80, 0x0101_ffff_7f7f_8080, 2),
        (0, 1, false, 0x03fe_0200_01ff_7f80, 0x0101_ffff_7f7f_8080, 0),
        (
            1,
            0,
            false,
            0x7fff_8000_ffff_0001,
            0x0001_ffff_8000_7fff,
            0xffff_ffff,
        ),
        (
            1,
            1,
            false,
            0x7fff_8000_ffff_0001,
            0x0001_ffff_8000_7fff,
            0xffff_fffe,
        ),
        (
            2,
            1,
            false,
            0x7fff_ffff_8000_0000,
            0xffff_ffff_0000_0001,
            u64::MAX,
        ),
    ] {
        let opcode = 0x0e30_3800
            | (u32::from(q) << 30)
            | (u32::from(unsigned) << 29)
            | (u32::from(size) << 22);
        let mut state = fp_test_state(0);
        state.vregs[0] = [low, high];
        let mut expected = state.clone();
        expected.vregs[0] = [result, 0];
        assert_a64_fp_execution(opcode, &state, &expected, true);
    }
}

#[test]
fn a64_addlv_rejects_reserved_element_widths_and_q_combinations() {
    for unsigned in [false, true] {
        for (size, q) in [(2u32, 0u32), (3, 0), (3, 1)] {
            let opcode = 0x0e30_3820 | (u32::from(unsigned) << 29) | (q << 30) | (size << 22);
            assert_eq!(
                crate::decoder::decode_a64(opcode).unwrap(),
                crate::decoder::A64Inst::Unimplemented(opcode),
                "reserved ADDLV encoding {opcode:#010x}"
            );
        }
    }
}
