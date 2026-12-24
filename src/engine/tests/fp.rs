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
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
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

fn assert_a64_native_parity(code: &[u32], init: CpuState) {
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
        assert_eq!(stats.native_instructions, code.len() as u64);
        assert_eq!(stats.helper_instructions, 0);
    }
}

#[test]
fn scalar_a64_bitops_and_fp_conversions_match_interpreter_natively() {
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
    assert_a64_native_parity(&bitops, state);

    // FMOV imm, FMADD, FMSUB, FCVT, FCMP/FCMPE/FCMP #0, FCSEL
    let fp_misc = [
        0x1e60_1000, // fmov d0, #2.0
        0x1e20_9001, // fmov s1, #2.25
        0x1f41_0c02, // fmadd d2, d0, d1, d3
        0x1f41_8c04, // fmsub d4, d0, d1, d3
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
    assert_a64_native_parity(&fp_misc, fp_state);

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
        assert_a64_native_parity(&convs, s);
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
    assert_a64_native_parity(&code, state);
}
