use super::*;
use crate::decoder::{A32Inst, decode_a32, decode_thumb32};

const BASE: u64 = 0x1_0000;
const Q: u32 = 1 << 27;
const EXTRA: u32 = 0x000a_0010;
const NZCV: u32 = 0xb000_0000;

fn execute_word(word: u32, thumb: bool, enable_jit: bool, state: &mut CpuState) {
    let mem = FastTestMemory::new(BASE, 1, true);
    if thumb {
        let high = (word >> 16) as u16;
        let low = word as u16;
        mem.write_raw(BASE, &high.to_le_bytes());
        mem.write_raw(BASE + 2, &low.to_le_bytes());
        mem.write_raw(BASE + 4, &[0x42, 0xdf]);
    } else {
        mem.write_words(BASE, &[word, 0xef00_0042]);
    }
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit,
        jit_threshold: 0,
    });
    state.pc = BASE;
    state.thumb_mode = thumb;
    let (exit, ran) = engine.run(state, &mem, GuestArch::AArch32, u64::MAX, 2);
    assert!(
        matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 4),
        "word={word:#010x} thumb={thumb} jit={enable_jit}: {exit:?}"
    );
    assert_eq!(ran, 2);
    assert_eq!(state.itstate, 0);
}

#[test]
fn dsp_real_encodings_preserve_lanes_flags_and_monitor() {
    // llvm-mc -triple=armv7-none-eabi -show-encoding, in .arm and .thumb modes.
    // Expected values use signed mathematical products, then architectural truncation.
    for (arm, thumb, result, high, overflow) in [
        (0xe103_4281, 0xfb11_4302, 0x8000_fffd, 0x7fff_ffff, true), // SMLABB
        (0xe163_0281, 0xfb11_f302, 0x0000_fffe, 0x7fff_ffff, false), // SMULBB
        (0xe144_3281, 0xfbc1_3482, 0x0000_ffee, 0x8000_0000, false), // SMLALBB
        (0xe103_42c1, 0xfb11_4312, 0x7fff_8000, 0x7fff_ffff, false), // SMLABT
        (0xe163_02c1, 0xfb11_f312, 0xffff_8001, 0x7fff_ffff, false), // SMULBT
        (0xe144_32c1, 0xfbc1_3492, 0xffff_7ff1, 0x7fff_ffff, false), // SMLALBT
        (0xe103_42a1, 0xfb11_4322, 0x7fff_0001, 0x7fff_ffff, false), // SMLATB
        (0xe163_02a1, 0xfb11_f322, 0xffff_0002, 0x7fff_ffff, false), // SMULTB
        (0xe144_32a1, 0xfbc1_34a2, 0xfffe_fff2, 0x7fff_ffff, false), // SMLALTB
        (0xe103_42e1, 0xfb11_4332, 0x8000_7ffe, 0x7fff_ffff, true), // SMLATT
        (0xe163_02e1, 0xfb11_f332, 0x0000_7fff, 0x7fff_ffff, false), // SMULTT
        (0xe144_32e1, 0xfbc1_34b2, 0x0000_7fef, 0x8000_0000, false), // SMLALTT
        (0xe123_4281, 0xfb31_4302, 0x7fff_0001, 0x7fff_ffff, false), // SMLAWB
        (0xe123_02a1, 0xfb31_f302, 0xffff_0002, 0x7fff_ffff, false), // SMULWB
        (0xe123_42c1, 0xfb31_4312, 0x8000_7ffd, 0x7fff_ffff, true), // SMLAWT
        (0xe123_02e1, 0xfb31_f312, 0x0000_7ffe, 0x7fff_ffff, false), // SMULWT
        (0xe703_4211, 0xfb21_4302, 0x8001_7ffc, 0x7fff_ffff, true), // SMLAD
        (0xe703_4231, 0xfb21_4312, 0x7ffe_8002, 0x7fff_ffff, false), // SMLADX
        (0xe703_4251, 0xfb41_4302, 0x8000_7ffe, 0x7fff_ffff, true), // SMLSD
        (0xe703_4271, 0xfb41_4312, 0x8000_7ffe, 0x7fff_ffff, true), // SMLSDX
        (0xe703_f211, 0xfb21_f302, 0x0001_7ffd, 0x7fff_ffff, false), // SMUAD
        (0xe703_f231, 0xfb21_f312, 0xfffe_8003, 0x7fff_ffff, false), // SMUADX
        (0xe703_f251, 0xfb41_f302, 0x0000_7fff, 0x7fff_ffff, false), // SMUSD
        (0xe703_f271, 0xfb41_f312, 0x0000_7fff, 0x7fff_ffff, false), // SMUSDX
        (0xe744_3211, 0xfbc1_34c2, 0x0001_7fed, 0x8000_0000, false), // SMLALD
        (0xe744_3231, 0xfbc1_34d2, 0xfffe_7ff3, 0x7fff_ffff, false), // SMLALDX
        (0xe744_3251, 0xfbd1_34c2, 0x0000_7fef, 0x8000_0000, false), // SMLSLD
        (0xe744_3271, 0xfbd1_34d2, 0x0000_7fef, 0x8000_0000, false), // SMLSLDX
        (0xe753_4211, 0xfb51_4302, 0x8000_7ffc, 0x7fff_ffff, false), // SMMLA
        (0xe753_4231, 0xfb51_4312, 0x8000_7ffd, 0x7fff_ffff, false), // SMMLAR
        (0xe753_42d1, 0xfb61_4302, 0x7fff_8001, 0x7fff_ffff, false), // SMMLS
        (0xe753_42f1, 0xfb61_4312, 0x7fff_8001, 0x7fff_ffff, false), // SMMLSR
        (0xe753_f211, 0xfb51_f302, 0x0000_7ffd, 0x7fff_ffff, false), // SMMUL
        (0xe753_f231, 0xfb51_f312, 0x0000_7ffe, 0x7fff_ffff, false), // SMMULR
        (0xe023_4291, 0xfb01_4302, 0x0003_fffd, 0x7fff_ffff, false), // MLA
        (0xe063_4291, 0xfb01_4312, 0xfffc_0001, 0x7fff_ffff, false), // MLS
        (0xe0e4_3291, 0xfbc1_3402, 0x8003_ffee, 0x8000_7ffd, false), // SMLAL
    ] {
        assert_eq!(decode_a32(arm).unwrap(), decode_thumb32(thumb).unwrap());
        for (word, thumb_mode) in [(arm, false), (thumb, true)] {
            for enable_jit in [false, true] {
                for sticky in [0, Q] {
                    let mut state = CpuState {
                        nzcv: NZCV,
                        cpsr_extra: EXTRA | sticky,
                        ..Default::default()
                    };
                    state.regs[1] = 0x8001_7fff;
                    state.regs[2] = 0xffff_0002;
                    state.regs[3] = 0xffff_fff0;
                    state.regs[4] = 0x7fff_ffff;
                    state.regs[5] = 0xfeed_beef;
                    state.exclusive.set(BASE + 512, 0x7654_3210);
                    let mut expected = state.regs;
                    expected[3] = result;
                    expected[4] = high;
                    execute_word(word, thumb_mode, enable_jit, &mut state);
                    assert_eq!(state.regs, expected, "word={word:#010x}");
                    assert_eq!(state.nzcv, NZCV);
                    assert_eq!(
                        state.cpsr_extra,
                        EXTRA | sticky | if overflow { Q } else { 0 }
                    );
                    assert_eq!(
                        (
                            state.exclusive.addr,
                            state.exclusive.value,
                            state.exclusive.valid
                        ),
                        (BASE + 512, 0x7654_3210, 1)
                    );
                }
            }
        }
    }
}

#[test]
fn existing_public_multiply_alias_variants_are_retained() {
    for (arm, thumb, expected) in [
        (
            0xe703_f211,
            0xfb21_f302,
            A32Inst::Smuad {
                rd: 3,
                rn: 1,
                rm: 2,
            },
        ),
        (
            0xe703_f251,
            0xfb41_f302,
            A32Inst::Smusd {
                rd: 3,
                rn: 1,
                rm: 2,
            },
        ),
        (
            0xe753_f211,
            0xfb51_f302,
            A32Inst::Smmul {
                rd: 3,
                rn: 1,
                rm: 2,
            },
        ),
    ] {
        assert_eq!(decode_a32(arm).unwrap(), expected);
        assert_eq!(decode_thumb32(thumb).unwrap(), expected);
    }
}

#[test]
fn dsp_full_precision_q_rounding_and_long_wrapping() {
    // The SMLAD cancellation rows follow the ISA's full-result overflow test.
    // Unicorn 2.1.0 instead sets Q on an overflowing intermediate product sum.
    for (arm, thumb, inputs, result, high, overflow) in [
        (
            0xe703_4211,
            0xfb21_4302,
            [0x8000_8000, 0x8000_8000, 0, 0xffff_ffff],
            0x7fff_ffff,
            0xffff_ffff,
            false,
        ),
        (
            0xe703_4231,
            0xfb21_4312,
            [0x8000_8000, 0x8000_8000, 0, 0x8000_0000],
            0,
            0x8000_0000,
            false,
        ),
        (
            0xe703_4211,
            0xfb21_4302,
            [0x8000_8000, 0x8000_8000, 0, 0],
            0x8000_0000,
            0,
            true,
        ),
        (
            0xe703_f211,
            0xfb21_f302,
            [0x8000_8000, 0x8000_8000, 0, 0],
            0x8000_0000,
            0,
            true,
        ),
        (
            0xe703_f251,
            0xfb41_f302,
            [0x8000_8000, 0x8000_8000, 0, 0],
            0,
            0,
            false,
        ),
        (
            0xe103_4281,
            0xfb11_4302,
            [0x7fff, 0x8000, 0, 0x8000_0000],
            0x4000_8000,
            0x8000_0000,
            true,
        ),
        (
            0xe123_4281,
            0xfb31_4302,
            [0x8000_0000, 0x7fff, 0, 0x8000_0000],
            0x4000_8000,
            0x8000_0000,
            true,
        ),
        (
            0xe744_3211,
            0xfbc1_34c2,
            [1, 1, 0xffff_ffff, 0xffff_ffff],
            0,
            0,
            false,
        ),
        (
            0xe744_3251,
            0xfbd1_34c2,
            [0x0001_0000, 0x0001_0000, 0, 0],
            0xffff_ffff,
            0xffff_ffff,
            false,
        ),
        (
            0xe144_3281,
            0xfbc1_3482,
            [1, 1, 0xffff_ffff, 0xffff_ffff],
            0,
            0,
            false,
        ),
        (
            0xe0e4_3291,
            0xfbc1_3402,
            [0xffff_ffff, 1, 0, 0],
            0xffff_ffff,
            0xffff_ffff,
            false,
        ),
        (
            0xe753_f211,
            0xfb51_f302,
            [0x8000_0000, 1, 0, 0],
            0xffff_ffff,
            0,
            false,
        ),
        (
            0xe753_f231,
            0xfb51_f312,
            [0x8000_0000, 1, 0, 0],
            0,
            0,
            false,
        ),
        (
            0xe753_f231,
            0xfb51_f312,
            [0x7fff_ffff, 2, 0, 0],
            1,
            0,
            false,
        ),
        (
            0xe753_42d1,
            0xfb61_4302,
            [0xffff_ffff, 0x8000_0000, 0, 0],
            0xffff_ffff,
            0,
            false,
        ),
        (
            0xe753_42f1,
            0xfb61_4312,
            [0xffff_ffff, 0x8000_0000, 0, 0],
            0,
            0,
            false,
        ),
        (
            0xe753_4231,
            0xfb51_4312,
            [0x8000_0000, 0x8000_0000, 0, 0x7fff_ffff],
            0xbfff_ffff,
            0x7fff_ffff,
            false,
        ),
    ] {
        for (word, thumb_mode) in [(arm, false), (thumb, true)] {
            for enable_jit in [false, true] {
                let mut state = CpuState {
                    nzcv: NZCV,
                    cpsr_extra: EXTRA,
                    ..Default::default()
                };
                for (reg, value) in inputs.into_iter().enumerate() {
                    state.regs[reg + 1] = value;
                }
                execute_word(word, thumb_mode, enable_jit, &mut state);
                assert_eq!(
                    (state.regs[3], state.regs[4]),
                    (result, high),
                    "word={word:#010x}"
                );
                assert_eq!(state.nzcv, NZCV);
                assert_eq!(state.cpsr_extra, EXTRA | if overflow { Q } else { 0 });
            }
        }
    }
}

#[test]
fn dsp_captures_sources_and_accumulators_before_alias_writes() {
    for (arm, thumb, destinations, values, overflow) in [
        (
            0xe101_4281,
            0xfb11_4102,
            [1, 4],
            [0x8000_fffd, 0x7fff_ffff],
            true,
        ), // SMLABB Rd=Rn
        (
            0xe704_4211,
            0xfb21_4402,
            [4, 1],
            [0x8001_7ffc, 0x8001_7fff],
            true,
        ), // SMLAD Rd=Ra
        (
            0xe742_1211,
            0xfbc1_12c2,
            [1, 2],
            [0x8002_fffc, 0xffff_0002],
            false,
        ), // SMLALD RdLo=Rn, RdHi=Rm
        (
            0xe142_12e1,
            0xfbc1_12b2,
            [1, 2],
            [0x8001_fffe, 0xffff_0002],
            false,
        ), // SMLALTT aliases
        (
            0xe752_42f1,
            0xfb61_4212,
            [2, 1],
            [0x7fff_8001, 0x8001_7fff],
            false,
        ), // SMMLSR Rd=Rm
    ] {
        for (word, thumb_mode) in [(arm, false), (thumb, true)] {
            for enable_jit in [false, true] {
                let mut state = CpuState {
                    nzcv: NZCV,
                    cpsr_extra: EXTRA,
                    ..Default::default()
                };
                state.regs[1] = 0x8001_7fff;
                state.regs[2] = 0xffff_0002;
                state.regs[4] = 0x7fff_ffff;
                let mut expected = state.regs;
                expected[destinations[0]] = values[0];
                expected[destinations[1]] = values[1];
                execute_word(word, thumb_mode, enable_jit, &mut state);
                assert_eq!(state.regs, expected, "word={word:#010x}");
                assert_eq!(state.nzcv, NZCV);
                assert_eq!(state.cpsr_extra, EXTRA | if overflow { Q } else { 0 });
            }
        }
    }
}

#[test]
fn multiply_s_updates_only_nz_and_uses_the_entire_long_result() {
    for word in [
        0xe013_0291,
        0xe033_4291,
        0xe0d4_3291,
        0xe094_3291,
        0xe0f4_3291,
        0xe0b4_3291,
    ] {
        for enable_jit in [false, true] {
            for zero in [false, true] {
                let mut state = CpuState {
                    nzcv: NZCV,
                    cpsr_extra: EXTRA | Q,
                    ..Default::default()
                };
                state.regs[1] = if zero { 0 } else { 0x8000_0000 };
                state.regs[2] = 2;
                execute_word(word, false, enable_jit, &mut state);
                let (low, high, flags) = if zero || matches!(word, 0xe013_0291 | 0xe033_4291) {
                    (0, 0, 0x7000_0000)
                } else if matches!(word, 0xe094_3291 | 0xe0b4_3291) {
                    (0, 1, 0x3000_0000)
                } else {
                    (0, 0xffff_ffff, 0xb000_0000)
                };
                assert_eq!(
                    (state.regs[3], state.regs[4]),
                    (low, high),
                    "word={word:#010x}"
                );
                assert_eq!(state.nzcv, flags, "word={word:#010x}");
                assert_eq!(state.cpsr_extra, EXTRA | Q);
            }
        }
    }
}

#[test]
fn dsp_condition_and_it_skip_all_register_and_q_effects() {
    for thumb in [false, true] {
        for enable_jit in [false, true] {
            for equal in [false, true] {
                let mem = FastTestMemory::new(BASE, 1, true);
                if thumb {
                    // ITE EQ; SMLADEQ r3,r1,r2,r4; SMULBBNE r5,r1,r2; SVC #0x42.
                    mem.write_raw(
                        BASE,
                        &[
                            0x0c, 0xbf, 0x21, 0xfb, 0x02, 0x43, 0x11, 0xfb, 0x02, 0xf5, 0x42, 0xdf,
                        ],
                    );
                } else {
                    mem.write_words(BASE, &[0x0703_4211, 0x1165_0281, 0xef00_0042]);
                }
                let flags = if equal { 0x7000_0000 } else { NZCV };
                let mut state = CpuState {
                    pc: BASE,
                    thumb_mode: thumb,
                    nzcv: flags,
                    cpsr_extra: EXTRA,
                    ..Default::default()
                };
                state.regs[1] = 0x8000_8000;
                state.regs[2] = 0x8000_8000;
                state.regs[3] = 0x1234_5678;
                state.regs[5] = 0x8765_4321;
                let mut engine = ExecutionEngine::new(EngineConfig {
                    enable_jit,
                    jit_threshold: 0,
                });
                let steps = if thumb { 4 } else { 3 };
                let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, steps);
                assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
                assert_eq!(ran, steps);
                assert_eq!(state.regs[3], if equal { 0x8000_0000 } else { 0x1234_5678 });
                assert_eq!(state.regs[5], if equal { 0x8765_4321 } else { 0x4000_0000 });
                assert_eq!(state.nzcv, flags);
                assert_eq!(state.cpsr_extra, EXTRA | if equal { Q } else { 0 });
                assert_eq!(state.itstate, 0);
            }
        }
    }
}

#[test]
fn dsp_reserved_fields_pc_and_overlapping_long_destinations_are_rejected() {
    for word in [
        0xe10f_4281, // SMLABB Rd=PC
        0xe103_428f, // SMLABB Rn=PC
        0xe103_4f81, // SMLABB Rm=PC
        0xe103_f281, // SMLABB Ra=PC
        0xe163_4281, // SMULBB reserved Ra != 0
        0xe123_42a1, // SMULWB reserved Ra != 0
        0xe144_4281, // SMLALBB RdLo=RdHi
        0xe144_f281, // SMLALBB RdLo=PC
        0xe744_4211, // SMLALD RdLo=RdHi
        0xe744_f211, // SMLALD RdLo=PC
        0xe703_f291, // Dual multiply reserved op2
        0xe753_f2d1, // SMMLS has no Ra=PC alias
        0xe753_4291, // High-word multiply reserved op2
        0xe02f_4291, // MLA Rd=PC
        0xe023_f291, // MLA Ra=PC
        0xe003_4291, // MUL reserved accumulate field
        0xe073_4291, // MLS reserved S bit
        0xe0e4_4291, // SMLAL RdLo=RdHi
        0xe0e4_329f, // SMLAL Rm=PC
    ] {
        assert_eq!(
            decode_a32(word).unwrap(),
            A32Inst::Unimplemented(word),
            "{word:#010x}"
        );
    }
    for word in [
        0xfb11_4342, // SMLAxy reserved subopcode
        0xfb31_4322, // SMLAWy reserved subopcode
        0xfb51_4322, // SMMLA reserved subopcode
        0xfb61_f302, // SMMLS has no no-accumulate alias
        0xfbc1_34e2, // SMLALD reserved subopcode
        0xfbd1_3482, // SMLSLD reserved subopcode
        0xfbc1_33c2, // SMLALD RdLo=RdHi
        0xfbc1_f4c2, // SMLALD RdLo=PC
        0xfb11_4f02, // SMLABB Rd=PC
        0xfb1f_4302, // SMLABB Rn=PC
        0xfb11_430f, // SMLABB Rm=PC
        0xfb11_4d02, // ARMv7 SMLABB Rd=SP
        0xfb21_d302, // ARMv7 SMLAD Ra=SP
        0xfb01_f312, // MLS Ra=PC
        0xfbc1_3302, // SMLAL RdLo=RdHi
    ] {
        assert_eq!(
            decode_thumb32(word).unwrap(),
            A32Inst::Unimplemented(word),
            "{word:#010x}"
        );
    }
}

#[test]
fn dsp_long_multiplication_reads_only_architectural_words() {
    for (arm, thumb) in [(0xe084_3291, 0xfba1_3402), (0xe0a4_3291, 0xfbe1_3402)] {
        for (word, thumb_mode) in [(arm, false), (thumb, true)] {
            for (a, b) in [(0x1_0000_0002, 3), (2, 0x1_0000_0003)] {
                let mut state = CpuState {
                    nzcv: NZCV,
                    cpsr_extra: EXTRA | Q,
                    ..Default::default()
                };
                state.regs[1] = a;
                state.regs[2] = b;
                execute_word(word, thumb_mode, true, &mut state);
                assert_eq!((state.regs[3], state.regs[4]), (6, 0), "{word:#x}");
                assert_eq!((state.regs[1], state.regs[2]), (a, b));
                assert_eq!((state.nzcv, state.cpsr_extra), (NZCV, EXTRA | Q));
            }
        }
    }
    for (arm, thumb) in [
        (0xe0a4_3291, 0xfbe1_3402), // UMLAL
        (0xe0e4_3291, 0xfbc1_3402), // SMLAL
        (0xe144_3281, 0xfbc1_3482), // SMLALBB
        (0xe744_3211, 0xfbc1_34c2), // SMLALD
        (0xe744_3251, 0xfbd1_34c2), // SMLSLD
    ] {
        for (word, thumb_mode) in [(arm, false), (thumb, true)] {
            let mut state = CpuState {
                nzcv: NZCV,
                cpsr_extra: EXTRA,
                ..Default::default()
            };
            state.regs[3] = 0x0000_0004_0000_0001;
            state.regs[4] = 0xffff_ffff_0000_0002;
            execute_word(word, thumb_mode, true, &mut state);
            assert_eq!((state.regs[3], state.regs[4]), (1, 2), "{word:#x}");
            assert_eq!((state.nzcv, state.cpsr_extra), (NZCV, EXTRA));
        }
    }
}
