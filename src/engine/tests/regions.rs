use super::*;

const BASE: u64 = 0x1_0000;
const DATA: u64 = BASE + PAGE_SIZE;

#[test]
fn pair_regions_preserve_widths_flags_budgets_and_until() {
    for (load, store, bytes) in [
        (0xa940_0000, 0xa900_0000, 8),
        (0x2940_0000, 0x2900_0000, 4),
        (0x6940_0000, 0x2900_0000, 4),
    ] {
        // LDP/LDPSW [x2,-2 elements]; ADD x3; STP [x2]; SUBS w1; BNE; SVC.
        let code = [
            load | (0x7e << 15) | (4 << 10) | (2 << 5) | 3,
            0x9100_0463,
            store | (4 << 10) | (2 << 5) | 3,
            0x7100_0421,
            0x54ff_ff81,
            0xd400_0841,
        ];
        for fast in [false, true] {
            for base in [DATA + 64, DATA + 65, DATA + PAGE_SIZE - bytes] {
                let mut mem = FastTestMemory::new(BASE, 3, fast);
                mem.space = Some(AddressSpaceId::fresh());
                let reference = FastTestMemory::new(BASE, 3, false);
                mem.write_words(BASE, &code);
                reference.write_words(BASE, &code);
                let mut engine = ExecutionEngine::new(EngineConfig {
                    enable_jit: true,
                    jit_threshold: 0,
                });
                // Cold/hot runs and every budget boundary in a six-iteration loop.
                for round in 0..2 {
                    for limit in 1..=31 {
                        let mut state = CpuState {
                            pc: BASE,
                            nzcv: 0xb000_0000,
                            ..Default::default()
                        };
                        state.regs[1] = 6;
                        state.regs[2] = base;
                        state.regs[3] = u64::MAX;
                        state.regs[4] = u64::MAX;
                        for memory in [&mem, &reference] {
                            memory.write_raw(base - 2 * bytes - 4, &[0xa5; 48]);
                            for (index, value) in
                                [0x8765_4321_8000_0001u64 + round, 0x1234_5678_ffff_fffe]
                                    .into_iter()
                                    .enumerate()
                            {
                                memory.write_raw(
                                    base - 2 * bytes + index as u64 * bytes,
                                    &value.to_le_bytes()[..bytes as usize],
                                );
                            }
                        }
                        let mut expected = state.clone();
                        for _ in 0..limit {
                            interp::step(&mut expected, &reference, GuestArch::AArch64).unwrap();
                        }
                        let before = engine.stats();
                        let (exit, ran) =
                            engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, limit);
                        assert_eq!(ran, limit);
                        assert!(
                            if limit == 31 {
                                matches!(exit, RunExit::Svc { imm: 0x42, .. })
                            } else {
                                matches!(exit, RunExit::BudgetExhausted)
                            },
                            "{exit:?}"
                        );
                        assert_cpu_eq(&state, &expected, "pair region budget");
                        assert_eq!(mem.snapshot(), reference.snapshot());
                        let after = engine.stats();
                        if after.jit.native_enabled {
                            assert_eq!(
                                after.native_instructions - before.native_instructions,
                                ((limit / 5) * 5 + usize::from(limit == 31)) as u64,
                            );
                            assert_eq!(after.helper_instructions, 0);
                        }
                    }
                }
                for offset in 0..=5 {
                    let mut state = CpuState {
                        pc: BASE,
                        ..Default::default()
                    };
                    state.regs[1] = 6;
                    state.regs[2] = base;
                    let until = BASE + offset * 4;
                    let mut expected = state.clone();
                    let mut steps = 0;
                    while expected.pc != until {
                        interp::step(&mut expected, &reference, GuestArch::AArch64).unwrap();
                        steps += 1;
                    }
                    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, until, 0);
                    assert!(matches!(exit, RunExit::ReachedUntil));
                    assert_eq!(ran, steps);
                    assert_cpu_eq(&state, &expected, "pair region until");
                    assert_eq!(mem.snapshot(), reference.snapshot());
                }
            }
        }
    }
}

#[test]
fn mixed_pair_and_stream_rechecks_the_changing_base() {
    for pair_first in [false, true] {
        let end = DATA + PAGE_SIZE;
        let mem = FastTestMemory::new(BASE, 2, true);
        let pair = 0x2940_1043; // ldp w3,w4,[x2]
        let stream = 0xb840_4440; // ldr w0,[x2],#4
        let code = if pair_first {
            [pair, stream, 0x7100_0421, 0x54ff_ffa1]
        } else {
            [stream, pair, 0x7100_0421, 0x54ff_ffa1]
        };
        mem.write_words(BASE, &code);
        mem.write_words(end - 16, &[11, 22, 33, 44]);
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = 4;
        state.regs[2] = end - 12;
        let mut expected = state.clone();
        let mut steps = 0;
        while interp::step(&mut expected, &mem, GuestArch::AArch64).is_ok() {
            steps += 1;
        }
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 16);
        assert!(
            matches!(exit, RunExit::Fault {
            pc, error: CpuError::MemoryFault { addr, .. }
        } if pc == BASE + if pair_first { 0 } else { 4 } && addr == end),
            "{exit:?}"
        );
        assert_eq!(ran, steps);
        assert_cpu_eq(&state, &expected, "pair and advancing scalar base");
        if engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, ran as u64);
        }
    }
}

#[test]
fn pair_region_code_store_invalidates_before_the_following_trap() {
    let mem = FastTestMemory::new(BASE, 1, true);
    mem.write_words(BASE, &[0xf940_0045, 0x1400_0001, 0xa900_1043, 0xd400_0021]); // LDR x5,[x2]; B; STP x3,x4,[x2]; SVC #1
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[2] = BASE + 12;
    state.regs[3] = 0xd503_201f_d400_0841; // SVC #0x42; NOP
    state.regs[4] = 0xd503_201f_d503_201f;
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 4);
    assert!(matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 12));
    assert_eq!(ran, 4);
    assert_eq!(state.regs[5], 0xd400_0021);
    assert_eq!(mem.read_u64(BASE + 12).unwrap(), state.regs[3]);
    assert_eq!(mem.read_u64(BASE + 20).unwrap(), state.regs[4]);
    assert_eq!(engine.stats().cache.invalidations, 2);
}

#[test]
fn pair_region_guard_miss_preserves_fault_order_and_partial_stores() {
    for (opcode, bytes, load) in [
        (0xa940_0000, 8, true),
        (0x2940_0000, 4, true),
        (0x6940_0000, 4, true),
        (0xa900_0000, 8, false),
        (0x2900_0000, 4, false),
    ] {
        for fast in [false, true] {
            let end = DATA + PAGE_SIZE;
            let mem = FastTestMemory::new(BASE, 2, fast);
            let reference = FastTestMemory::new(BASE, 2, false);
            // ADDS x0,x0,#1; pair x3/x4,[x2]; SUBS x1; BNE.
            // The last flag producer must not hide ADDS when the pair faults.
            let code = [
                0xb100_0400,
                opcode | (4 << 10) | (2 << 5) | 3,
                0xf100_0421,
                0x54ff_ffa1,
            ];
            for memory in [&mem, &reference] {
                memory.write_words(BASE, &code);
                memory.write_u64(end - 8, 0x8765_4321_8000_0001).unwrap();
            }
            let mut state = CpuState {
                pc: BASE,
                ..Default::default()
            };
            state.regs[0] = 0x7fff_ffff_ffff_ffff;
            state.regs[1] = 2;
            state.regs[2] = end - bytes;
            state.regs[3] = 0x1234_5678_7654_3210;
            state.regs[4] = 0xffff_ffff_8765_4321;
            let mut expected = state.clone();
            interp::step(&mut expected, &reference, GuestArch::AArch64).unwrap();
            assert!(interp::step(&mut expected, &reference, GuestArch::AArch64).is_err());
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit: true,
                jit_threshold: 0,
            });
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 4);
            assert!(
                matches!(exit, RunExit::Fault {
                pc, error: CpuError::MemoryFault { addr, .. }
            } if pc == BASE + 4 && addr == end),
                "{exit:?}"
            );
            assert_eq!(ran, 1);
            assert_cpu_eq(&state, &expected, "pair region fault");
            assert_eq!(mem.snapshot(), reference.snapshot());
            if !load {
                let mut value = [0u8; 8];
                mem.read_bytes(end - bytes, &mut value[..bytes as usize])
                    .unwrap();
                assert_eq!(
                    u64::from_le_bytes(value),
                    if bytes == 8 {
                        state.regs[3]
                    } else {
                        state.regs[3] as u32 as u64
                    },
                );
            }
            if engine.stats().jit.native_enabled {
                assert_eq!(engine.stats().native_instructions, 1);
                assert_eq!(engine.stats().helper_instructions, 0);
            }
        }
    }
}

#[test]
fn memory_loops_preserve_each_instruction_boundary_and_nzcv() {
    // LDR, ADDS, STR, SUBS, BNE, SVC. Include negative ARM displacement.
    for (arch, thumb, base, words) in [
        (
            GuestArch::AArch64,
            false,
            DATA - 4,
            &[
                0xb940_0440,
                0x2b01_0000,
                0xb900_0440,
                0x7100_0421,
                0x54ff_ff81,
                0xd400_0841,
            ][..],
        ),
        (
            GuestArch::AArch32,
            false,
            DATA + 4,
            &[
                0xe512_0004,
                0xe090_0001,
                0xe502_0004,
                0xe251_1001,
                0x1aff_fffa,
                0xef00_0042,
            ][..],
        ),
        (
            GuestArch::AArch32,
            true,
            DATA,
            &[0x1840_6810, 0x3901_6010, 0xdf42_d1fa][..],
        ),
    ] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        for limit in [5, 6, 9, 10, 11, 63, 64, 65, 127, 128, 129, 149, 150, 151] {
            let setup = |fast| {
                let mem = FastTestMemory::new(BASE, 2, fast);
                mem.write_words(BASE, words);
                mem.write_u64(DATA, 0x1234_5678_ffff_fff0).unwrap();
                mem
            };
            let mem = setup(true);
            let reference = setup(false);
            let mut state = CpuState {
                pc: BASE,
                thumb_mode: thumb,
                ..Default::default()
            };
            state.regs[1] = 30;
            state.regs[2] = base;
            let mut expected = state.clone();
            for _ in 0..limit {
                interp::step(&mut expected, &reference, arch).unwrap();
            }
            let before = engine.stats();
            let (exit, ran) = engine.run(&mut state, &mem, arch, u64::MAX, limit);
            assert_eq!(ran, limit);
            if limit == 151 {
                assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }));
            } else {
                assert!(matches!(exit, RunExit::BudgetExhausted));
            }
            assert_cpu_eq(&state, &expected, "memory loop");
            assert_eq!(mem.snapshot(), reference.snapshot());
            let after = engine.stats();
            if after.jit.native_enabled {
                // Guard misses use precise native lowering; only partial tails interpret.
                let native = (limit / 5) * 5 + usize::from(limit == 151);
                assert_eq!(
                    after.native_instructions - before.native_instructions,
                    native as u64,
                    "{arch:?} thumb={thumb} budget={limit}"
                );
            }
        }
    }
}

#[test]
fn streaming_load_rechecks_each_page_and_commits_only_completed_iterations() {
    // Clang -O2 generated sequences from digest.c. All three decrement the
    // counter before EOR/MUL and branch on the still-live subtraction flags.
    for (arch, thumb, count, pointer, hash, prime, code) in [
        (
            GuestArch::AArch64,
            false,
            8,
            9,
            19,
            26,
            &[
                0x3840_152a,
                0xf100_0508,
                0x4a0a_026a,
                0x1b1a_7d53,
                0x54ff_ff81,
            ][..],
        ),
        (
            GuestArch::AArch32,
            false,
            0,
            1,
            6,
            10,
            &[
                0xe4d1_2001,
                0xe250_0001,
                0xe026_2002,
                0xe006_0a92,
                0x1aff_fffa,
            ][..],
        ),
        (
            GuestArch::AArch32,
            true,
            0,
            1,
            4,
            11,
            &[0x2b01_f811, 0xea82_3801, 0xfb02_0204, 0xd1f7_f40b][..],
        ),
    ] {
        let boundary = DATA + PAGE_SIZE;
        let input = [0x83; 41];
        for (pages, budget) in [(2, 205), (3, 84), (3, 85), (3, 86), (3, 205)] {
            let mem = FastTestMemory::new(BASE, pages, true);
            mem.write_words(BASE, code);
            mem.write_raw(
                boundary - 17,
                if pages == 2 { &input[..17] } else { &input },
            );
            let mut state = CpuState {
                pc: BASE,
                thumb_mode: thumb,
                ..Default::default()
            };
            state.regs[count] = input.len() as u64;
            state.regs[pointer] = boundary - 17;
            state.regs[hash] = 2166136261;
            state.regs[prime] = 16777619;
            let mut reference = state.clone();
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit: true,
                jit_threshold: 0,
            });
            let (exit, ran) = engine.run(&mut state, &mem, arch, u64::MAX, budget);
            if pages == 2 {
                assert!(
                    matches!(exit, RunExit::Fault {pc: BASE, error: CpuError::MemoryFault {addr, ..}} if addr == boundary),
                    "{exit:?}"
                );
                assert_eq!(ran, 85);
            } else {
                assert!(matches!(exit, RunExit::BudgetExhausted), "{exit:?}");
                assert_eq!(ran, budget);
            }
            for _ in 0..ran {
                interp::step(&mut reference, &mem, arch).unwrap();
            }
            assert_cpu_eq(&state, &reference, "stream at page boundary");
            assert_eq!(state.thumb_mode, thumb);
            let stats = engine.stats();
            if stats.jit.native_enabled {
                assert_eq!(
                    stats.native_instructions,
                    ((ran / 5) * 5) as u64,
                    "{arch:?} {thumb} {budget}"
                );
                assert_eq!(stats.helper_instructions, 0);
            }
        }
    }
}

#[test]
fn unaligned_stream_store_stops_before_the_straddling_element() {
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_words(BASE, &[0xb800_4420, 0xf100_0442, 0x54ff_ffc1]); // str w0,[x1],#4; subs; bne
    let end = DATA + PAGE_SIZE;
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[0] = 0x7654_3210;
    state.regs[1] = end - 43;
    state.regs[2] = 12;
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 0);
    assert!(
        matches!(exit, RunExit::Fault {pc: BASE, error: CpuError::MemoryFault {addr, ..}} if addr == end - 3)
    );
    assert_eq!(
        (ran, state.regs[1], state.regs[2], state.nzcv),
        (30, end - 3, 2, 0x2000_0000)
    );
    assert_eq!(mem.read_u32(end - 7).unwrap(), 0x7654_3210);
    assert_eq!(mem.read_u16(end - 3).unwrap(), 0);
    if engine.stats().jit.native_enabled {
        assert_eq!(engine.stats().native_instructions, 30);
    }
}

#[test]
fn flag_producer_must_not_move_across_a_consumer_of_its_result() {
    // subs x1,x1,#1; eor w0,w1,w0; b.ne -8
    let mut state = CpuState::default();
    state.regs[1] = 4;
    let (result, _) = run_differential(
        &[0xf100_0421, 0x4a00_0020, 0x54ff_ffc1],
        &state,
        &[],
        BASE + 12,
    );
    assert_eq!(
        (result.regs[0], result.regs[1], result.nzcv),
        (3 ^ 2 ^ 1, 0, 0x6000_0000)
    );
}

#[test]
fn guarded_code_store_redecodes_the_following_trap() {
    let mem = FastTestMemory::new(BASE, 1, true);
    // Prime the code page as read-only in SoftTLB, then overwrite SVC #1.
    mem.write_words(BASE, &[0xb940_0043, 0x1400_0001, 0xb900_0040, 0xd400_0021]);
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[0] = 0xd400_0841;
    state.regs[2] = BASE + 12;
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 4);
    assert!(matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 12));
    assert_eq!(ran, 4);
    assert_eq!(state.regs[3], 0xd400_0021);
    assert_eq!(engine.stats().cache.invalidations, 2);
}

#[test]
fn scalar_region_checks_the_entire_span_and_preserves_store_widths() {
    let mem = FastTestMemory::new(BASE, 3, true);
    // Prime the TLB, then access byte, halfword and doubleword offsets.
    mem.write_words(
        BASE,
        &[
            0xf940_0046,
            0x1400_0001,
            0x3900_0440,
            0x3940_0441, // strb/ldrb [x2,#1]
            0x7900_0440,
            0x7940_0443, // strh/ldrh [x2,#2]
            0xf900_0440,
            0xf940_0444, // str/ldr   [x2,#8]
            0xd400_0841,
        ],
    );
    for base in [DATA + 1, DATA + PAGE_SIZE - 8] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        let mut state = CpuState {
            pc: BASE,
            nzcv: 0xb000_0000,
            ..Default::default()
        };
        state.regs[0] = 0xfeed_0123_4567_89ab;
        state.regs[2] = base;
        mem.write_u64(base, u64::MAX).unwrap();
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 9);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }));
        assert_eq!((ran, state.nzcv), (9, 0xb000_0000));
        assert_eq!((state.regs[1], state.regs[3]), (0xab, 0x89ab));
        assert_eq!(state.regs[4], state.regs[0]);
        assert_eq!(mem.read_u64(base).unwrap(), 0xffff_ffff_89ab_abff);
        assert_eq!(mem.read_u64(base + 8).unwrap(), state.regs[0]);
        if engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 9);
        }
    }
}
