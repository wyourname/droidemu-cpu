use super::*;

const BASE: u64 = 0x1_0000;
const END: u64 = BASE + PAGE_SIZE;

fn for_each_tier(mut check: impl FnMut(&mut ExecutionEngine, &FastTestMemory, &mut CpuState)) {
    for enable_jit in [false, true] {
        let mem = FastTestMemory::new(BASE, 1, true);
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        check(&mut engine, &mem, &mut state);
        let stats = engine.stats();
        if enable_jit
            && cfg!(all(
                feature = "jit",
                target_arch = "x86_64",
                any(unix, windows)
            ))
        {
            assert!(stats.jit_entries > 0, "native path was not exercised");
        } else if !enable_jit {
            assert!(stats.cached_block_runs > 0);
        }
    }
}

#[test]
fn pair_spans_preserve_width_extension_and_register_roles() {
    // Base opcode, bytes per element, load and sign-extension.
    for (opcode, bytes, load, signed) in [
        (0xa900_0000u32, 8, false, false),
        (0x2900_0000, 4, false, false),
        (0xa940_0000, 8, true, false),
        (0x2940_0000, 4, true, false),
        (0x6940_0000, 4, true, true),
    ] {
        for (mode, immediate) in [(2, -2i32), (3, -2), (1, 2)] {
            for (rn, rt, rt2) in [
                (1u8, 0u8, 2u8),
                (31, 0, 2),
                (1, 31, 2),
                (1, 0, 31),
                (0, 0, 2),
                (2, 0, 2),
            ] {
                // Base/destination overlap with writeback is constrained-unpredictable.
                if (rn == rt || rn == rt2) && mode != 2 {
                    continue;
                }
                let word = (opcode & !(3 << 23))
                    | (mode << 23)
                    | (((immediate as u32) & 0x7f) << 15)
                    | (u32::from(rt2) << 10)
                    | (u32::from(rn) << 5)
                    | u32::from(rt);
                for address in [END + 64, END + 65, END + PAGE_SIZE - 4] {
                    for (enable_jit, fast_pages) in [(false, false), (true, false), (true, true)] {
                        let mut mem = FastTestMemory::new(BASE, 3, fast_pages);
                        mem.space = Some(AddressSpaceId::fresh());
                        mem.write_words(BASE, &[word, 0xd400_0841]);
                        let mut engine = ExecutionEngine::new(EngineConfig {
                            enable_jit,
                            jit_threshold: 0,
                        });
                        for round in 0..2 {
                            let values = [0x8765_4321_8000_0001u64 + round, 0x1234_5678_ffff_fffe];
                            let delta = i64::from(immediate) * bytes as i64;
                            let base = if mode == 1 {
                                address
                            } else {
                                address.wrapping_add_signed(-delta)
                            };
                            let mut state = CpuState {
                                pc: BASE,
                                nzcv: 0xa000_0000,
                                sp: END + 128,
                                ..Default::default()
                            };
                            state.regs[0] = values[0];
                            state.regs[2] = values[1];
                            if rn == 31 {
                                state.sp = base;
                            } else {
                                state.regs[usize::from(rn)] = base;
                            }
                            let mut expected_regs = state.regs;
                            let expected_sp = if rn == 31 && mode != 2 {
                                base.wrapping_add_signed(delta)
                            } else {
                                state.sp
                            };
                            mem.write_u32(address - 4, 0xa5a5_a5a5).unwrap();
                            mem.write_u32(address + bytes * 2, 0x5a5a_5a5a).unwrap();
                            for (element, reg) in [rt, rt2].into_iter().enumerate() {
                                let value = if load {
                                    values[element]
                                } else if reg == 31 {
                                    0
                                } else {
                                    state.regs[usize::from(reg)]
                                };
                                mem.write_bytes(
                                    address + element as u64 * bytes,
                                    &value.to_le_bytes()[..bytes as usize],
                                )
                                .unwrap();
                                if load && reg != 31 {
                                    expected_regs[usize::from(reg)] = if signed {
                                        value as i32 as i64 as u64
                                    } else if bytes == 4 {
                                        u64::from(value as u32)
                                    } else {
                                        value
                                    };
                                }
                            }
                            if rn != 31 && mode != 2 {
                                expected_regs[usize::from(rn)] = base.wrapping_add_signed(delta);
                            }
                            // Stores start with different bytes so a skipped write is observable.
                            if !load {
                                mem.write_bytes(address, &[0xff; 16][..(bytes * 2) as usize])
                                    .unwrap();
                            }
                            let (exit, ran) =
                                engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 2);
                            assert!(
                                matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 4),
                                "{exit:?} word={word:x}"
                            );
                            assert_eq!((ran, state.sp, state.nzcv), (2, expected_sp, 0xa000_0000));
                            assert_eq!(
                                state.regs, expected_regs,
                                "word={word:x} address={address:x} round={round}"
                            );
                            for (element, reg) in [rt, rt2].into_iter().enumerate() {
                                let expected = if load {
                                    values[element]
                                } else if reg == 31 {
                                    0
                                } else if reg == rn {
                                    base
                                } else {
                                    values[element]
                                };
                                let mut actual = [0u8; 8];
                                mem.read_bytes(
                                    address + element as u64 * bytes,
                                    &mut actual[..bytes as usize],
                                )
                                .unwrap();
                                assert_eq!(
                                    u64::from_le_bytes(actual),
                                    if bytes == 4 {
                                        u64::from(expected as u32)
                                    } else {
                                        expected
                                    }
                                );
                            }
                            assert_eq!(mem.read_u32(address - 4).unwrap(), 0xa5a5_a5a5);
                            assert_eq!(mem.read_u32(address + bytes * 2).unwrap(), 0x5a5a_5a5a);
                            if cfg!(feature = "jit") && fast_pages && address < END + PAGE_SIZE - 16
                            {
                                assert!(
                                    engine
                                        .tlb
                                        .lookup(
                                            address,
                                            (bytes * 2) as usize,
                                            if load {
                                                FAST_PERM_READ
                                            } else {
                                                FAST_PERM_WRITE
                                            }
                                        )
                                        .is_some()
                                );
                            }
                        }
                        if enable_jit && engine.stats().jit.native_enabled {
                            assert_eq!(engine.stats().native_instructions, 4);
                            assert_eq!(engine.stats().helper_instructions, 0);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn store_pair_commits_both_words_before_retranslating_next_pc() {
    for_each_tier(|engine, mem, state| {
        // stp x0, x2, [x1], #16 replaces the next four instructions.
        mem.write_words(
            BASE,
            &[
                0xa881_0820,
                0xd503_201f,
                0xd503_201f,
                0xd503_201f,
                0xd400_0001,
            ],
        );
        state.regs[0] = 0xd280_00e3_d503_201f; // nop; mov x3, #7
        state.regs[1] = BASE + 4;
        state.regs[2] = 0xd400_0841_d280_0124; // mov x4, #9; svc #0x42
        let (exit, ran) = engine.run(state, mem, GuestArch::AArch64, u64::MAX, 5);
        assert_eq!(mem.read_u64(BASE + 4).unwrap(), state.regs[0]);
        assert_eq!(mem.read_u64(BASE + 12).unwrap(), state.regs[2]);
        assert_eq!(state.regs[1], BASE + 20);
        assert_eq!((state.regs[3], state.regs[4]), (7, 9));
        assert!(
            matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 16),
            "{exit:?}"
        );
        assert_eq!(ran, 5);
    });
}

#[test]
fn code_page_stores_preserve_width_and_writeback() {
    for (word, bytes, advance) in [
        (0xf800_8420, 8, 8),  // str x0, [x1], #8
        (0xb800_4420, 4, 4),  // str w0, [x1], #4
        (0xa900_0820, 16, 0), // stp x0, x2, [x1]
        (0x2881_0820, 8, 8),  // stp w0, w2, [x1], #8
    ] {
        for_each_tier(|engine, mem, state| {
            let addr = BASE + 256;
            mem.write_words(BASE, &[word]);
            state.regs[0] = 0x8877_6655_4433_2211;
            state.regs[1] = addr;
            state.regs[2] = 0x1100_ffee_ccbb_aa99;
            let (exit, ran) = engine.run(state, mem, GuestArch::AArch64, BASE + 4, 1);
            assert!(matches!(exit, RunExit::ReachedUntil));
            assert_eq!(
                (ran, state.pc, state.regs[1]),
                (1, BASE + 4, addr + advance)
            );
            let expected = if word == 0x2881_0820 {
                0xccbb_aa99_4433_2211
            } else if bytes == 4 {
                0x4433_2211
            } else {
                state.regs[0]
            };
            assert_eq!(mem.read_u64(addr).unwrap(), expected);
            assert_eq!(
                mem.read_u64(addr + 8).unwrap(),
                if bytes == 16 { state.regs[2] } else { 0 }
            );
        });
    }
}

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
#[test]
fn smc_exhausts_native_arena_and_rebuilds_links_across_generations() {
    const ROUNDS: u64 = 8192;
    const MOVZ: u32 = 0xd280_0003; // movz x3, #0
    const LDR: u32 = 0xf940_0022; // ldr x2, [x1]

    // Recompile one large block per store. Keep both linked branches on
    // the next page so only a generation reset can evict their entries.
    let mem = FastTestMemory::new(BASE, 2, true);
    let mut body = [LDR; 64];
    body[0] = MOVZ;
    body[61] = 0x8b03_0084; // add x4, x4, x3
    body[62] = 0x1100_8000; // add w0, w0, #32 (increment MOVZ immediate)
    body[63] = 0xb900_0020; // str w0, [x1]
    let start = END - body.len() as u64 * 4;
    mem.write_words(start, &body);
    mem.write_words(END, &[0x1400_0001, 0x17ff_ffbf]); // b +4; b -260

    let mut state = CpuState {
        pc: start,
        ..Default::default()
    };
    state.regs[0] = u64::from(MOVZ);
    state.regs[1] = start;
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let budget = ROUNDS as usize * (body.len() + 2);
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, budget);
    assert!(matches!(exit, RunExit::BudgetExhausted), "{exit:?}");
    assert_eq!((ran, state.pc), (budget, start));

    let next = u64::from(MOVZ) + (ROUNDS << 5);
    assert_eq!(state.regs[0], next);
    assert_eq!(state.regs[2], (u64::from(LDR) << 32) | (next - 32));
    assert_eq!(state.regs[3], ROUNDS - 1);
    assert_eq!(state.regs[4], ROUNDS * (ROUNDS - 1) / 2);
    assert_eq!(mem.read_u64(start).unwrap(), (u64::from(LDR) << 32) | next);

    let stats = engine.stats();
    assert_eq!(stats.executed_instructions, budget as u64);
    assert!(stats.jit.native_enabled);
    assert!(stats.capacity_resets > 0, "{stats:?}");
    assert!(stats.jit.reserved_bytes <= 32 * 1024 * 1024);
    assert!(stats.jit.compiled_blocks > 2);
    assert_eq!(stats.cache.live_blocks, 2);
    assert_eq!(stats.cache.invalidations, ROUNDS);
    let generations = stats.capacity_resets + 1;
    assert_eq!(stats.cache.translations, ROUNDS + 2 * generations);
    // A failed publication runs once in the cache before the arena resets.
    assert_eq!(stats.cached_block_runs, stats.capacity_resets);
    // One body and one branch chain per round. The back branch needs its
    // own entry only on each generation's first miss. The last branch fits exactly.
    assert_eq!(
        stats.jit_entries + stats.cached_block_runs,
        2 * ROUNDS + generations
    );
}

#[test]
fn thumb_fault_preserves_it_condition_for_retry() {
    let mem = FastTestMemory::new(BASE, 1, false);
    mem.write_raw(BASE, &[0x08, 0x68, 0x00, 0xbe]); // ldr r0,[r1]; bkpt #0
    let mut state = CpuState::default();
    state.pc = BASE;
    state.thumb_mode = true;
    state.itstate = 0x08; // IT EQ, one instruction remaining
    state.nzcv = crate::state::Z_FLAG;
    state.regs[1] = END;
    let mut engine = ExecutionEngine::default();
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
    assert!(matches!(exit, RunExit::Fault { pc: BASE, .. }));
    assert_eq!((ran, state.pc, state.itstate), (0, BASE, 0x08));
    assert!(engine.stats().cached_block_runs > 0);

    mem.write_words(BASE + 16, &[42]);
    state.regs[1] = BASE + 16;
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, BASE + 2, 1);
    assert!(matches!(exit, RunExit::ReachedUntil));
    assert_eq!((ran, state.regs[0], state.itstate), (1, 42, 0));
}

#[test]
fn faulting_transfers_leave_registers_and_pc_uncommitted() {
    for (word, base, fault) in [
        (0xf840_8c20, END, END + 8),  // ldr x0, [x1, #8]!
        (0xf800_8c20, END, END + 8),  // str x0, [x1, #8]!
        (0xa9c1_0820, END - 24, END), // ldp x0, x2, [x1, #16]!
        (0xa981_0820, END - 24, END), // stp x0, x2, [x1, #16]!
        (0x29c1_0820, END - 12, END), // ldp w0, w2, [x1, #8]!
        (0x2981_0820, END - 12, END), // stp w0, w2, [x1, #8]!
        (0x69c1_0820, END - 12, END), // ldpsw x0, x2, [x1, #8]!
        (0xa9c1_7c20, END - 24, END), // ldp x0, xzr, [x1, #16]!
    ] {
        for_each_tier(|engine, mem, state| {
            mem.write_words(BASE, &[0xd503_201f, word]);
            state.regs[0] = 23;
            state.regs[1] = base;
            state.regs[2] = 42;
            let before = state.regs;
            let (exit, ran) = engine.run(state, mem, GuestArch::AArch64, BASE + 8, 2);
            assert!(
                matches!(exit, RunExit::Fault {
                pc, error: CpuError::MemoryFault { addr, .. }
            } if pc == BASE + 4 && addr == fault),
                "{exit:?}"
            );
            assert_eq!((ran, state.pc), (1, BASE + 4));
            assert_eq!(state.regs, before);
            if word == 0xa981_0820 {
                assert_eq!(mem.read_u64(END - 8).unwrap(), 23);
            }
            if word == 0x2981_0820 {
                assert_eq!(mem.read_u32(END - 4).unwrap(), 23);
            }
        });
    }
}

#[test]
fn native_a64_exclusive_and_lse_atomics_match_interpreter() {
    let data = BASE + PAGE_SIZE;
    let other = data + 16;
    // Exercise LDXR/STXR (success, cleared failure, address-mismatch failure),
    // CLREX, LDAXR/STLXR, and 64/32-bit LSE LDADD/LDCLR/LDEOR/LDSET/SWP.
    let program: &[u32] = &[
        0xc85f_7c02, // ldxr x2, [x0]            -> x2 = initial, excl = data
        0xc803_7c01, // stxr w3, x1, [x0]        -> success (w3 = 0), [data] = x1
        0xc804_7c06, // stxr w4, x6, [x0]        -> fail (w4 = 1, monitor already cleared)
        0xc85f_7c05, // ldxr x5, [x0]            -> x5 = x1, excl = data
        0xd503_3f5f, // clrex                    -> clear monitor
        0xc807_7c06, // stxr w7, x6, [x0]        -> fail (w7 = 1, cleared by clrex)
        0x885f_fc08, // ldaxr w8, [x0]           -> w8 = x1 as u32, excl = data
        0x8809_fe86, // stlxr w9, w6, [x20]      -> fail (w9 = 1, mismatched addr x20)
        0x885f_fc0a, // ldaxr w10, [x0]          -> reload excl = data
        0x880b_fc06, // stlxr w11, w6, [x0]      -> success (w11 = 0), [data] low32 = w6
        0xf826_000c, // ldadd x6, x12, [x0]
        0xf826_100d, // ldclr x6, x13, [x0]
        0xf826_200e, // ldeor x6, x14, [x0]
        0xf826_300f, // ldset x6, x15, [x0]
        0xf826_8010, // swp x6, x16, [x0]
        0xb826_0011, // ldadd w6, w17, [x0]
        0xd400_0021, // svc #1
    ];

    let mut initial = CpuState {
        pc: BASE,
        ..Default::default()
    };
    initial.regs[0] = data;
    initial.regs[1] = 0x1122_3344_5566_7788;
    initial.regs[6] = 0x0000_000f_00ff_0f05;
    initial.regs[20] = other;

    let setup_mem = || {
        let mut mem = FastTestMemory::new(BASE, 2, true);
        mem.space = Some(AddressSpaceId::fresh());
        mem.write_words(BASE, program);
        mem.write_u64(data, 0xaabb_ccdd_eeff_0011).unwrap();
        mem.write_u64(other, 0x9999_8888_7777_6666).unwrap();
        mem
    };

    // Tier-0 interpreter reference.
    let ref_mem = setup_mem();
    let mut ref_state = initial.clone();
    let mut ref_engine = ExecutionEngine::new(EngineConfig {
        enable_jit: false,
        jit_threshold: u32::MAX,
    });
    let (ref_exit, ref_ran) =
        ref_engine.run(&mut ref_state, &ref_mem, GuestArch::AArch64, u64::MAX, 0);
    assert!(matches!(ref_exit, RunExit::Svc { imm: 1, .. }));
    assert_eq!(ref_ran, program.len());

    // Tier-2 native JIT (warmed once to populate SoftTLB so the second run is 100% native fast-path).
    let mut jit_engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let warm_mem = setup_mem();
    let mut warm_state = initial.clone();
    let (warm_exit, _) =
        jit_engine.run(&mut warm_state, &warm_mem, GuestArch::AArch64, u64::MAX, 0);
    assert!(matches!(warm_exit, RunExit::Svc { imm: 1, .. }));

    // Re-run on the same address space with reset data so all SoftTLB entries hit natively.
    warm_mem.write_u64(data, 0xaabb_ccdd_eeff_0011).unwrap();
    warm_mem.write_u64(other, 0x9999_8888_7777_6666).unwrap();
    let before = jit_engine.stats();
    let mut jit_state = initial;
    let (jit_exit, jit_ran) =
        jit_engine.run(&mut jit_state, &warm_mem, GuestArch::AArch64, u64::MAX, 0);
    assert!(matches!(jit_exit, RunExit::Svc { imm: 1, .. }));
    assert_eq!(jit_ran, ref_ran);
    assert_cpu_eq(&jit_state, &ref_state, "exclusive + LSE atomics");
    assert_eq!(warm_mem.snapshot(), ref_mem.snapshot());
    if before.jit.native_enabled {
        assert_eq!(
            jit_engine.stats().helper_instructions,
            before.helper_instructions
        );
    }
}
