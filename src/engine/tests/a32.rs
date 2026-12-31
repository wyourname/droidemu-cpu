use super::*;

const BASE: u64 = 0x1_0000;
const DATA: u64 = BASE + PAGE_SIZE;
const END: u64 = BASE + PAGE_SIZE;

fn compiler() -> ExecutionEngine {
    ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    })
}

#[test]
fn arm_vfp_single_memory_keeps_register_selection_across_tiers() {
    let mut mem = FastTestMemory::new(BASE, 2, true);
    mem.space = Some(AddressSpaceId::fresh());
    mem.write_words(
        BASE,
        &[
            0xeeb1_1a04, // vmov.f32 s2, #5.0
            0xed81_1a00, // vstr s2, [r1]
            0xedd1_0a00, // vldr s1, [r1]
            0xedc1_0a01, // vstr s1, [r1, #4]
            0xedd1_fa01, // vldr s31, [r1, #4]
            0xedc1_fa02, // vstr s31, [r1, #8]
            0xef00_0042, // svc #0x42
        ],
    );
    for enable_jit in [false, true] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        for _ in 0..2 {
            mem.write_words(DATA, &[0; 3]);
            let mut state = CpuState {
                pc: BASE,
                nzcv: 0x9000_0000,
                fpsr: 0x0800_0410,
                ..Default::default()
            };
            for (index, value) in state.vregs.iter_mut().enumerate() {
                *value = [0x1234_5678_0000_0000 | index as u64, 0xfeed_face_dead_beef];
            }
            state.regs[1] = DATA;
            let expected_regs = state.regs;
            let mut expected_vregs = state.vregs;
            for reg in [1, 2, 31] {
                expected_vregs[reg][0] = 0x1234_5678_0000_0000 | u64::from(5.0f32.to_bits());
            }
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 7);
            assert!(
                matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 24),
                "{exit:?}"
            );
            assert_eq!(ran, 7);
            for offset in [0, 4, 8] {
                assert_eq!(
                    mem.read_u32(DATA + offset).expect("stored scalar"),
                    5.0f32.to_bits()
                );
            }
            assert_eq!(state.vregs, expected_vregs);
            assert_eq!(state.regs, expected_regs);
            assert_eq!((state.nzcv, state.fpsr), (0x9000_0000, 0x0800_0410));
        }
    }
}

#[test]
fn exchange_captures_lr_and_returns_in_the_callers_mode() {
    // BLX LR calls a function in the opposite mode. BX LR returns to SVC.
    for (thumb, caller, callee, link) in [
        (
            false,
            &[0xe12f_ff3e, 0xef00_0042][..],
            &[0x4770_460a][..],
            BASE + 4,
        ),
        (
            true,
            &[0xdf42_47f0][..],
            &[0xe1a0_2001, 0xe12f_ff1e][..],
            BASE + 3,
        ),
    ] {
        let mem = FastTestMemory::new(BASE, 2, true);
        mem.write_words(BASE, caller);
        mem.write_words(DATA, callee);
        let mut engine = compiler();
        let mut state = CpuState {
            pc: BASE,
            thumb_mode: thumb,
            ..Default::default()
        };
        state.regs[1] = 0x8123_4567;
        state.regs[14] = DATA | u64::from(!thumb);
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 4);
        assert!(
            matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == link & !1),
            "{exit:?}"
        );
        assert_eq!(
            (ran, state.regs[2], state.regs[14], state.thumb_mode),
            (4, 0x8123_4567, link, thumb)
        );
        if engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 4);
        }
    }
}

#[test]
fn it_load_fault_retries_without_advancing_or_touching_the_else_arm() {
    let mem = FastTestMemory::new(BASE, 2, true);
    // ITE EQ; LDREQ r0,[r1]; MOVNE r0,r2; SVC #0x42
    mem.write_words(BASE, &[0x6808_bf0c, 0xdf42_4610]);
    mem.write_u32(DATA, 42).unwrap();
    for equal in [true, false] {
        let mut engine = compiler();
        let mut state = CpuState::default();
        state.pc = BASE;
        state.thumb_mode = true;
        state.nzcv = if equal { crate::state::Z_FLAG } else { 0 };
        state.regs[2] = 7;
        if equal {
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 4);
            assert!(
                matches!(exit, RunExit::Fault { pc, error: CpuError::MemoryFault { addr: 0, .. } } if pc == BASE + 2),
                "{exit:?}"
            );
            assert_eq!((ran, state.itstate, state.regs[0]), (1, 0x0c, 0));
            state.regs[1] = DATA;
        }
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 4);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
        assert_eq!(ran, if equal { 3 } else { 4 });
        assert_eq!(
            (state.regs[0], state.itstate),
            (if equal { 42 } else { 7 }, 0)
        );
        if engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 4);
        }
    }
}

#[test]
fn predicated_store_to_code_commits_it_before_retranslation() {
    let mem = FastTestMemory::new(BASE, 1, true);
    // IT EQ; STREQ r0,[r1]; SVC #1
    mem.write_words(BASE, &[0x6008_bf08, 0x0000_df01]);
    let mut state = CpuState::default();
    state.pc = BASE;
    state.thumb_mode = true;
    state.nzcv = crate::state::Z_FLAG;
    state.regs[0] = 0xdf42;
    state.regs[1] = BASE + 4;
    let mut engine = compiler();
    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 3);
    assert!(
        matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 4),
        "{exit:?}"
    );
    assert_eq!((ran, state.itstate), (3, 0));
    assert_eq!(engine.stats().cache.invalidations, 2);
    if engine.stats().jit.native_enabled {
        assert_eq!(engine.stats().native_instructions, 3);
    }
}

#[test]
fn arm32_immediate_transfers_preserve_typed_addressing_semantics() {
    let code = [
        0xe5b1_000c, // ldr r0, [r1, #12]!
        0xe523_2014, // str r2, [r3, #-20]!
        0xe415_4007, // ldr r4, [r5], #-7
        0xe4c7_600d, // strb r6, [r7], #13
        0xef00_0042, // svc #0x42
    ];
    let data = DATA + 128;
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_words(BASE, &code);
    mem.write_u32(data + 12, 0x1122_3344).unwrap();
    mem.write_u32(data + 80, 0x5566_7788).unwrap();

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = data;
        state.regs[2] = 0xaabb_ccdd;
        state.regs[3] = data + 64;
        state.regs[5] = data + 80;
        state.regs[6] = 0x1234_5678;
        state.regs[7] = data + 100;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 5);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
        assert_eq!(ran, 5);
        assert_eq!(state.regs[0], 0x1122_3344);
        assert_eq!(state.regs[1], data + 12);
        assert_eq!(state.regs[3], data + 44);
        assert_eq!(state.regs[4], 0x5566_7788);
        assert_eq!(state.regs[5], data + 73);
        assert_eq!(state.regs[7], data + 113);
        assert_eq!(mem.read_u32(data + 44).unwrap(), 0xaabb_ccdd);
        assert_eq!(mem.read_u8(data + 100).unwrap(), 0x78);
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 5);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn thumb32_immediate_transfers_share_typed_addressing_semantics() {
    let code = [
        0x51, 0xf8, 0x0c, 0x0f, // ldr r0, [r1, #12]!
        0x43, 0xf8, 0x14, 0x2d, // str r2, [r3, #-20]!
        0x55, 0xf8, 0x07, 0x49, // ldr r4, [r5], #-7
        0x07, 0xf8, 0x0d, 0x6b, // strb r6, [r7], #13
        0x42, 0xdf, // svc #0x42
    ];
    let data = DATA + 128;
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_raw(BASE, &code);
    mem.write_u32(data + 12, 0x1122_3344).unwrap();
    mem.write_u32(data + 80, 0x5566_7788).unwrap();

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            thumb_mode: true,
            ..Default::default()
        };
        state.regs[1] = data;
        state.regs[2] = 0xaabb_ccdd;
        state.regs[3] = data + 64;
        state.regs[5] = data + 80;
        state.regs[6] = 0x1234_5678;
        state.regs[7] = data + 100;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 5);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
        assert_eq!(ran, 5);
        assert_eq!(state.regs[0], 0x1122_3344);
        assert_eq!(state.regs[1], data + 12);
        assert_eq!(state.regs[3], data + 44);
        assert_eq!(state.regs[4], 0x5566_7788);
        assert_eq!(state.regs[5], data + 73);
        assert_eq!(state.regs[7], data + 113);
        assert_eq!(mem.read_u32(data + 44).unwrap(), 0xaabb_ccdd);
        assert_eq!(mem.read_u8(data + 100).unwrap(), 0x78);
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 5);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn arm32_register_offset_transfers_match_interpreter() {
    let code = [
        0xe791_0102, // ldr r0, [r1, r2, lsl #2]
        0xe764_30a5, // strb r3, [r4, -r5, lsr #1]!
        0xe097_60b8, // ldrh r6, [r7], r8
        0xe19a_90db, // ldrsb r9, [r10, r11]
        0xef00_0042, // svc #0x42
    ];
    let data = DATA + 128;
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_words(BASE, &code);
    mem.write_u32(data + 12, 0x1122_3344).unwrap();
    mem.write_u16(data + 80, 0x7788).unwrap();
    mem.write_u8(data + 100, 0x80).unwrap();

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = data;
        state.regs[2] = 3;
        state.regs[3] = 0xaabb_ccdd;
        state.regs[4] = data + 64;
        state.regs[5] = 8;
        state.regs[7] = data + 80;
        state.regs[8] = 2;
        state.regs[10] = data + 100;
        state.regs[11] = 0;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 5);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
        assert_eq!(ran, 5);
        assert_eq!(
            (
                state.regs[0],
                state.regs[4],
                state.regs[6],
                state.regs[7],
                state.regs[9],
            ),
            (0x1122_3344, data + 60, 0x7788, data + 82, 0xffff_ff80),
        );
        assert_eq!(mem.read_u8(data + 60).unwrap(), 0xdd);
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 5);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn thumb32_register_offset_transfers_match_interpreter() {
    let code = [
        0x51, 0xf8, 0x22, 0x00, // ldr.w r0, [r1, r2, lsl #2]
        0x04, 0xf8, 0x15, 0x30, // strb.w r3, [r4, r5, lsl #1]
        0x37, 0xf8, 0x08, 0x60, // ldrh.w r6, [r7, r8]
        0x1a, 0xf9, 0x0b, 0x90, // ldrsb.w r9, [r10, r11]
        0x42, 0xdf, // svc #0x42
    ];
    let data = DATA + 128;
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_raw(BASE, &code);
    mem.write_u32(data + 12, 0x1122_3344).unwrap();
    mem.write_u16(data + 82, 0x7788).unwrap();
    mem.write_u8(data + 100, 0x80).unwrap();

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            thumb_mode: true,
            ..Default::default()
        };
        state.regs[1] = data;
        state.regs[2] = 3;
        state.regs[3] = 0xaabb_ccdd;
        state.regs[4] = data + 60;
        state.regs[5] = 8;
        state.regs[7] = data + 80;
        state.regs[8] = 2;
        state.regs[10] = data + 100;
        state.regs[11] = 0;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 5);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
        assert_eq!(ran, 5);
        assert_eq!(
            (
                state.regs[0],
                state.regs[4],
                state.regs[6],
                state.regs[7],
                state.regs[9],
            ),
            (0x1122_3344, data + 60, 0x7788, data + 80, 0xffff_ff80),
        );
        assert_eq!(mem.read_u8(data + 76).unwrap(), 0xdd);
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 5);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn arm32_multiple_store_commits_all_elements_before_smc_exit() {
    let mem = FastTestMemory::new(BASE, 1, true);
    // stmia r1!, {r2, r3}; the store replaces the next two instructions.
    mem.write_words(BASE, &[0xe8a1_000c, 0xe3a0_0001, 0xef00_0042, 0xef00_0000]);

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = BASE + 4;
        state.regs[2] = 0xe3a0_0007;
        state.regs[3] = 0xef00_0042;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 3);
        assert!(
            matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 8),
            "{exit:?}"
        );
        assert_eq!((ran, state.regs[0], state.regs[1]), (3, 7, BASE + 12));
        assert_eq!(mem.read_u32(BASE + 4).unwrap(), 0xe3a0_0007);
        assert_eq!(mem.read_u32(BASE + 8).unwrap(), 0xef00_0042);
        if enable_jit && engine.stats().jit.native_enabled {
            assert!(engine.stats().cache.invalidations > 0);
        }
    }
}

#[test]
fn arm32_preindexed_fault_does_not_commit_writeback() {
    let mem = FastTestMemory::new(BASE, 1, true);
    mem.write_words(BASE, &[0xe5b1_0004, 0xef00_0042]); // ldr r0,[r1,#4]!; svc
    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = END - 4;
        let before = state.regs[1];
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
        assert!(
            matches!(exit, RunExit::Fault { pc, .. } if pc == BASE),
            "{exit:?}"
        );
        assert_eq!((ran, state.pc, state.regs[1]), (0, BASE, before));
    }
}

#[test]
fn arm32_sparse_multiple_transfers_cover_cold_hot_and_page_boundaries() {
    for (pre, up, offset) in [
        (false, true, 0i32),
        (true, true, 4),
        (false, false, -8),
        (true, false, -12),
    ] {
        for writeback in [false, true] {
            for load in [false, true] {
                for address in [DATA + 32, DATA + 33, DATA + PAGE_SIZE - 4] {
                    for fast_pages in [false, true] {
                        for enable_jit in [false, true] {
                            let mut mem = FastTestMemory::new(BASE, 3, fast_pages);
                            mem.space = Some(AddressSpaceId::fresh());
                            // Sparse {r4, r8, r12}: memory is packed, not indexed by register.
                            let word = 0xe801_1110
                                | (u32::from(pre) << 24)
                                | (u32::from(up) << 23)
                                | (u32::from(writeback) << 21)
                                | (u32::from(load) << 20);
                            mem.write_words(BASE, &[word, 0xef00_0042]);
                            let mut engine = ExecutionEngine::new(EngineConfig {
                                enable_jit,
                                jit_threshold: 0,
                            });
                            for round in 0..2 {
                                let values = [0x8123_4567 + round, 0x7654_3210, 0xfedc_ba98];
                                mem.write_u32(address - 4, 0xa5a5_a5a5).unwrap();
                                mem.write_u32(address + 12, 0x5a5a_5a5a).unwrap();
                                let mut state = CpuState {
                                    pc: BASE,
                                    nzcv: 0xa000_0000,
                                    ..Default::default()
                                };
                                let base = address.wrapping_add_signed(-i64::from(offset));
                                state.regs[1] = base;
                                for (element, reg) in [4, 8, 12].into_iter().enumerate() {
                                    state.regs[reg] =
                                        if load { 0 } else { u64::from(values[element]) };
                                    mem.write_u32(
                                        address + element as u64 * 4,
                                        if load { values[element] } else { 0 },
                                    )
                                    .unwrap();
                                }
                                let (exit, ran) =
                                    engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                                assert!(
                                    matches!(exit, RunExit::Svc { pc, imm: 0x42 }
                                    if pc == BASE + 4),
                                    "{exit:?} word={word:x}"
                                );
                                assert_eq!((ran, state.nzcv), (2, 0xa000_0000));
                                let expected_base = if writeback {
                                    base.wrapping_add_signed(if up { 12 } else { -12 })
                                } else {
                                    base
                                };
                                assert_eq!(state.regs[1], expected_base);
                                for (element, reg) in [4, 8, 12].into_iter().enumerate() {
                                    assert_eq!(state.regs[reg], u64::from(values[element]));
                                    assert_eq!(
                                        mem.read_u32(address + element as u64 * 4).unwrap(),
                                        values[element]
                                    );
                                }
                                assert_eq!(mem.read_u32(address - 4).unwrap(), 0xa5a5_a5a5);
                                assert_eq!(mem.read_u32(address + 12).unwrap(), 0x5a5a_5a5a);
                                if cfg!(feature = "jit")
                                    && fast_pages
                                    && address < DATA + PAGE_SIZE - 12
                                {
                                    // The next round hits the whole-span guard, not just native slow code.
                                    assert!(
                                        engine
                                            .tlb
                                            .lookup(
                                                address,
                                                12,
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
}

#[test]
fn arm32_multiple_transfer_start_address_wraps_before_tlb_probe() {
    for (mapping, pc, base, address, word, writeback) in [
        (0, PAGE_SIZE, 0xffff_fffc, 0, 0xe9a1_1110, 8),
        (
            0xffff_e000,
            0xffff_e000,
            0,
            0xffff_fff4,
            0xe921_1110,
            0xffff_fff4,
        ),
    ] {
        for load in [false, true] {
            for enable_jit in [false, true] {
                let mut mem = FastTestMemory::new(mapping, 2, true);
                mem.space = Some(AddressSpaceId::fresh());
                mem.write_words(pc, &[word | (u32::from(load) << 20), 0xef00_0042]);
                let mut engine = ExecutionEngine::new(EngineConfig {
                    enable_jit,
                    jit_threshold: 0,
                });
                for round in 0..2 {
                    let mut state = CpuState {
                        pc,
                        ..Default::default()
                    };
                    state.regs[1] = base;
                    for (element, reg) in [4, 8, 12].into_iter().enumerate() {
                        let value = 100 + element as u32 + round;
                        state.regs[reg] = if load { 0 } else { u64::from(value) };
                        mem.write_u32(address + element as u64 * 4, if load { value } else { 0 })
                            .unwrap();
                    }
                    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                    assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
                    assert_eq!((ran, state.pc, state.regs[1]), (2, pc + 4, writeback));
                    for (element, reg) in [4, 8, 12].into_iter().enumerate() {
                        let value = 100 + element as u32 + round;
                        assert_eq!(state.regs[reg], u64::from(value));
                        assert_eq!(mem.read_u32(address + element as u64 * 4).unwrap(), value);
                    }
                    if cfg!(feature = "jit") {
                        assert!(
                            engine
                                .tlb
                                .lookup(
                                    address,
                                    12,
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
                }
            }
        }
    }
}

#[test]
fn arm32_multiple_transfers_match_interpreter() {
    let code = [
        0xe92d_0030, // stmdb sp!, {r4, r5}
        0xe8bd_0030, // ldmia sp!, {r4, r5}
        0xef00_0042, // svc #0x42
    ];
    let stack = DATA + 8;
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_words(BASE, &code);

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            sp: stack,
            ..Default::default()
        };
        state.regs[4] = 0x1122_3344;
        state.regs[5] = 0x5566_7788;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 3);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
        assert_eq!(
            (ran, state.sp, state.regs[4], state.regs[5]),
            (3, stack, 0x1122_3344, 0x5566_7788)
        );
        assert_eq!(mem.read_u32(DATA).unwrap(), 0x1122_3344);
        assert_eq!(mem.read_u32(DATA + 4).unwrap(), 0x5566_7788);
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 3);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn thumb_push_pop_pc_updates_mode_and_dispatches() {
    let mem = FastTestMemory::new(BASE, 2, true);
    mem.write_raw(BASE, &[0x30, 0xb5, 0x30, 0xbd]); // push/pop {r4, r5, lr/pc}
    mem.write_raw(BASE + 8, &[0x42, 0xdf]); // svc #0x42
    let stack = DATA + 12;

    for enable_jit in [false, true] {
        let mut state = CpuState {
            pc: BASE,
            thumb_mode: true,
            sp: stack,
            ..Default::default()
        };
        state.regs[4] = 0x1122_3344;
        state.regs[5] = 0x5566_7788;
        state.regs[14] = (BASE + 8) | 1;
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 3);
        assert!(
            matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 8),
            "{exit:?}"
        );
        assert_eq!(
            (
                ran,
                state.pc,
                state.thumb_mode,
                state.sp,
                state.regs[4],
                state.regs[5]
            ),
            (3, BASE + 8, true, stack, 0x1122_3344, 0x5566_7788)
        );
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 3);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn arm32_multiple_transfer_fault_commits_prior_elements_only() {
    for (word, store) in [(0xe8b1_0030, false), (0xe8a1_0030, true)] {
        let mem = FastTestMemory::new(BASE, 1, true);
        mem.write_words(BASE, &[word, 0xef00_0042]);
        for enable_jit in [false, true] {
            let mut state = CpuState {
                pc: BASE,
                ..Default::default()
            };
            state.regs[1] = END - 4;
            state.regs[4] = 0x1122_3344;
            state.regs[5] = 0x5566_7788;
            let before_base = state.regs[1];
            let before_r5 = state.regs[5];
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit,
                jit_threshold: 0,
            });
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
            assert!(
                matches!(exit, RunExit::Fault { pc, error: CpuError::MemoryFault { addr, .. } }
                    if pc == BASE && addr == END),
                "{exit:?}"
            );
            assert_eq!(
                (ran, state.pc, state.regs[1], state.regs[5]),
                (0, BASE, before_base, before_r5)
            );
            if store {
                assert_eq!(mem.read_u32(END - 4).unwrap(), 0x1122_3344);
            } else {
                assert_eq!(state.regs[4], 0);
            }
        }
    }
}

#[test]
fn thumb16_ldmia_writeback_matches_base_membership() {
    // 0xcb29 = `ldm r3, {r0, r3, r5}` (rn in list -> no writeback; r5 still reads from old base)
    // 0xc806 = `ldm r0!, {r1, r2}` (rn not in list -> writeback updates r0 by +8)
    for (inst, base_reg, expected_regs, expected_base) in [
        (
            0xcb29u16,
            3usize,
            [(0usize, 0x1111_2222u64), (3, 0x3333_4444), (5, 0x5555_6666)],
            0x3333_4444u64,
        ),
        (
            0xc806u16,
            0usize,
            [(1usize, 0x1111_2222u64), (2, 0x3333_4444), (0, DATA + 8)],
            DATA + 8,
        ),
    ] {
        let mut mem = FastTestMemory::new(BASE, 2, true);
        mem.space = Some(AddressSpaceId::fresh());
        let mut code = Vec::with_capacity(4);
        code.extend_from_slice(&inst.to_le_bytes());
        code.extend_from_slice(&0xdf42u16.to_le_bytes()); // svc #0x42
        mem.write_raw(BASE, &code);
        mem.write_u32(DATA, 0x1111_2222).unwrap();
        mem.write_u32(DATA + 4, 0x3333_4444).unwrap();
        mem.write_u32(DATA + 8, 0x5555_6666).unwrap();

        for enable_jit in [false, true] {
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit,
                jit_threshold: 0,
            });
            // Two rounds exercise both cold slow-path and warm TLB fast-path under JIT.
            for _ in 0..2 {
                let mut state = CpuState {
                    pc: BASE,
                    thumb_mode: true,
                    ..Default::default()
                };
                state.regs[base_reg] = DATA;
                let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                assert!(
                    matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 2),
                    "{exit:?}"
                );
                assert_eq!(
                    (ran, state.pc, state.regs[base_reg]),
                    (2, BASE + 2, expected_base)
                );
                for (reg, expected) in expected_regs {
                    assert_eq!(state.regs[reg], expected, "inst={inst:#06x} reg=r{reg}");
                }
            }
            if enable_jit && engine.stats().jit.native_enabled {
                assert_eq!(engine.stats().native_instructions, 4);
                assert_eq!(engine.stats().helper_instructions, 0);
            }
        }
    }
}

#[test]
fn arm32_signed_loads_zero_extend_32bit_result_across_tiers() {
    // LDRSB r0, [r4]; LDRSH r1, [r4, #2]; LDRSB r2, [r4, r5]; LDRSH r3, [r4, r6]; SVC #0x42
    let code = [
        0xe1d4_00d0u32,
        0xe1d4_10f2,
        0xe194_20d5,
        0xe194_30f6,
        0xef00_0042,
    ];
    let mut mem = FastTestMemory::new(BASE, 2, true);
    mem.space = Some(AddressSpaceId::fresh());
    mem.write_words(BASE, &code);
    // bytes at DATA: [0x80, 0x00, 0x81, 0x80] -> sb=-128 (0xffffff80), sh=-32639 (0xffff8081)
    mem.write_u32(DATA, 0x8081_0080).unwrap();

    for enable_jit in [false, true] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        for _ in 0..2 {
            let mut state = CpuState {
                pc: BASE,
                ..Default::default()
            };
            state.regs[4] = DATA;
            state.regs[5] = 0;
            state.regs[6] = 2;
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 5);
            assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
            assert_eq!(ran, 5);
            assert_eq!(state.regs[0], 0x0000_0000_ffff_ff80);
            assert_eq!(state.regs[1], 0x0000_0000_ffff_8081);
            assert_eq!(state.regs[2], 0x0000_0000_ffff_ff80);
            assert_eq!(state.regs[3], 0x0000_0000_ffff_8081);
        }
        if enable_jit && engine.stats().jit.native_enabled {
            assert_eq!(engine.stats().native_instructions, 10);
            assert_eq!(engine.stats().helper_instructions, 0);
        }
    }
}

#[test]
fn single_lane_structures_preserve_neighbors_on_unaligned_and_cross_page_accesses() {
    // VLD4.8 {d0-d3[0]}, VLD4.16 {d4,d6,d8,d10[2]}, VLD4.32 {d4,d6,d8,d10[1]}.
    // Every encoding has [r1]! and no alignment hint; clearing L selects VST4.
    for (arm, thumb, vd, stride, element_bytes, lane) in [
        (0xf4a1_030du32, 0xf9a1_030d, 0, 1, 1, 0),
        (0xf4a1_47ad, 0xf9a1_47ad, 4, 2, 2, 2),
        (0xf4a1_4bcd, 0xf9a1_4bcd, 4, 2, 4, 1),
    ] {
        for (thumb_mode, load) in [(false, true), (false, false), (true, true), (true, false)] {
            let encoding = if thumb_mode { thumb } else { arm };
            let encoding = if load {
                encoding
            } else {
                encoding & !(1 << 21)
            };
            for (enable_jit, fast_pages) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let mut mem = FastTestMemory::new(BASE, 3, fast_pages);
                mem.space = Some(AddressSpaceId::fresh());
                if thumb_mode {
                    mem.write_raw(BASE, &((encoding >> 16) as u16).to_le_bytes());
                    mem.write_raw(BASE + 2, &(encoding as u16).to_le_bytes());
                    mem.write_raw(BASE + 4, &0xdf42u16.to_le_bytes());
                } else {
                    mem.write_words(BASE, &[encoding, 0xef00_0042]);
                }
                let mut engine = ExecutionEngine::new(EngineConfig {
                    enable_jit,
                    jit_threshold: 0,
                });
                let transfer_size = 4 * element_bytes;
                let payload = (1..=transfer_size as u8).collect::<Vec<_>>();
                for address in [DATA + 3, DATA + PAGE_SIZE - 3] {
                    for _ in 0..2 {
                        mem.write_raw(address - 1, &[0xa5; 18]);
                        if load {
                            mem.write_raw(address, &payload);
                        }
                        let mut expected_memory = mem.snapshot();
                        let mut state = CpuState {
                            pc: BASE,
                            thumb_mode,
                            sp: 0x9000,
                            nzcv: 0xa000_0000,
                            fpcr: 0x0140_0000,
                            fpsr: 0x0800_0011,
                            ..Default::default()
                        };
                        state.regs[1] = address;
                        for (reg, value) in state.vregs.iter_mut().enumerate() {
                            *value = [0x8877_6655_4433_2210 ^ reg as u64, 0xfedc_ba98_7654_3210];
                        }
                        let mut expected_regs = state.regs;
                        expected_regs[1] += transfer_size as u64;
                        let mut expected_vregs = state.vregs;
                        for structure in 0..4 {
                            let physical = vd + structure * stride;
                            let mut bytes = expected_vregs[physical][0].to_le_bytes();
                            let lane_bytes =
                                &mut bytes[lane * element_bytes..(lane + 1) * element_bytes];
                            if load {
                                lane_bytes.copy_from_slice(
                                    &payload[structure * element_bytes
                                        ..(structure + 1) * element_bytes],
                                );
                                expected_vregs[physical][0] = u64::from_le_bytes(bytes);
                            } else {
                                let offset = (address - BASE) as usize + structure * element_bytes;
                                expected_memory[offset..offset + element_bytes]
                                    .copy_from_slice(lane_bytes);
                            }
                        }

                        let (exit, ran) =
                            engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                        assert!(
                            matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 4),
                            "{exit:?}"
                        );
                        assert_eq!(
                            (ran, state.pc, state.thumb_mode, state.sp),
                            (2, BASE + 4, thumb_mode, 0x9000)
                        );
                        assert_eq!(state.regs, expected_regs);
                        assert_eq!(state.vregs, expected_vregs, "encoding={encoding:#010x}");
                        assert_eq!(
                            (state.nzcv, state.fpcr, state.fpsr),
                            (0xa000_0000, 0x0140_0000, 0x0800_0011)
                        );
                        assert_eq!(mem.snapshot(), expected_memory);
                    }
                }
            }
        }
    }
}

#[test]
fn faulting_single_lane_structures_do_not_commit_registers_or_writeback() {
    for (arm, thumb) in [
        (0xf4a1_030du32, 0xf9a1_030d),
        (0xf4a1_47ad, 0xf9a1_47ad),
        (0xf4a1_4bcd, 0xf9a1_4bcd),
    ] {
        for (thumb_mode, load) in [(false, true), (false, false), (true, true), (true, false)] {
            let encoding = if thumb_mode { thumb } else { arm };
            let encoding = if load {
                encoding
            } else {
                encoding & !(1 << 21)
            };
            for (enable_jit, fast_pages) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let mut mem = FastTestMemory::new(BASE, 2, fast_pages);
                mem.space = Some(AddressSpaceId::fresh());
                if thumb_mode {
                    mem.write_raw(BASE, &((encoding >> 16) as u16).to_le_bytes());
                    mem.write_raw(BASE + 2, &(encoding as u16).to_le_bytes());
                    mem.write_raw(BASE + 4, &0xdf42u16.to_le_bytes());
                } else {
                    mem.write_words(BASE, &[encoding, 0xef00_0042]);
                }
                let address = BASE + 2 * PAGE_SIZE - 3;
                mem.write_raw(address, &[0x11, 0x22, 0x33]);
                let before_memory = mem.snapshot();
                let mut engine = ExecutionEngine::new(EngineConfig {
                    enable_jit,
                    jit_threshold: 0,
                });
                let mut state = CpuState {
                    pc: BASE,
                    thumb_mode,
                    itstate: if thumb_mode { 0x08 } else { 0 },
                    sp: 0x9000,
                    nzcv: crate::state::Z_FLAG,
                    fpcr: 0x0140_0000,
                    fpsr: 0x0800_0011,
                    vregs: [[0x8877_6655_4433_2210, 0xfedc_ba98_7654_3210]; 32],
                    ..Default::default()
                };
                state.regs[1] = address;
                let before_regs = state.regs;
                let before_vregs = state.vregs;
                let before_flags = (state.nzcv, state.fpcr, state.fpsr, state.itstate);
                for _ in 0..2 {
                    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                    assert!(
                        matches!(exit, RunExit::Fault { pc, error: CpuError::MemoryFault { addr, .. } }
                            if pc == BASE && addr == address),
                        "{exit:?}"
                    );
                    assert_eq!(
                        (ran, state.pc, state.thumb_mode, state.sp),
                        (0, BASE, thumb_mode, 0x9000)
                    );
                    assert_eq!(state.regs, before_regs);
                    assert_eq!(state.vregs, before_vregs);
                    assert_eq!(
                        (state.nzcv, state.fpcr, state.fpsr, state.itstate),
                        before_flags
                    );
                    // This existing callback validates the whole byte range before writing.
                    assert_eq!(mem.snapshot(), before_memory);
                }
            }
        }
    }
}

#[test]
fn cpsr_extra_survives_arm_thumb_native_alu_flag_writes() {
    for (thumb_mode, code, svc_pc) in [
        (false, &[0xe290_0001, 0xef00_0042][..], BASE + 4), // adds r0,r0,#1; svc
        (true, &[0xdf42_3001][..], BASE + 2),               // adds r0,#1; svc
    ] {
        let mut mem = FastTestMemory::new(BASE, 1, true);
        mem.space = Some(AddressSpaceId::fresh());
        mem.write_words(BASE, code);
        for enable_jit in [false, true] {
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit,
                jit_threshold: 0,
            });
            for _ in 0..2 {
                let mut state = CpuState {
                    pc: BASE,
                    ..Default::default()
                };
                state.write_cpsr(0xa80a_0010 | if thumb_mode { 0x20 } else { 0 });
                state.regs[0] = u64::from(u32::MAX);
                let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                assert!(
                    matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == svc_pc),
                    "{exit:?}"
                );
                assert_eq!((ran, state.regs[0], state.nzcv), (2, 0, 0x6000_0000));
                assert_eq!(
                    state.read_cpsr(),
                    0x680a_0010 | if thumb_mode { 0x20 } else { 0 }
                );
                assert_eq!(state.cpsr_extra, 0x080a_0010);
            }
            if enable_jit && engine.stats().jit.native_enabled {
                assert_eq!(engine.stats().native_instructions, 4);
            }
        }
    }
}

#[test]
fn cpsr_mrs_reads_preserved_q_ge_and_control_after_alu() {
    let mem = FastTestMemory::new(BASE, 1, true);
    mem.write_words(
        BASE,
        &[
            0xe290_0001, // adds r0,r0,#1
            0xe10f_3000, // mrs r3,cpsr
            0xef00_0042, // svc #0x42
        ],
    );
    for enable_jit in [false, true] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        for _ in 0..2 {
            let mut state = CpuState {
                pc: BASE,
                ..Default::default()
            };
            state.write_cpsr(0xa80a_0010);
            state.regs[0] = u64::from(u32::MAX);
            let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 3);
            assert!(
                matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == BASE + 8),
                "{exit:?}"
            );
            assert_eq!((ran, state.regs[0], state.regs[3]), (3, 0, 0x680a_0010));
            assert_eq!(state.read_cpsr(), 0x680a_0010);
        }
    }
}

#[test]
fn media_parallel_results_and_ge_feed_sel_in_arm_and_thumb() {
    // LLVM encodings for Rd=R3, Rn=R1, Rm=R2. Expected packed results and GE
    // are independent of the decoder. Saturating/halving forms retain GE=0xa.
    let cases = [
        // ADD16, ASX, SAX, SUB16, ADD8, SUB8 in each signed/unsigned mode.
        (0xe611_3f12, 0xfa91_f302u32, 0x8000_0000, 3),
        (0xe611_3f32, 0xfaa1_f302, 0x01fd_7fff, 3),
        (0xe611_3f52, 0xfae1_f302, 0xffff_7e03, 3),
        (0xe611_3f72, 0xfad1_f302, 0x81fc_fe02, 3),
        (0xe611_3f92, 0xfa81_f302, 0x7f00_ff00, 5),
        (0xe611_3ff2, 0xfac1_f302, 0x81fc_ff02, 3),
        (0xe621_3f12, 0xfa91_f312, 0x8000_0000, 10),
        (0xe621_3f32, 0xfaa1_f312, 0x8000_7fff, 10),
        (0xe621_3f52, 0xfae1_f312, 0xffff_7e03, 10),
        (0xe621_3f72, 0xfad1_f312, 0x81fc_7fff, 10),
        (0xe621_3f92, 0xfa81_f312, 0x8000_ff00, 10),
        (0xe621_3ff2, 0xfac1_f312, 0x81fc_7f02, 10),
        (0xe631_3f12, 0xfa91_f322, 0xc000_0000, 10),
        (0xe631_3f32, 0xfaa1_f322, 0x80fe_3fff, 10),
        (0xe631_3f52, 0xfae1_f322, 0xffff_3f01, 10),
        (0xe631_3f72, 0xfad1_f322, 0xc0fe_7f01, 10),
        (0xe631_3f92, 0xfa81_f322, 0xbf00_ff00, 10),
        (0xe631_3ff2, 0xfac1_f322, 0xc0fe_7f01, 10),
        (0xe651_3f12, 0xfa91_f342, 0x8000_0000, 15),
        (0xe651_3f32, 0xfaa1_f342, 0x01fd_7fff, 12),
        (0xe651_3f52, 0xfae1_f342, 0xffff_7e03, 3),
        (0xe651_3f72, 0xfad1_f342, 0x81fc_fe02, 0),
        (0xe651_3f92, 0xfa81_f342, 0x7f00_ff00, 13),
        (0xe651_3ff2, 0xfac1_f342, 0x81fc_ff02, 4),
        (0xe661_3f12, 0xfa91_f352, 0xffff_ffff, 10),
        (0xe661_3f32, 0xfaa1_f352, 0xffff_0000, 10),
        (0xe661_3f52, 0xfae1_f352, 0x0000_ffff, 10),
        (0xe661_3f72, 0xfad1_f352, 0, 10),
        (0xe661_3f92, 0xfa81_f352, 0xffff_ffff, 10),
        (0xe661_3ff2, 0xfac1_f352, 0x00fc_0000, 10),
        (0xe671_3f12, 0xfa91_f362, 0xc000_8000, 10),
        (0xe671_3f32, 0xfaa1_f362, 0x80fe_bfff, 10),
        (0xe671_3f52, 0xfae1_f362, 0xffff_bf01, 10),
        (0xe671_3f72, 0xfad1_f362, 0xc0fe_ff01, 10),
        (0xe671_3f92, 0xfa81_f362, 0xbf80_7f80, 10),
        (0xe671_3ff2, 0xfac1_f362, 0xc07e_ff81, 10),
    ];
    for thumb in [false, true] {
        let mut mem = FastTestMemory::new(BASE, 1, true);
        mem.space = Some(AddressSpaceId::fresh());
        for (index, &(arm, wide, _, _)) in cases.iter().enumerate() {
            let pc = BASE + index as u64 * 12;
            // SEL r4,r5,r6; SVC #0x42. T32 fetches the high halfword first.
            if thumb {
                mem.write_words(pc, &[wide.rotate_left(16), 0xf486_faa5, 0xdf42]);
            } else {
                mem.write_words(pc, &[arm, 0xe685_4fb6, 0xef00_0042]);
            }
        }
        let original = mem.snapshot();
        for enable_jit in [false, true] {
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit,
                jit_threshold: 0,
            });
            for (index, &(arm, wide, packed, ge)) in cases.iter().enumerate() {
                let pc = BASE + index as u64 * 12;
                let opcode = if thumb { wide } else { arm };
                let selected = match ge {
                    0 => 0xaabb_ccdd,
                    3 => 0xaabb_3344,
                    4 => 0xaa22_ccdd,
                    5 => 0xaa22_cc44,
                    10 => 0x11bb_33dd,
                    12 => 0x1122_ccdd,
                    13 => 0x1122_cc44,
                    15 => 0x1122_3344,
                    _ => unreachable!("unexpected GE fixture"),
                };
                for q in [0, 1 << 27] {
                    let mut state = CpuState {
                        pc,
                        ..Default::default()
                    };
                    let status = 0xa000_0010 | q | (u32::from(thumb) << 5);
                    state.write_cpsr(status | 0x000a_0000);
                    state.regs[1] = 0x80fe_7f01;
                    state.regs[2] = 0xff02_80ff;
                    state.regs[5] = 0x1122_3344;
                    state.regs[6] = 0xaabb_ccdd;
                    let mut expected = state.regs;
                    expected[3] = packed;
                    expected[4] = selected;
                    let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 3);
                    assert!(
                        matches!(exit, RunExit::Svc { imm: 0x42, .. }),
                        "{opcode:#x}: {exit:?}"
                    );
                    assert_eq!((ran, state.pc), (3, pc + 8), "{opcode:#x}");
                    assert_eq!(state.regs, expected, "{opcode:#x}");
                    assert_eq!(state.read_cpsr(), status | (ge << 16), "{opcode:#x}");
                }
            }
            assert_eq!(mem.snapshot(), original);
        }
    }
}

#[test]
fn media_predication_and_it_skip_ge_updates_and_sel_can_alias_its_source() {
    // UADD8EQ r3,r1,r2; SEL r1,r1,r2; SVC #0x42. Thumb uses an explicit IT EQ.
    for (thumb, code, count, stop) in [
        (false, [0x0651_3f92, 0xe681_1fb2, 0xef00_0042], 3, BASE + 8),
        (true, [0xfa81_bf08, 0xfaa1_f342, 0xdf42_f182], 4, BASE + 10),
    ] {
        let mut mem = FastTestMemory::new(BASE, 1, true);
        mem.space = Some(AddressSpaceId::fresh());
        mem.write_words(BASE, &code);
        for enable_jit in [false, true] {
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit,
                jit_threshold: 0,
            });
            for taken in [false, true, false] {
                let mut state = CpuState {
                    pc: BASE,
                    ..Default::default()
                };
                let status = 0xa800_0010 | (u32::from(thumb) << 5) | (u32::from(taken) << 30);
                state.write_cpsr(status | 0x000a_0000);
                state.regs[1] = 0x80fe_7f01;
                state.regs[2] = 0xff02_80ff;
                state.regs[3] = 0xdead_beef;
                let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch32, u64::MAX, count);
                assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
                assert_eq!((ran, state.pc, state.itstate), (count, stop, 0));
                assert_eq!(state.regs[1], if taken { 0x80fe_8001 } else { 0x8002_7fff });
                assert_eq!(state.regs[3], if taken { 0x7f00_ff00 } else { 0xdead_beef });
                assert_eq!(
                    state.read_cpsr(),
                    status | if taken { 0xd0000 } else { 0xa0000 }
                );
            }
        }
    }
}

#[test]
fn media_scalar_saturation_is_sticky_even_when_only_doubling_overflows() {
    for (arm, wide, a, b, expected, saturates) in [
        (
            0xe102_3051,
            0xfa82_f381u32,
            0x7fff_ffff,
            1,
            0x7fff_ffff,
            true,
        ), // QADD
        (0xe122_3051, 0xfa82_f3a1, 0x8000_0000, 1, 0x8000_0000, true), // QSUB
        (
            0xe142_3051,
            0xfa82_f391,
            0x8000_0000,
            0x4000_0000,
            0xffff_ffff,
            true,
        ), // QDADD
        (0xe162_3051, 0xfa82_f3b1, 0x8000_0000, 0x8000_0000, 0, true), // QDSUB
        (0xe162_3051, 0xfa82_f3b1, 11, 3, 5, false),
        // SMUAD sets Q on signed overflow but does not saturate the sum.
        (
            0xe703_f211,
            0xfb21_f302,
            0x8000_8000,
            0x8000_8000,
            0x8000_0000,
            true,
        ),
    ] {
        for thumb in [false, true] {
            let mem = FastTestMemory::new(BASE, 1, false);
            let code = if thumb {
                [wide.rotate_left(16), 0xdf42]
            } else {
                [arm, 0xef00_0042]
            };
            mem.write_words(BASE, &code);
            for q in [0, 1 << 27] {
                let mut state = CpuState {
                    pc: BASE,
                    ..Default::default()
                };
                let status = 0x5006_0010 | q | (u32::from(thumb) << 5);
                state.write_cpsr(status);
                state.regs[1] = a;
                state.regs[2] = b;
                let (exit, ran) = compiler().run(&mut state, &mem, GuestArch::AArch32, u64::MAX, 2);
                assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
                assert_eq!((ran, state.regs[3]), (2, expected));
                assert_eq!(state.read_cpsr(), status | (u32::from(saturates) << 27));
            }
        }
    }
}

#[test]
fn media_bitfields_packing_saturation_and_products_use_the_encoded_operands() {
    // R3 starts nonzero: a full-width insert must replace it and a partial
    // insert must retain every bit outside the field. All cases preserve GE.
    let cases = [
        (0xe713_f211, 0xfb91_f3f2u32, 0x0000_0080, false), // SDIV
        (0xe733_f211, 0xfbb1_f3f2, 0, false),              // UDIV
        (0xe753_f211, 0xfb51_f302, 0x007d_c37e, false),    // SMMUL
        (0xe703_f211, 0xfb21_f302, 0xc17c_05fb, false),    // SMUAD
        (0xe703_f251, 0xfb41_f302, 0xc07f_fe03, false),    // SMUSD
        (0xe681_3412, 0xeac1_2302, 0x0280_7f01, false),    // PKHBT LSL #8
        (0xe681_3052, 0xeac1_0322, 0x80fe_ffff, false),    // PKHTB ASR #32
        (0xe7c9_3191, 0xf361_03c9, 0xa5a5_fc0f, false),    // BFI #3,#7
        (0xe7c9_319f, 0xf36f_03c9, 0xa5a5_fc07, false),    // BFC #3,#7
        (0xe7a7_3851, 0xf341_4307, 0xffff_fffe, false),    // SBFX #16,#8
        (0xe7df_3011, 0xf361_031f, 0x80fe_7f01, false),    // BFI #0,#32
        (0xe7df_301f, 0xf36f_031f, 0, false),              // BFC #0,#32
        (0xe7bf_3051, 0xf341_031f, 0x80fe_7f01, false),    // SBFX #0,#32
        (0xe7ff_3051, 0xf3c1_031f, 0x80fe_7f01, false),    // UBFX #0,#32
        (0xe6bf_3011, 0xf301_031f, 0x80fe_7f01, false),    // SSAT #32
        (0xe6ff_3011, 0xf381_031f, 0, true),               // USAT #31
        (0xe6af_3f31, 0xf321_030f, 0x80fe_7f01, false),    // SSAT16 #16
        (0xe6e0_3f31, 0xf3a1_0300, 0, true),               // USAT16 #0
        (0xe6a7_3651, 0xf321_3307, 0xffff_ff80, true),     // SSAT #8, ASR #12
        (0xe6f0_3791, 0xf381_33d0, 0x0000_ffff, true),     // USAT #16, LSL #15
        (0xe6a7_3f31, 0xf321_0307, 0xff80_007f, true),     // SSAT16 #8
        (0xe6e8_3f31, 0xf3a1_0308, 0x0000_00ff, true),     // USAT16 #8
    ];
    for thumb in [false, true] {
        let mem = FastTestMemory::new(BASE, 1, false);
        for (arm, wide, result, set_q) in cases {
            let word = if thumb { wide.rotate_left(16) } else { arm };
            mem.write_words(BASE, &[word]);
            let mut state = CpuState {
                pc: BASE,
                ..Default::default()
            };
            let status = 0xa00a_0010 | (u32::from(thumb) << 5);
            state.write_cpsr(status);
            state.regs[1] = 0x80fe_7f01;
            state.regs[2] = 0xff02_80ff;
            state.regs[3] = 0xa5a5_ffff;
            let mut expected = state.regs;
            expected[3] = result;
            let step = interp::step(&mut state, &mem, GuestArch::AArch32).unwrap();
            assert_eq!(step.result, interp::ExecResult::Continue, "{word:#x}");
            assert_eq!(state.pc, BASE + 4);
            assert_eq!(state.regs, expected, "{word:#x}");
            assert_eq!(
                state.read_cpsr(),
                status | (u32::from(set_q) << 27),
                "{word:#x}"
            );
        }
    }
}
