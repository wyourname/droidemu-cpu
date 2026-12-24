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
