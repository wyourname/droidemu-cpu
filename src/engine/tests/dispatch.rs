use super::*;

const BASE: u64 = 0x1_0000;
const ARM: GuestArch = GuestArch::AArch32;
const A64: GuestArch = GuestArch::AArch64;

fn stable_memory() -> FastTestMemory {
    let mut mem = FastTestMemory::new(BASE, 1, true);
    mem.space = Some(AddressSpaceId::fresh());
    mem
}

#[test]
fn indirect_a64_dispatch_preserves_stop_boundaries_and_empty_slot_faults() {
    let mem = stable_memory();
    let target = BASE + 0x100;
    mem.write_words(BASE, &[0xd61f_0020]); // br x1
    mem.write_words(target, &[0x9100_0400, 0x9100_0842, 0xd400_0841]);
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let mut initial = CpuState {
        pc: BASE,
        nzcv: 0xa000_0000,
        ..Default::default()
    };
    initial.regs[0] = 10;
    initial.regs[1] = target;
    initial.regs[2] = 20;
    let mut warm = initial.clone();
    let (exit, ran) = engine.run(&mut warm, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }));
    assert_eq!((ran, warm.regs[0], warm.regs[2]), (4, 11, 22));

    for retired in 1..=3 {
        for budget_stop in [false, true] {
            let mut state = initial.clone();
            let until = if budget_stop {
                u64::MAX
            } else {
                target + (retired - 1) as u64 * 4
            };
            let budget = if budget_stop { retired } else { 0 };
            let before = engine.stats();
            let (exit, ran) = engine.run(&mut state, &mem, A64, until, budget);
            assert!(matches!(
                (budget_stop, exit),
                (true, RunExit::BudgetExhausted) | (false, RunExit::ReachedUntil)
            ));
            assert_eq!(ran, retired);
            assert_eq!(state.pc, target + (retired - 1) as u64 * 4);
            assert_eq!(state.regs[0], 10 + u64::from(retired >= 2));
            assert_eq!(state.regs[2], 20 + 2 * u64::from(retired >= 3));
            assert_eq!(state.nzcv, initial.nzcv);
            if before.jit.native_enabled {
                assert!(engine.stats().jit_entries > before.jit_entries);
            }
        }
    }

    initial.regs[1] = u64::MAX;
    let (exit, ran) = engine.run(&mut initial, &mem, A64, 0, 16);
    assert!(matches!(exit, RunExit::Fault { pc: u64::MAX, .. }));
    assert_eq!((ran, initial.pc), (1, u64::MAX));
}

#[test]
fn dispatch_matches_architecture_thumb_and_it_before_entering_code() {
    let mem = stable_memory();
    // The same bytes at BASE encode SVC #0x41 in Thumb and a different A64 SVC.
    let dual = 0xd41b_df41;
    mem.write_words(BASE, &[dual]);
    mem.write_words(BASE + 16, &[0x17ff_fffc]); // A64 B BASE
    mem.write_words(BASE + 32, &[0xe12f_ff10]); // ARM BX r0
    mem.write_words(BASE + 48, &[0xef00_df42]); // ARM SVC #0xdf42 or Thumb SVC #0x42
    mem.write_words(BASE + 64, &[0x4610_bf08, 0x0000_df43]); // IT EQ; MOV r0,r2; SVC
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let mut state = CpuState::default();
    state.regs[2] = 77;
    for (arch, offset, thumb, r0, expected, retired) in [
        (A64, 0, false, 0, (dual >> 5) & 0xffff, 1),
        (ARM, 32, false, BASE | 1, 0x41, 2),
        (A64, 16, false, 0, (dual >> 5) & 0xffff, 2),
        (ARM, 32, false, BASE + 48, 0xdf42, 2),
        (ARM, 32, false, BASE + 49, 0x42, 2),
        (ARM, 66, true, 0, 0x43, 2),
        (ARM, 64, true, 0, 0x43, 3),
        (ARM, 64, true, 0, 0x43, 3),
    ] {
        state.pc = BASE + offset;
        state.thumb_mode = thumb;
        state.regs[0] = r0;
        let before = engine.stats();
        let (exit, ran) = engine.run(&mut state, &mem, arch, u64::MAX, 256);
        assert!(
            matches!(exit, RunExit::Svc { imm, .. } if imm == expected),
            "{exit:?}"
        );
        assert_eq!((ran, state.itstate), (retired, 0));
        assert_eq!(state.regs[0], if offset == 66 { 77 } else { r0 });
        let after = engine.stats();
        if after.jit.native_enabled
            && offset == 64
            && before.cache.translations == after.cache.translations
        {
            assert_eq!(after.jit_entries - before.jit_entries, 1);
        }
    }
}

#[test]
fn linked_exchange_loop_respects_poll_limits_and_target_interior() {
    let mem = stable_memory();
    // ARM ADD; BX r2 -> Thumb ADD; BX r3 -> ARM
    mem.write_words(BASE, &[0xe280_0001, 0xe12f_ff12, 0x4718_3101]);
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let stop = std::sync::atomic::AtomicBool::new(false);
    let control = RunControl::new(&stop, 60_000_000);
    for (budget, until, expected) in [
        (8192, u64::MAX, 8192),
        (4097, u64::MAX, 4097),
        (128, BASE + 10, 3),
    ] {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[2] = BASE + 9;
        state.regs[3] = BASE;
        let before = engine.stats();
        let (exit, ran) = engine.run_controlled(&mut state, &mem, ARM, until, budget, &control);
        if expected == budget {
            assert!(matches!(exit, RunExit::BudgetExhausted));
        } else {
            assert!(matches!(exit, RunExit::ReachedUntil));
        }
        assert_eq!(ran, expected);
        assert_eq!(state.regs[0], ran.div_ceil(4) as u64);
        assert_eq!(state.regs[1], ((ran + 1) / 4) as u64);
        assert_eq!(state.thumb_mode, ran % 4 >= 2);
        assert_eq!(state.pc, BASE + [0, 4, 8, 10][ran % 4]);
        if before.jit.native_enabled && budget == 8192 {
            let entries = engine.stats().jit_entries - before.jit_entries;
            // One cold two-instruction block, then 4096 and 4094 linked instructions.
            assert_eq!(entries, 3);
        }
    }
}

#[test]
fn same_page_loop_preserves_successor_stops_and_invalidation() {
    // ADD; B across a trap; SUBS; BNE to entry; SVC.
    for (arch, thumb, code, sub_two) in [
        (
            A64,
            false,
            &[
                0x8b01_0000,
                0x1400_0002,
                0xd420_0000,
                0xf100_0421,
                0x54ff_ff81,
                0xd400_0841,
            ][..],
            0xf100_0821,
        ),
        (
            ARM,
            false,
            &[
                0xe080_0001,
                0xea00_0000,
                0xe120_0070,
                0xe251_1001,
                0x1aff_fffa,
                0xef00_0042,
            ][..],
            0xe251_1002,
        ),
        (
            ARM,
            true,
            &[0xe000_1840, 0x3901_be00, 0xdf42_d1fa][..],
            0x3902,
        ),
    ] {
        let mem = stable_memory();
        mem.write_words(BASE, code);
        let width = if thumb { 2 } else { 4 };
        let mut engine = ExecutionEngine::default();
        let mut initial = CpuState {
            pc: BASE,
            thumb_mode: thumb,
            ..Default::default()
        };
        initial.regs[1] = 100;
        let mut warm = initial.clone();
        let (exit, ran) = engine.run(&mut warm, &mem, arch, u64::MAX, 0);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }));
        assert_eq!((ran, warm.regs[0]), (401, 5050));

        for (until, budget, limit) in [
            (BASE + 3 * width, 0, 2),
            (BASE + 4 * width, 0, 3),
            (u64::MAX, 2, 2),
            (u64::MAX, 3, 3),
            (u64::MAX, 65, 65),
            (u64::MAX, 130, 130),
            (u64::MAX, 399, 399),
        ] {
            let mut state = initial.clone();
            let mut reference = initial.clone();
            for _ in 0..limit {
                interp::step(&mut reference, &mem, arch).unwrap();
            }
            let (exit, ran) = engine.run(&mut state, &mem, arch, until, budget);
            assert_eq!(ran, limit);
            if budget == 0 {
                assert!(matches!(exit, RunExit::ReachedUntil));
            } else {
                assert!(matches!(exit, RunExit::BudgetExhausted));
            }
            assert_cpu_eq(&state, &reference, "two-block loop");
        }
        let tail = BASE + 3 * width;
        mem.write_raw(tail, &u32::to_le_bytes(sub_two)[..width as usize]);
        engine.notify_write(tail, width as usize);
        let (exit, ran) = engine.run(&mut initial, &mem, arch, u64::MAX, 0);
        assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }));
        assert_eq!((ran, initial.regs[0]), (201, 2550));
    }
}

#[cfg(feature = "jit")]
#[test]
fn dispatch_eviction_recovers_native_chaining_on_reentry() {
    use crate::jit::abi::{DISPATCH_BITS, JitDispatchTable};

    let alias_offset = (1u64 << (DISPATCH_BITS + 2)) + 4;
    let alias_pc = BASE + alias_offset;
    assert_eq!(
        JitDispatchTable::index(BASE, A64),
        JitDispatchTable::index(alias_pc, A64)
    );

    let pages = ((alias_offset + PAGE_SIZE) / PAGE_SIZE) as usize;
    let mut mem = FastTestMemory::new(BASE, pages, true);
    mem.space = Some(AddressSpaceId::fresh());
    // Enter through BR X2 to probe the dispatch slot independently of static links.
    let indirect = BASE + 0x40;
    mem.write_words(indirect, &[0xd61f_0040]);
    // BASE:     add x0, x0, #1; b +8
    // BASE+8:   brk #0
    // BASE+12:  subs x1, x1, #1; b.ne BASE; svc #0x42
    mem.write_words(
        BASE,
        &[
            0x9100_0400,
            0x1400_0002,
            0xd420_0000,
            0xf100_0421,
            0x54ff_ff81,
            0xd400_0841,
        ],
    );
    // Colliding block at alias_pc: svc #0x43
    mem.write_words(alias_pc, &[0xd400_0861]);

    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let mut state = CpuState {
        pc: indirect,
        ..Default::default()
    };
    state.regs[1] = 4;
    state.regs[2] = BASE;
    let (exit, _) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");

    // Compile and execute the colliding block to evict BASE from JitDispatchTable.
    state.pc = alias_pc;
    let (exit, _) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x43, .. }), "{exit:?}");

    // Re-enter BASE to refresh its slot and run the linked loop.
    let before = engine.stats();
    state.pc = BASE;
    state.regs[0] = 0;
    state.regs[1] = 200;
    let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }), "{exit:?}");
    assert_eq!((ran, state.regs[0], state.regs[1]), (801, 200, 0));
    if before.jit.native_enabled {
        assert_eq!(engine.stats().jit_entries - before.jit_entries, 1);
    }

    let before = engine.stats();
    state.pc = indirect;
    state.regs[1] = 1;
    let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x42, .. }));
    assert_eq!((ran, state.regs[0], state.regs[1]), (6, 201, 0));
    if before.jit.native_enabled {
        assert_eq!(engine.stats().jit_entries - before.jit_entries, 1);
    }
}

#[cfg(feature = "jit")]
#[test]
fn a64_conditional_link_bypasses_colliding_dispatch_slot() {
    use crate::jit::abi::JitDispatchTable;

    let target = BASE + 0x4_0004;
    assert_eq!(
        JitDispatchTable::index(BASE, A64),
        JitDispatchTable::index(target, A64)
    );
    let mut mem = FastTestMemory::new(BASE, 65, true);
    mem.space = Some(AddressSpaceId::fresh());
    // subs x1, x1, #1; b.ne target; brk #1
    mem.write_words(BASE, &[0xf100_0421, 0x5420_0001, 0xd420_0020]);
    mem.write_words(target, &[0x9100_0400, 0xd420_0040]); // add x0, x0, #1; brk #2
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    for (pass, input) in [2, 1, 2, 1].into_iter().enumerate() {
        let before = engine.stats();
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = input;
        let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
        if input == 2 {
            assert!(matches!(exit, RunExit::Brk { imm: 2, .. }));
            assert_eq!(
                (ran, state.pc, state.regs[0], state.nzcv),
                (4, target + 4, 1, 0x2000_0000)
            );
        } else {
            assert!(matches!(exit, RunExit::Brk { imm: 1, .. }));
            assert_eq!(
                (ran, state.pc, state.regs[0], state.nzcv),
                (3, BASE + 8, 0, 0x6000_0000)
            );
        }
        if before.jit.native_enabled && pass >= 2 {
            assert_eq!(before.jit.compiled_blocks, 3);
            assert_eq!(engine.stats().jit_entries - before.jit_entries, 1);
        }
    }
}

#[test]
fn memory_epoch_change_flushes_tlb_without_evicting_code_cache() {
    let mut mem = FastTestMemory::new(BASE, 2, true);
    mem.space = Some(AddressSpaceId::fresh());
    let data = BASE + PAGE_SIZE;
    // ldr x0, [x1]; svc #0x11
    mem.write_words(BASE, &[0xf940_0020, 0xd400_0221]);
    mem.write_u64(data, 0x1122_3344_5566_7788).unwrap();

    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[1] = data;
    let (exit, _) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x11, .. }), "{exit:?}");
    assert_eq!(state.regs[0], 0x1122_3344_5566_7788);

    let after_first = engine.stats();
    // Bump epoch (simulating an unrelated data mmap/mprotect) without changing address_space_id.
    mem.epoch.set(mem.epoch.get() + 1);
    mem.write_u64(data, 0xdead_beef_cafe_babe).unwrap();
    state.pc = BASE;
    let (exit, _) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x11, .. }), "{exit:?}");
    assert_eq!(state.regs[0], 0xdead_beef_cafe_babe);

    let after_second = engine.stats();
    assert_eq!(
        after_second.cache.translations,
        after_first.cache.translations
    );
    assert_eq!(
        after_second.jit.compiled_blocks,
        after_first.jit.compiled_blocks
    );
}

#[test]
fn direct_a64_link_chains_across_blocks_and_honors_changing_until_and_smc() {
    let mem = stable_memory();
    // Multi-block A64 loop exercising forward (CBZ/B/fallthrough) and backward (B.NE) direct links:
    // BASE+0:  add x0, x0, x1; cbz x1, BASE+20
    // BASE+8:  subs x1, x1, #1; b.ne BASE+0
    // BASE+16: b BASE+20
    // BASE+20: svc #0x7
    mem.write_words(
        BASE,
        &[
            0x8b01_0000, // add x0, x0, x1
            0xb400_0081, // cbz x1, +16 (BASE+20)
            0xf100_0421, // subs x1, x1, #1
            0x54ff_ffa1, // b.ne -12 (BASE+0)
            0x1400_0001, // b +4 (BASE+20)
            0xd400_00e1, // svc #0x7
        ],
    );

    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 0,
    });

    // Warm up and link all four blocks.
    let mut state = CpuState {
        pc: BASE,
        ..Default::default()
    };
    state.regs[1] = 10;
    let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x7, .. }), "{exit:?}");
    assert_eq!((ran, state.regs[0], state.regs[1]), (42, 55, 0));

    // All links are now patched: a 50-iteration run must complete in a single JIT entry.
    let before = engine.stats();
    state = CpuState::default();
    state.pc = BASE;
    state.regs[1] = 50;
    let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x7, .. }), "{exit:?}");
    assert_eq!((ran, state.regs[0], state.regs[1]), (202, 1275, 0));
    if before.jit.native_enabled {
        assert_eq!(engine.stats().jit_entries - before.jit_entries, 1);
    }

    // Switching `until` to both the entry and interior of a previously linked block
    // must unlink incoming jumps and stop accurately.
    for (until, expected_ran, expected_x0, expected_x1) in
        [(BASE + 8, 2, 50, 50), (BASE + 12, 3, 50, 49)]
    {
        state = CpuState::default();
        state.pc = BASE;
        state.regs[1] = 50;
        let (exit, ran) = engine.run(&mut state, &mem, A64, until, 0);
        assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
        assert_eq!(
            (ran, state.pc, state.regs[0], state.regs[1]),
            (expected_ran, until, expected_x0, expected_x1)
        );
    }

    // Clearing `until` back to u64::MAX must re-link the previously guarded target.
    let before_relink = engine.stats();
    state = CpuState::default();
    state.pc = BASE;
    state.regs[1] = 50;
    let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x7, .. }), "{exit:?}");
    assert_eq!((ran, state.regs[0], state.regs[1]), (202, 1275, 0));
    if before_relink.jit.native_enabled {
        assert_eq!(engine.stats().jit_entries - before_relink.jit_entries, 1);
    }

    // Self-modifying patch on BASE+8 (subs x1, x1, #2) must unlink stale incoming edges.
    mem.write_words(BASE + 8, &[0xf100_0821]);
    engine.notify_write(BASE + 8, 4);
    state = CpuState::default();
    state.pc = BASE;
    state.regs[1] = 20;
    let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0x7, .. }), "{exit:?}");
    assert_eq!((ran, state.regs[0], state.regs[1]), (42, 110, 0));
}

#[test]
fn a64_mrs_msr_nzcv_updates_branch_flags_across_tiers() {
    const BASE: u64 = 0x4000;
    let mem = FastTestMemory::new(BASE, 4, true);
    mem.write_words(
        BASE,
        &[
            0xd53b_4201, // mrs x1, nzcv
            0xaa1f_03e0, // mov x0, xzr
            0xeb1f_001f, // cmp x0, xzr      (sets Z=1)
            0xd51b_4200, // msr nzcv, x0     (clears NZCV -> Z=0)
            0x5400_0061, // b.ne +12         (must skip clrex + brk #3)
            0xd503_3f5f, // clrex
            0xd420_0060, // brk #3
            0xd51b_4201, // msr nzcv, x1     (restore saved NZCV)
            0xd400_0021, // svc #1
        ],
    );

    for enable_jit in [false, true] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        let mut state = CpuState {
            pc: BASE,
            nzcv: 0xA000_0000, // N=1, C=1
            ..Default::default()
        };
        let (exit, ran) = engine.run(&mut state, &mem, A64, u64::MAX, 0);
        assert!(
            matches!(exit, RunExit::Svc { imm: 1, .. }),
            "enable_jit={enable_jit}: unexpected {exit:?}"
        );
        assert_eq!(ran, 7, "enable_jit={enable_jit}");
        assert_eq!(state.regs[1], 0xA000_0000, "enable_jit={enable_jit}");
        assert_eq!(state.nzcv, 0xA000_0000, "enable_jit={enable_jit}");
    }
}
