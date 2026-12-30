use super::*;
use crate::decoder::{A64Inst, decode_a64};

const BASE: u64 = 0x1_0000;
const SEEDS: [u64; 2] = [0x4d59_5df4_d0f3_3173, 0x9e37_79b9_7f4a_7c15];
type OracleCase = (u32, [[u64; 2]; 2]);

fn seeded_state(mut seed: u64) -> CpuState {
    let mut state = CpuState {
        pc: BASE,
        sp: 0x1234_5678_9abc_def0,
        nzcv: if seed == SEEDS[0] {
            0xa000_0000
        } else {
            0x5000_0000
        },
        fpcr: if seed == SEEDS[0] { 0 } else { 0x03c0_0000 },
        fpsr: if seed == SEEDS[0] { 0 } else { 0x0800_009f },
        ..Default::default()
    };
    state.regs.fill(0xfeed_face_dead_beef);
    for register in &mut state.vregs {
        for half in register {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *half = seed;
        }
    }
    state
}

fn table_state(seed: u64, opcode: u32) -> CpuState {
    let mut state = seeded_state(seed);
    let length = (((opcode >> 13) & 3) as u8 + 1) * 16;
    let low = [8, 15, 16, 31, length - 1, length, 255, 0];
    let high = [7, 23, 32, 47, 48, 63, 127, 128];
    state.vregs[((opcode >> 16) & 31) as usize] =
        [u64::from_le_bytes(low), u64::from_le_bytes(high)];
    state
}

fn assert_state(actual: &CpuState, expected: &CpuState, opcode: u32, phase: &str) {
    assert_eq!(actual.vregs, expected.vregs, "V {opcode:#010x} {phase}");
    assert_eq!(actual.regs, expected.regs, "X {opcode:#010x} {phase}");
    assert_eq!(actual.nzcv, expected.nzcv, "NZCV {opcode:#010x} {phase}");
    assert_eq!(actual.fpcr, expected.fpcr, "FPCR {opcode:#010x} {phase}");
    assert_eq!(actual.fpsr, expected.fpsr, "FPSR {opcode:#010x} {phase}");
    assert_eq!(actual.pc, expected.pc, "PC {opcode:#010x} {phase}");
    assert_eq!(actual.sp, expected.sp);
    assert_eq!(actual.exclusive, expected.exclusive);
}

fn assert_simd_execution(opcode: u32, initial: CpuState, output: [u64; 2], helper: bool) {
    assert!(
        !matches!(decode_a64(opcode).unwrap(), A64Inst::Unimplemented(_)),
        "{opcode:#010x}"
    );
    // A real terminal branch avoids interpreting a partial block at `until`.
    let code = [opcode, 0x1400_0001];
    let mut mem = FastTestMemory::new(BASE, 1, true);
    mem.space = Some(AddressSpaceId::fresh());
    mem.write_words(BASE, &code);
    let mut expected = initial.clone();
    expected.vregs[(opcode & 31) as usize] = output;
    expected.pc = BASE + 8;

    let mut interpreted = initial.clone();
    assert_eq!(
        interp::run(&mut interpreted, &mem, GuestArch::AArch64, BASE, BASE + 8),
        ExecResult::Continue,
        "{opcode:#010x}"
    );
    assert_state(&interpreted, &expected, opcode, "interpreter");

    // Keep one address-space identity and one engine across both cold runs and
    // both hot runs. Threshold=0 alone would not test tier promotion or reuse.
    let mut engine = ExecutionEngine::new(EngineConfig {
        enable_jit: true,
        jit_threshold: 2,
    });
    for run in 0..4 {
        let mut actual = initial.clone();
        let before = engine.stats();
        let (exit, retired) = engine.run(&mut actual, &mem, GuestArch::AArch64, BASE + 8, 0);
        assert!(
            matches!(exit, RunExit::ReachedUntil),
            "{opcode:#010x}: {exit:?}"
        );
        assert_eq!(retired, 2, "retirement {opcode:#010x} run={run}");
        assert_state(
            &actual,
            &expected,
            opcode,
            if run < 2 { "cold" } else { "hot" },
        );
        let after = engine.stats();
        assert_eq!(
            after.executed_instructions - before.executed_instructions,
            2
        );
        if run < 2 || !after.jit.native_enabled {
            assert_eq!(after.jit_entries - before.jit_entries, 0);
            assert_eq!(after.native_instructions - before.native_instructions, 0);
            assert_eq!(after.helper_instructions - before.helper_instructions, 0);
            assert_eq!(after.cached_block_runs - before.cached_block_runs, 1);
        } else {
            assert_eq!(after.jit_entries - before.jit_entries, 1);
            assert_eq!(
                after.helper_instructions - before.helper_instructions,
                u64::from(helper)
            );
            assert_eq!(
                after.native_instructions - before.native_instructions,
                2 - u64::from(helper)
            );
        }
    }
}

#[test]
fn a64_simd_table_lookup_matches_seeded_architecture_constants() {
    for &(opcode, outputs) in TABLE_CASES {
        for (seed, output) in SEEDS.into_iter().zip(outputs) {
            assert_simd_execution(opcode, table_state(seed, opcode), output, true);
        }
    }
}

#[test]
fn a64_simd_permutations_match_seeded_architecture_constants() {
    for &(opcode, outputs) in PERMUTE_CASES {
        let helper = matches!(opcode & 0xbf20_fc00, 0x0e00_2800 | 0x0e00_6800);
        for (seed, output) in SEEDS.into_iter().zip(outputs) {
            assert_simd_execution(opcode, seeded_state(seed), output, helper);
        }
    }
}

#[test]
fn a64_simd_reductions_match_seeded_architecture_constants() {
    for &(opcode, outputs) in REDUCTION_CASES {
        for (seed, output) in SEEDS.into_iter().zip(outputs) {
            assert_simd_execution(opcode, seeded_state(seed), output, true);
        }
    }
}

#[test]
fn a64_simd_pairwise_matches_seeded_architecture_constants() {
    for &(opcode, outputs) in PAIRWISE_CASES {
        for (seed, output) in SEEDS.into_iter().zip(outputs) {
            assert_simd_execution(opcode, seeded_state(seed), output, true);
        }
    }
}

#[test]
fn a64_simd_table_q0_reads_upper_halves_and_wraps_v31() {
    let mut state = seeded_state(SEEDS[1]);
    for register in 0..4 {
        let bytes = std::array::from_fn::<_, 16, _>(|byte| (register * 16 + byte) as u8);
        state.vregs[(31 + register) & 31] = [
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ];
    }
    state.vregs[3] = [
        u64::from_le_bytes([8, 15, 16, 31, 32, 47, 48, 63]),
        u64::MAX,
    ];
    state.vregs[16] = [u64::MAX; 2];
    // tbl v16.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v3.8b
    assert_simd_execution(0x0e03_63f0, state.clone(), [0x3f30_2f20_1f10_0f08, 0], true);
    // tbx v16.8b, {v31.16b}, v3.8b: misses retain bytes, but not Vd[127:64].
    assert_simd_execution(0x0e03_13f0, state, [0xffff_ffff_ffff_0f08, 0], true);
}

#[test]
fn a64_simd_pairwise_wraps_d_lanes_and_scalar_commit() {
    let mut state = seeded_state(SEEDS[1]);
    state.vregs[1] = [u64::MAX, 2];
    state.vregs[2] = [u64::MAX, 1];
    assert_simd_execution(0x4ee2_bc20, state.clone(), [1, 0], true); // addp v0.2d
    assert_simd_execution(0x5ef1_b821, state, [1, 0], true); // addp d1, v1.2d
}

#[test]
fn a64_simd_reductions_truncate_negative_results_and_zero_all_unused_bits() {
    for (opcode, output) in [
        (0x0e31_b820, 0xf8),
        (0x0e71_b820, 0xfffc),
        (0x4eb1_b820, 0xffff_fffc),
        (0x0e31_a820, 0xff),
        (0x0e71_a820, 0xffff),
        (0x4eb1_a820, 0xffff_ffff),
    ] {
        let mut state = seeded_state(SEEDS[1]);
        state.vregs[1] = [u64::MAX; 2];
        assert_simd_execution(opcode, state, [output, 0], true);
    }
}

#[test]
fn a64_simd_rejects_architecturally_reserved_arrangements() {
    for &opcode in RESERVED {
        assert_eq!(
            decode_a64(opcode).unwrap(),
            A64Inst::Unimplemented(opcode),
            "{opcode:#010x}"
        );
    }
}

// LLVM 19.1.7 encodings and independent Unicorn 2.1.0 outputs for SEEDS above.
// Both source halves, aliased registers, all legal arrangements and flags are
// calibrated before these constants are consumed by either Rust execution path.
// BEGIN ORACLE CONSTANTS
#[rustfmt::skip]
const TABLE_CASES: &[OracleCase] = &[
    (0x0e0203e0, [[0x74000030000030b3, 0x0000000000000000], [0xde00006100006155, 0x0000000000000000]]), // tbl v0.8b, {v31.16b}, v2.8b
    (0x0e0203ff, [[0x74000030000030b3, 0x0000000000000000], [0xde00006100006155, 0x0000000000000000]]), // tbl v31.8b, {v31.16b}, v2.8b
    (0x0e0203c2, [[0xf20000d10000d1d9, 0x0000000000000000], [0xcc00001c00001c2b, 0x0000000000000000]]), // tbl v2.8b, {v30.16b}, v2.8b
    (0x0e0203b0, [[0xc00000400000400f, 0x0000000000000000], [0x8a0000ef0000ef91, 0x0000000000000000]]), // tbl v16.8b, {v29.16b}, v2.8b
    (0x0e1f03ff, [[0x0800008000008007, 0x0000000000000000], [0x0800008000008007, 0x0000000000000000]]), // tbl v31.8b, {v31.16b}, v31.8b
    (0x0e0213e0, [[0x74219030439e30b3, 0x0000000000000000], [0xdeeaee61bf466155, 0x0000000000000000]]), // tbx v0.8b, {v31.16b}, v2.8b
    (0x0e0213ff, [[0x745bf830572930b3, 0x0000000000000000], [0xde843361d1f26155, 0x0000000000000000]]), // tbx v31.8b, {v31.16b}, v2.8b
    (0x0e0213c2, [[0xf2ff10d11f10d1d9, 0x0000000000000000], [0xccff101c1f101c2b, 0x0000000000000000]]), // tbx v2.8b, {v30.16b}, v2.8b
    (0x0e0213b0, [[0xc01cc040f06c400f, 0x0000000000000000], [0x8a100def31d6ef91, 0x0000000000000000]]), // tbx v16.8b, {v29.16b}, v2.8b
    (0x0e1f13ff, [[0x08ff10801f108007, 0x0000000000000000], [0x08ff10801f108007, 0x0000000000000000]]), // tbx v31.8b, {v31.16b}, v31.8b
    (0x0e0223e0, [[0x74000006068630b3, 0x0000000000000000], [0xde0000aaaa006155, 0x0000000000000000]]), // tbl v0.8b, {v31.16b, v0.16b}, v2.8b
    (0x0e0223ff, [[0x74000006068630b3, 0x0000000000000000], [0xde0000aaaa006155, 0x0000000000000000]]), // tbl v31.8b, {v31.16b, v0.16b}, v2.8b
    (0x0e0223c2, [[0xf20000303074d1d9, 0x0000000000000000], [0xcc00006161de1c2b, 0x0000000000000000]]), // tbl v2.8b, {v30.16b, v31.16b}, v2.8b
    (0x0e0223b0, [[0xc00000d1d1f2400f, 0x0000000000000000], [0x8a00001c1cccef91, 0x0000000000000000]]), // tbl v16.8b, {v29.16b, v30.16b}, v2.8b
    (0x0e1f23ff, [[0x0800000606868007, 0x0000000000000000], [0x080000aaaa008007, 0x0000000000000000]]), // tbl v31.8b, {v31.16b, v0.16b}, v31.8b
    (0x0e0233e0, [[0x74219006068630b3, 0x0000000000000000], [0xdeeaeeaaaa006155, 0x0000000000000000]]), // tbx v0.8b, {v31.16b, v0.16b}, v2.8b
    (0x0e0233ff, [[0x745bf806068630b3, 0x0000000000000000], [0xde8433aaaa006155, 0x0000000000000000]]), // tbx v31.8b, {v31.16b, v0.16b}, v2.8b
    (0x0e0233c2, [[0xf2ff20303074d1d9, 0x0000000000000000], [0xccff206161de1c2b, 0x0000000000000000]]), // tbx v2.8b, {v30.16b, v31.16b}, v2.8b
    (0x0e0233b0, [[0xc01cc0d1d1f2400f, 0x0000000000000000], [0x8a100d1c1cccef91, 0x0000000000000000]]), // tbx v16.8b, {v29.16b, v30.16b}, v2.8b
    (0x0e1f33ff, [[0x08ff200606868007, 0x0000000000000000], [0x08ff20aaaa008007, 0x0000000000000000]]), // tbx v31.8b, {v31.16b, v0.16b}, v31.8b
    (0x0e0243e0, [[0x74000055068630b3, 0x0000000000000000], [0xde0000bcaa006155, 0x0000000000000000]]), // tbl v0.8b, {v31.16b, v0.16b, v1.16b}, v2.8b
    (0x0e0243ff, [[0x74000055068630b3, 0x0000000000000000], [0xde0000bcaa006155, 0x0000000000000000]]), // tbl v31.8b, {v31.16b, v0.16b, v1.16b}, v2.8b
    (0x0e0243c2, [[0xf20000063074d1d9, 0x0000000000000000], [0xcc0000aa61de1c2b, 0x0000000000000000]]), // tbl v2.8b, {v30.16b, v31.16b, v0.16b}, v2.8b
    (0x0e0243b0, [[0xc0000030d1f2400f, 0x0000000000000000], [0x8a0000611cccef91, 0x0000000000000000]]), // tbl v16.8b, {v29.16b, v30.16b, v31.16b}, v2.8b
    (0x0e1f43ff, [[0x0800005506868007, 0x0000000000000000], [0x080000bcaa008007, 0x0000000000000000]]), // tbl v31.8b, {v31.16b, v0.16b, v1.16b}, v31.8b
    (0x0e0253e0, [[0x74219055068630b3, 0x0000000000000000], [0xdeeaeebcaa006155, 0x0000000000000000]]), // tbx v0.8b, {v31.16b, v0.16b, v1.16b}, v2.8b
    (0x0e0253ff, [[0x745bf855068630b3, 0x0000000000000000], [0xde8433bcaa006155, 0x0000000000000000]]), // tbx v31.8b, {v31.16b, v0.16b, v1.16b}, v2.8b
    (0x0e0253c2, [[0xf2ff30063074d1d9, 0x0000000000000000], [0xccff30aa61de1c2b, 0x0000000000000000]]), // tbx v2.8b, {v30.16b, v31.16b, v0.16b}, v2.8b
    (0x0e0253b0, [[0xc01cc030d1f2400f, 0x0000000000000000], [0x8a100d611cccef91, 0x0000000000000000]]), // tbx v16.8b, {v29.16b, v30.16b, v31.16b}, v2.8b
    (0x0e1f53ff, [[0x08ff305506868007, 0x0000000000000000], [0x08ff30bcaa008007, 0x0000000000000000]]), // tbx v31.8b, {v31.16b, v0.16b, v1.16b}, v31.8b
    (0x0e0263e0, [[0x74000080068630b3, 0x0000000000000000], [0xde000080aa006155, 0x0000000000000000]]), // tbl v0.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.8b
    (0x0e0263ff, [[0x74000080068630b3, 0x0000000000000000], [0xde000080aa006155, 0x0000000000000000]]), // tbl v31.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.8b
    (0x0e0263c2, [[0xf20000553074d1d9, 0x0000000000000000], [0xcc0000bc61de1c2b, 0x0000000000000000]]), // tbl v2.8b, {v30.16b, v31.16b, v0.16b, v1.16b}, v2.8b
    (0x0e0263b0, [[0xc0000006d1f2400f, 0x0000000000000000], [0x8a0000aa1cccef91, 0x0000000000000000]]), // tbl v16.8b, {v29.16b, v30.16b, v31.16b, v0.16b}, v2.8b
    (0x0e1f63ff, [[0x0800006f06868007, 0x0000000000000000], [0x08000064aa008007, 0x0000000000000000]]), // tbl v31.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v31.8b
    (0x0e0273e0, [[0x74219080068630b3, 0x0000000000000000], [0xdeeaee80aa006155, 0x0000000000000000]]), // tbx v0.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.8b
    (0x0e0273ff, [[0x745bf880068630b3, 0x0000000000000000], [0xde843380aa006155, 0x0000000000000000]]), // tbx v31.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.8b
    (0x0e0273c2, [[0xf2ff40553074d1d9, 0x0000000000000000], [0xccff40bc61de1c2b, 0x0000000000000000]]), // tbx v2.8b, {v30.16b, v31.16b, v0.16b, v1.16b}, v2.8b
    (0x0e0273b0, [[0xc01cc006d1f2400f, 0x0000000000000000], [0x8a100daa1cccef91, 0x0000000000000000]]), // tbx v16.8b, {v29.16b, v30.16b, v31.16b, v0.16b}, v2.8b
    (0x0e1f73ff, [[0x08ff406f06868007, 0x0000000000000000], [0x08ff4064aa008007, 0x0000000000000000]]), // tbx v31.8b, {v31.16b, v0.16b, v1.16b, v2.16b}, v31.8b
    (0x4e0203e0, [[0x74000030000030b3, 0x000000000000008c], [0xde00006100006155, 0x000000000000008d]]), // tbl v0.16b, {v31.16b}, v2.16b
    (0x4e0203ff, [[0x74000030000030b3, 0x000000000000008c], [0xde00006100006155, 0x000000000000008d]]), // tbl v31.16b, {v31.16b}, v2.16b
    (0x4e0203c2, [[0xf20000d10000d1d9, 0x0000000000000014], [0xcc00001c00001c2b, 0x000000000000001b]]), // tbl v2.16b, {v30.16b}, v2.16b
    (0x4e0203b0, [[0xc00000400000400f, 0x000000000000009c], [0x8a0000ef0000ef91, 0x00000000000000e3]]), // tbl v16.16b, {v29.16b}, v2.16b
    (0x4e1f03ff, [[0x0800008000008007, 0x0000000000000000], [0x0800008000008007, 0x0000000000000000]]), // tbl v31.16b, {v31.16b}, v31.16b
    (0x4e0213e0, [[0x74219030439e30b3, 0x065e20e81cba258c], [0xdeeaee61bf466155, 0xaa80754d1a1a8d8d]]), // tbx v0.16b, {v31.16b}, v2.16b
    (0x4e0213ff, [[0x745bf830572930b3, 0x30ea8ca96dd98d8c], [0xde843361d1f26155, 0x613db78625dd2a8d]]), // tbx v31.16b, {v31.16b}, v2.16b
    (0x4e0213c2, [[0xf2ff10d11f10d1d9, 0x807f3f302f201714], [0xccff101c1f101c2b, 0x807f3f302f20171b]]), // tbx v2.16b, {v30.16b}, v2.16b
    (0x4e0213b0, [[0xc01cc040f06c400f, 0x799fdfb6049b389c], [0x8a100def31d6ef91, 0x2bb1b0131771b1e3]]), // tbx v16.16b, {v29.16b}, v2.16b
    (0x4e1f13ff, [[0x08ff10801f108007, 0x807f3f302f201700], [0x08ff10801f108007, 0x807f3f302f201700]]), // tbx v31.16b, {v31.16b}, v31.16b
    (0x4e0223e0, [[0x74000006068630b3, 0x000000000000138c], [0xde0000aaaa006155, 0x0000000000002c8d]]), // tbl v0.16b, {v31.16b, v0.16b}, v2.16b
    (0x4e0223ff, [[0x74000006068630b3, 0x000000000000138c], [0xde0000aaaa006155, 0x0000000000002c8d]]), // tbl v31.16b, {v31.16b, v0.16b}, v2.16b
    (0x4e0223c2, [[0xf20000303074d1d9, 0x0000000000008c14], [0xcc00006161de1c2b, 0x0000000000008d1b]]), // tbl v2.16b, {v30.16b, v31.16b}, v2.16b
    (0x4e0223b0, [[0xc00000d1d1f2400f, 0x000000000000149c], [0x8a00001c1cccef91, 0x0000000000001be3]]), // tbl v16.16b, {v29.16b, v30.16b}, v2.16b
    (0x4e1f23ff, [[0x0800000606868007, 0x0000000000001300], [0x080000aaaa008007, 0x0000000000002c00]]), // tbl v31.16b, {v31.16b, v0.16b}, v31.16b
    (0x4e0233e0, [[0x74219006068630b3, 0x065e20e81cba138c], [0xdeeaeeaaaa006155, 0xaa80754d1a1a2c8d]]), // tbx v0.16b, {v31.16b, v0.16b}, v2.16b
    (0x4e0233ff, [[0x745bf806068630b3, 0x30ea8ca96dd9138c], [0xde8433aaaa006155, 0x613db78625dd2c8d]]), // tbx v31.16b, {v31.16b, v0.16b}, v2.16b
    (0x4e0233c2, [[0xf2ff20303074d1d9, 0x807f3f302f208c14], [0xccff206161de1c2b, 0x807f3f302f208d1b]]), // tbx v2.16b, {v30.16b, v31.16b}, v2.16b
    (0x4e0233b0, [[0xc01cc0d1d1f2400f, 0x799fdfb6049b149c], [0x8a100d1c1cccef91, 0x2bb1b01317711be3]]), // tbx v16.16b, {v29.16b, v30.16b}, v2.16b
    (0x4e1f33ff, [[0x08ff200606868007, 0x807f3f302f201300], [0x08ff20aaaa008007, 0x807f3f302f202c00]]), // tbx v31.16b, {v31.16b, v0.16b}, v31.16b
    (0x4e0243e0, [[0x74000055068630b3, 0x000000005528138c], [0xde0000bcaa006155, 0x00000000bc322c8d]]), // tbl v0.16b, {v31.16b, v0.16b, v1.16b}, v2.16b
    (0x4e0243ff, [[0x74000055068630b3, 0x000000005528138c], [0xde0000bcaa006155, 0x00000000bc322c8d]]), // tbl v31.16b, {v31.16b, v0.16b, v1.16b}, v2.16b
    (0x4e0243c2, [[0xf20000063074d1d9, 0x0000000006868c14], [0xcc0000aa61de1c2b, 0x00000000aa008d1b]]), // tbl v2.16b, {v30.16b, v31.16b, v0.16b}, v2.16b
    (0x4e0243b0, [[0xc0000030d1f2400f, 0x000000003074149c], [0x8a0000611cccef91, 0x0000000061de1be3]]), // tbl v16.16b, {v29.16b, v30.16b, v31.16b}, v2.16b
    (0x4e1f43ff, [[0x0800005506868007, 0x0000000055281300], [0x080000bcaa008007, 0x00000000bc322c00]]), // tbl v31.16b, {v31.16b, v0.16b, v1.16b}, v31.16b
    (0x4e0253e0, [[0x74219055068630b3, 0x065e20e85528138c], [0xdeeaeebcaa006155, 0xaa80754dbc322c8d]]), // tbx v0.16b, {v31.16b, v0.16b, v1.16b}, v2.16b
    (0x4e0253ff, [[0x745bf855068630b3, 0x30ea8ca95528138c], [0xde8433bcaa006155, 0x613db786bc322c8d]]), // tbx v31.16b, {v31.16b, v0.16b, v1.16b}, v2.16b
    (0x4e0253c2, [[0xf2ff30063074d1d9, 0x807f3f3006868c14], [0xccff30aa61de1c2b, 0x807f3f30aa008d1b]]), // tbx v2.16b, {v30.16b, v31.16b, v0.16b}, v2.16b
    (0x4e0253b0, [[0xc01cc030d1f2400f, 0x799fdfb63074149c], [0x8a100d611cccef91, 0x2bb1b01361de1be3]]), // tbx v16.16b, {v29.16b, v30.16b, v31.16b}, v2.16b
    (0x4e1f53ff, [[0x08ff305506868007, 0x807f3f3055281300], [0x08ff30bcaa008007, 0x807f3f30bc322c00]]), // tbx v31.16b, {v31.16b, v0.16b, v1.16b}, v31.16b
    (0x4e0263e0, [[0x74000080068630b3, 0x000080085528138c], [0xde000080aa006155, 0x00008008bc322c8d]]), // tbl v0.16b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.16b
    (0x4e0263ff, [[0x74000080068630b3, 0x000080085528138c], [0xde000080aa006155, 0x00008008bc322c8d]]), // tbl v31.16b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.16b
    (0x4e0263c2, [[0xf20000553074d1d9, 0x0000552806868c14], [0xcc0000bc61de1c2b, 0x0000bc32aa008d1b]]), // tbl v2.16b, {v30.16b, v31.16b, v0.16b, v1.16b}, v2.16b
    (0x4e0263b0, [[0xc0000006d1f2400f, 0x000006863074149c], [0x8a0000aa1cccef91, 0x0000aa0061de1be3]]), // tbl v16.16b, {v29.16b, v30.16b, v31.16b, v0.16b}, v2.16b
    (0x4e1f63ff, [[0x0800006f06868007, 0x00006f9a55281300], [0x08000064aa008007, 0x000064b4bc322c00]]), // tbl v31.16b, {v31.16b, v0.16b, v1.16b, v2.16b}, v31.16b
    (0x4e0273e0, [[0x74219080068630b3, 0x065e80085528138c], [0xdeeaee80aa006155, 0xaa808008bc322c8d]]), // tbx v0.16b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.16b
    (0x4e0273ff, [[0x745bf880068630b3, 0x30ea80085528138c], [0xde843380aa006155, 0x613d8008bc322c8d]]), // tbx v31.16b, {v31.16b, v0.16b, v1.16b, v2.16b}, v2.16b
    (0x4e0273c2, [[0xf2ff40553074d1d9, 0x807f552806868c14], [0xccff40bc61de1c2b, 0x807fbc32aa008d1b]]), // tbx v2.16b, {v30.16b, v31.16b, v0.16b, v1.16b}, v2.16b
    (0x4e0273b0, [[0xc01cc006d1f2400f, 0x799f06863074149c], [0x8a100daa1cccef91, 0x2bb1aa0061de1be3]]), // tbx v16.16b, {v29.16b, v30.16b, v31.16b, v0.16b}, v2.16b
    (0x4e1f73ff, [[0x08ff406f06868007, 0x807f6f9a55281300], [0x08ff4064aa008007, 0x807f64b4bc322c00]]), // tbx v31.16b, {v31.16b, v0.16b, v1.16b, v2.16b}, v31.16b
];

#[rustfmt::skip]
const PERMUTE_CASES: &[OracleCase] = &[
    (0x0e023820, [[0x2502748945cc9a28, 0x0000000000000000], [0x6a6d5b271589b432, 0x0000000000000000]]), // zip1 v0.8b, v1.8b, v2.8b
    (0x4e023821, [[0x2502748945cc9a28, 0x4260ad4072b153fb], [0x6a6d5b271589b432, 0x37b37bc42f90d54a]]), // zip1 v1.16b, v1.16b, v2.16b
    (0x0e423822, [[0x25740289459acc28, 0x0000000000000000], [0x6a5b6d2715b48932, 0x0000000000000000]]), // zip1 v2.4h, v1.4h, v2.4h
    (0x4e5f3bff, [[0x572957299c749c74, 0x8c5b8c5bf86bf86b], [0xd1f2d1f2e0dee0de, 0x8d848d8433ae33ae]]), // zip1 v31.8h, v31.8h, v31.8h
    (0x0e823820, [[0x2574459a0289cc28, 0x0000000000000000], [0x6a5b15b46d278932, 0x0000000000000000]]), // zip1 v0.2s, v1.2s, v2.2s
    (0x4e823821, [[0x2574459a0289cc28, 0x42ad72536040b1fb], [0x6a5b15b46d278932, 0x377b2fd5b3c4904a]]), // zip1 v1.4s, v1.4s, v2.4s
    (0x4ec23822, [[0x6040b1fb0289cc28, 0x42ad72532574459a], [0xb3c4904a6d278932, 0x377b2fd56a5b15b4]]), // zip1 v2.2d, v1.2d, v2.2d
    (0x0e027820, [[0x4260ad4072b153fb, 0x0000000000000000], [0x37b37bc42f90d54a, 0x0000000000000000]]), // zip2 v0.8b, v1.8b, v2.8b
    (0x4e027821, [[0x76790130233c6157, 0x6f553e0029b019b8], [0xea76f2849d6df319, 0x64bcd86915cfde42]]), // zip2 v1.16b, v1.16b, v2.16b
    (0x0e427822, [[0x42ad60407253b1fb, 0x0000000000000000], [0x377bb3c42fd5904a, 0x0000000000000000]]), // zip2 v2.4h, v1.4h, v2.4h
    (0x4e5f7bff, [[0x6dd96dd98db38db3, 0x30ea30ea8ca98ca9], [0x25dd25dd2a552a55, 0x613d613db786b786]]), // zip2 v31.8h, v31.8h, v31.8h
    (0x0e827820, [[0x42ad72536040b1fb, 0x0000000000000000], [0x377b2fd5b3c4904a, 0x0000000000000000]]), // zip2 v0.2s, v1.2s, v2.2s
    (0x4e827821, [[0x7601236179303c57, 0x6f3e29195500b0b8], [0xeaf29df376846d19, 0x64d815debc69cf42]]), // zip2 v1.4s, v1.4s, v2.4s
    (0x4ec27822, [[0x5500b0b879303c57, 0x6f3e291976012361], [0xbc69cf4276846d19, 0x64d815deeaf29df3]]), // zip2 v2.2d, v1.2d, v2.2d
    (0x0e021820, [[0xad53749a40fb8928, 0x0000000000000000], [0x7bd55bb4c44a2732, 0x0000000000000000]]), // uzp1 v0.8b, v1.8b, v2.8b
    (0x4e021821, [[0x00b8305740fb8928, 0x3e190161ad53749a], [0x69428419c44a2732, 0xd8def2f37bd55bb4]]), // uzp1 v1.16b, v1.16b, v2.16b
    (0x0e421822, [[0x7253459ab1fbcc28, 0x0000000000000000], [0x2fd515b4904a8932, 0x0000000000000000]]), // uzp1 v2.4h, v1.4h, v2.4h
    (0x4e5f1bff, [[0x8ca98db3f86b9c74, 0x8ca98db3f86b9c74], [0xb7862a5533aee0de, 0xb7862a5533aee0de]]), // uzp1 v31.8h, v31.8h, v31.8h
    (0x0e821820, [[0x2574459a0289cc28, 0x0000000000000000], [0x6a5b15b46d278932, 0x0000000000000000]]), // uzp1 v0.2s, v1.2s, v2.2s
    (0x4e821821, [[0x79303c570289cc28, 0x760123612574459a], [0x76846d196d278932, 0xeaf29df36a5b15b4]]), // uzp1 v1.4s, v1.4s, v2.4s
    (0x4ec21822, [[0x6040b1fb0289cc28, 0x42ad72532574459a], [0xb3c4904a6d278932, 0x377b2fd56a5b15b4]]), // uzp1 v2.2d, v1.2d, v2.2d
    (0x0e025820, [[0x4272254560b102cc, 0x0000000000000000], [0x372f6a15b3906d89, 0x0000000000000000]]), // uzp2 v0.8b, v1.8b, v2.8b
    (0x4e025821, [[0x55b0793c60b102cc, 0x6f29762342722545], [0xbccf766db3906d89, 0x6415ea9d372f6a15]]), // uzp2 v1.16b, v1.16b, v2.16b
    (0x0e425822, [[0x42ad257460400289, 0x0000000000000000], [0x377b6a5bb3c46d27, 0x0000000000000000]]), // uzp2 v2.4h, v1.4h, v2.4h
    (0x4e5f5bff, [[0x30ea6dd98c5b5729, 0x30ea6dd98c5b5729], [0x613d25dd8d84d1f2, 0x613d25dd8d84d1f2]]), // uzp2 v31.8h, v31.8h, v31.8h
    (0x0e825820, [[0x42ad72536040b1fb, 0x0000000000000000], [0x377b2fd5b3c4904a, 0x0000000000000000]]), // uzp2 v0.2s, v1.2s, v2.2s
    (0x4e825821, [[0x5500b0b86040b1fb, 0x6f3e291942ad7253], [0xbc69cf42b3c4904a, 0x64d815de377b2fd5]]), // uzp2 v1.4s, v1.4s, v2.4s
    (0x4ec25822, [[0x5500b0b879303c57, 0x6f3e291976012361], [0xbc69cf4276846d19, 0x64d815deeaf29df3]]), // uzp2 v2.2d, v1.2d, v2.2d
    (0x0e022820, [[0xad4053fb74899a28, 0x0000000000000000], [0x7bc4d54a5b27b432, 0x0000000000000000]]), // trn1 v0.8b, v1.8b, v2.8b
    (0x4e022821, [[0xad4053fb74899a28, 0x3e0019b801306157], [0x7bc4d54a5b27b432, 0xd869de42f284f319]]), // trn1 v1.16b, v1.16b, v2.16b
    (0x0e422822, [[0x7253b1fb459acc28, 0x0000000000000000], [0x2fd5904a15b48932, 0x0000000000000000]]), // trn1 v2.4h, v1.4h, v2.4h
    (0x4e5f2bff, [[0xf86bf86b9c749c74, 0x8ca98ca98db38db3], [0x33ae33aee0dee0de, 0xb786b7862a552a55]]), // trn1 v31.8h, v31.8h, v31.8h
    (0x0e822820, [[0x2574459a0289cc28, 0x0000000000000000], [0x6a5b15b46d278932, 0x0000000000000000]]), // trn1 v0.2s, v1.2s, v2.2s
    (0x4e822821, [[0x2574459a0289cc28, 0x7601236179303c57], [0x6a5b15b46d278932, 0xeaf29df376846d19]]), // trn1 v1.4s, v1.4s, v2.4s
    (0x4ec22822, [[0x6040b1fb0289cc28, 0x42ad72532574459a], [0xb3c4904a6d278932, 0x377b2fd56a5b15b4]]), // trn1 v2.2d, v1.2d, v2.2d
    (0x0e026820, [[0x426072b1250245cc, 0x0000000000000000], [0x37b32f906a6d1589, 0x0000000000000000]]), // trn2 v0.8b, v1.8b, v2.8b
    (0x4e026821, [[0x426072b1250245cc, 0x6f5529b07679233c], [0x37b32f906a6d1589, 0x64bc15cfea769d6d]]), // trn2 v1.16b, v1.16b, v2.16b
    (0x0e426822, [[0x42ad604025740289, 0x0000000000000000], [0x377bb3c46a5b6d27, 0x0000000000000000]]), // trn2 v2.4h, v1.4h, v2.4h
    (0x4e5f6bff, [[0x8c5b8c5b57295729, 0x30ea30ea6dd96dd9], [0x8d848d84d1f2d1f2, 0x613d613d25dd25dd]]), // trn2 v31.8h, v31.8h, v31.8h
    (0x0e826820, [[0x42ad72536040b1fb, 0x0000000000000000], [0x377b2fd5b3c4904a, 0x0000000000000000]]), // trn2 v0.2s, v1.2s, v2.2s
    (0x4e826821, [[0x42ad72536040b1fb, 0x6f3e29195500b0b8], [0x377b2fd5b3c4904a, 0x64d815debc69cf42]]), // trn2 v1.4s, v1.4s, v2.4s
    (0x4ec26822, [[0x5500b0b879303c57, 0x6f3e291976012361], [0xbc69cf4276846d19, 0x64d815deeaf29df3]]), // trn2 v2.2d, v1.2d, v2.2d
    (0x2e020020, [[0x6040b1fb0289cc28, 0x0000000000000000], [0xb3c4904a6d278932, 0x0000000000000000]]), // ext v0.8b, v1.8b, v2.8b, #0
    (0x2e020821, [[0x9a6040b1fb0289cc, 0x0000000000000000], [0xb4b3c4904a6d2789, 0x0000000000000000]]), // ext v1.8b, v1.8b, v2.8b, #1
    (0x2e021022, [[0x459a6040b1fb0289, 0x0000000000000000], [0x15b4b3c4904a6d27, 0x0000000000000000]]), // ext v2.8b, v1.8b, v2.8b, #2
    (0x2e1f1bff, [[0x299c748c5bf86b57, 0x0000000000000000], [0xf2e0de8d8433aed1, 0x0000000000000000]]), // ext v31.8b, v31.8b, v31.8b, #3
    (0x2e022020, [[0x2574459a6040b1fb, 0x0000000000000000], [0x6a5b15b4b3c4904a, 0x0000000000000000]]), // ext v0.8b, v1.8b, v2.8b, #4
    (0x2e022821, [[0x532574459a6040b1, 0x0000000000000000], [0xd56a5b15b4b3c490, 0x0000000000000000]]), // ext v1.8b, v1.8b, v2.8b, #5
    (0x2e023022, [[0x72532574459a6040, 0x0000000000000000], [0x2fd56a5b15b4b3c4, 0x0000000000000000]]), // ext v2.8b, v1.8b, v2.8b, #6
    (0x2e1f3bff, [[0x5bf86b57299c748c, 0x0000000000000000], [0x8433aed1f2e0de8d, 0x0000000000000000]]), // ext v31.8b, v31.8b, v31.8b, #7
    (0x6e020020, [[0x6040b1fb0289cc28, 0x5500b0b879303c57], [0xb3c4904a6d278932, 0xbc69cf4276846d19]]), // ext v0.16b, v1.16b, v2.16b, #0
    (0x6e020821, [[0x576040b1fb0289cc, 0x9a5500b0b879303c], [0x19b3c4904a6d2789, 0xb4bc69cf4276846d]]), // ext v1.16b, v1.16b, v2.16b, #1
    (0x6e021022, [[0x3c576040b1fb0289, 0x459a5500b0b87930], [0x6d19b3c4904a6d27, 0x15b4bc69cf427684]]), // ext v2.16b, v1.16b, v2.16b, #2
    (0x6e1f1bff, [[0xd98db38c5bf86b57, 0x299c7430ea8ca96d], [0xdd2a558d8433aed1, 0xf2e0de613db78625]]), // ext v31.16b, v31.16b, v31.16b, #3
    (0x6e022020, [[0x79303c576040b1fb, 0x2574459a5500b0b8], [0x76846d19b3c4904a, 0x6a5b15b4bc69cf42]]), // ext v0.16b, v1.16b, v2.16b, #4
    (0x6e022821, [[0xb879303c576040b1, 0x532574459a5500b0], [0x4276846d19b3c490, 0xd56a5b15b4bc69cf]]), // ext v1.16b, v1.16b, v2.16b, #5
    (0x6e023022, [[0xb0b879303c576040, 0x72532574459a5500], [0xcf4276846d19b3c4, 0x2fd56a5b15b4bc69]]), // ext v2.16b, v1.16b, v2.16b, #6
    (0x6e1f3bff, [[0xea8ca96dd98db38c, 0x5bf86b57299c7430], [0x3db78625dd2a558d, 0x8433aed1f2e0de61]]), // ext v31.16b, v31.16b, v31.16b, #7
    (0x6e024020, [[0x5500b0b879303c57, 0x42ad72532574459a], [0xbc69cf4276846d19, 0x377b2fd56a5b15b4]]), // ext v0.16b, v1.16b, v2.16b, #8
    (0x6e024821, [[0x9a5500b0b879303c, 0x6142ad7253257445], [0xb4bc69cf4276846d, 0xf3377b2fd56a5b15]]), // ext v1.16b, v1.16b, v2.16b, #9
    (0x6e025022, [[0x459a5500b0b87930, 0x236142ad72532574], [0x15b4bc69cf427684, 0x9df3377b2fd56a5b]]), // ext v2.16b, v1.16b, v2.16b, #10
    (0x6e1f5bff, [[0x299c7430ea8ca96d, 0xd98db38c5bf86b57], [0xf2e0de613db78625, 0xdd2a558d8433aed1]]), // ext v31.16b, v31.16b, v31.16b, #11
    (0x6e026020, [[0x2574459a5500b0b8, 0x7601236142ad7253], [0x6a5b15b4bc69cf42, 0xeaf29df3377b2fd5]]), // ext v0.16b, v1.16b, v2.16b, #12
    (0x6e026821, [[0x532574459a5500b0, 0x197601236142ad72], [0xd56a5b15b4bc69cf, 0xdeeaf29df3377b2f]]), // ext v1.16b, v1.16b, v2.16b, #13
    (0x6e027022, [[0x72532574459a5500, 0x29197601236142ad], [0x2fd56a5b15b4bc69, 0x15deeaf29df3377b]]), // ext v2.16b, v1.16b, v2.16b, #14
    (0x6e1f7bff, [[0x5bf86b57299c7430, 0xea8ca96dd98db38c], [0x8433aed1f2e0de61, 0x3db78625dd2a558d]]), // ext v31.16b, v31.16b, v31.16b, #15
];

#[rustfmt::skip]
const REDUCTION_CASES: &[OracleCase] = &[
    (0x0e31b820, [[0x00000000000000cb, 0x0000000000000000], [0x00000000000000a0, 0x0000000000000000]]), // addv b0, v1.8b
    (0x0e31bbff, [[0x00000000000000da, 0x0000000000000000], [0x0000000000000073, 0x0000000000000000]]), // addv b31, v31.8b
    (0x4e31b820, [[0x00000000000000c4, 0x0000000000000000], [0x0000000000000056, 0x0000000000000000]]), // addv b0, v1.16b
    (0x4e31bbff, [[0x00000000000000af, 0x0000000000000000], [0x00000000000000cf, 0x0000000000000000]]), // addv b31, v31.16b
    (0x0e71b820, [[0x000000000000e0ec, 0x0000000000000000], [0x0000000000003a67, 0x0000000000000000]]), // addv h0, v1.4h
    (0x0e71bbff, [[0x0000000000007863, 0x0000000000000000], [0x0000000000007402, 0x0000000000000000]]), // addv h31, v31.4h
    (0x4e71b820, [[0x0000000000009c2b, 0x0000000000000000], [0x000000000000a9af, 0x0000000000000000]]), // addv h0, v1.8h
    (0x4e71bbff, [[0x0000000000003182, 0x0000000000000000], [0x000000000000dcf7, 0x0000000000000000]]), // addv h31, v31.8h
    (0x4eb1b820, [[0x0000000030fb6b32, 0x0000000000000000], [0x0000000053da55d7, 0x0000000000000000]]), // addv s0, v1.4s
    (0x4eb1bbff, [[0x000000008249af3b, 0x0000000000000000], [0x00000000e691f667, 0x0000000000000000]]), // addv s31, v31.4s
    (0x0e30a820, [[0x0000000000000060, 0x0000000000000000], [0x000000000000006d, 0x0000000000000000]]), // smaxv b0, v1.8b
    (0x0e30abff, [[0x0000000000000074, 0x0000000000000000], [0x0000000000000033, 0x0000000000000000]]), // smaxv b31, v31.8b
    (0x4e30a820, [[0x0000000000000079, 0x0000000000000000], [0x0000000000000076, 0x0000000000000000]]), // smaxv b0, v1.16b
    (0x4e30abff, [[0x0000000000000074, 0x0000000000000000], [0x0000000000000061, 0x0000000000000000]]), // smaxv b31, v31.16b
    (0x0e70a820, [[0x0000000000006040, 0x0000000000000000], [0x0000000000006d27, 0x0000000000000000]]), // smaxv h0, v1.4h
    (0x0e70abff, [[0x0000000000005729, 0x0000000000000000], [0x00000000000033ae, 0x0000000000000000]]), // smaxv h31, v31.4h
    (0x4e70a820, [[0x0000000000007930, 0x0000000000000000], [0x0000000000007684, 0x0000000000000000]]), // smaxv h0, v1.8h
    (0x4e70abff, [[0x0000000000006dd9, 0x0000000000000000], [0x000000000000613d, 0x0000000000000000]]), // smaxv h31, v31.8h
    (0x4eb0a820, [[0x0000000079303c57, 0x0000000000000000], [0x0000000076846d19, 0x0000000000000000]]), // smaxv s0, v1.4s
    (0x4eb0abff, [[0x000000006dd98db3, 0x0000000000000000], [0x00000000613db786, 0x0000000000000000]]), // smaxv s31, v31.4s
    (0x0e31a820, [[0x0000000000000089, 0x0000000000000000], [0x0000000000000089, 0x0000000000000000]]), // sminv b0, v1.8b
    (0x0e31abff, [[0x000000000000008c, 0x0000000000000000], [0x0000000000000084, 0x0000000000000000]]), // sminv b31, v31.8b
    (0x4e31a820, [[0x0000000000000089, 0x0000000000000000], [0x0000000000000084, 0x0000000000000000]]), // sminv b0, v1.16b
    (0x4e31abff, [[0x000000000000008c, 0x0000000000000000], [0x0000000000000084, 0x0000000000000000]]), // sminv b31, v31.16b
    (0x0e71a820, [[0x000000000000b1fb, 0x0000000000000000], [0x0000000000008932, 0x0000000000000000]]), // sminv h0, v1.4h
    (0x0e71abff, [[0x0000000000008c5b, 0x0000000000000000], [0x0000000000008d84, 0x0000000000000000]]), // sminv h31, v31.4h
    (0x4e71a820, [[0x000000000000b0b8, 0x0000000000000000], [0x0000000000008932, 0x0000000000000000]]), // sminv h0, v1.8h
    (0x4e71abff, [[0x0000000000008c5b, 0x0000000000000000], [0x0000000000008d84, 0x0000000000000000]]), // sminv h31, v31.8h
    (0x4eb1a820, [[0x000000000289cc28, 0x0000000000000000], [0x00000000b3c4904a, 0x0000000000000000]]), // sminv s0, v1.4s
    (0x4eb1abff, [[0x000000008c5bf86b, 0x0000000000000000], [0x000000008d8433ae, 0x0000000000000000]]), // sminv s31, v31.4s
    (0x2e30a820, [[0x00000000000000fb, 0x0000000000000000], [0x00000000000000c4, 0x0000000000000000]]), // umaxv b0, v1.8b
    (0x2e30abff, [[0x00000000000000f8, 0x0000000000000000], [0x00000000000000f2, 0x0000000000000000]]), // umaxv b31, v31.8b
    (0x6e30a820, [[0x00000000000000fb, 0x0000000000000000], [0x00000000000000cf, 0x0000000000000000]]), // umaxv b0, v1.16b
    (0x6e30abff, [[0x00000000000000f8, 0x0000000000000000], [0x00000000000000f2, 0x0000000000000000]]), // umaxv b31, v31.16b
    (0x2e70a820, [[0x000000000000cc28, 0x0000000000000000], [0x000000000000b3c4, 0x0000000000000000]]), // umaxv h0, v1.4h
    (0x2e70abff, [[0x000000000000f86b, 0x0000000000000000], [0x000000000000e0de, 0x0000000000000000]]), // umaxv h31, v31.4h
    (0x6e70a820, [[0x000000000000cc28, 0x0000000000000000], [0x000000000000cf42, 0x0000000000000000]]), // umaxv h0, v1.8h
    (0x6e70abff, [[0x000000000000f86b, 0x0000000000000000], [0x000000000000e0de, 0x0000000000000000]]), // umaxv h31, v31.8h
    (0x6eb0a820, [[0x0000000079303c57, 0x0000000000000000], [0x00000000bc69cf42, 0x0000000000000000]]), // umaxv s0, v1.4s
    (0x6eb0abff, [[0x000000008c5bf86b, 0x0000000000000000], [0x00000000d1f2e0de, 0x0000000000000000]]), // umaxv s31, v31.4s
    (0x2e31a820, [[0x0000000000000002, 0x0000000000000000], [0x0000000000000027, 0x0000000000000000]]), // uminv b0, v1.8b
    (0x2e31abff, [[0x0000000000000029, 0x0000000000000000], [0x0000000000000033, 0x0000000000000000]]), // uminv b31, v31.8b
    (0x6e31a820, [[0x0000000000000000, 0x0000000000000000], [0x0000000000000019, 0x0000000000000000]]), // uminv b0, v1.16b
    (0x6e31abff, [[0x0000000000000029, 0x0000000000000000], [0x0000000000000025, 0x0000000000000000]]), // uminv b31, v31.16b
    (0x2e71a820, [[0x0000000000000289, 0x0000000000000000], [0x0000000000006d27, 0x0000000000000000]]), // uminv h0, v1.4h
    (0x2e71abff, [[0x0000000000005729, 0x0000000000000000], [0x00000000000033ae, 0x0000000000000000]]), // uminv h31, v31.4h
    (0x6e71a820, [[0x0000000000000289, 0x0000000000000000], [0x0000000000006d19, 0x0000000000000000]]), // uminv h0, v1.8h
    (0x6e71abff, [[0x00000000000030ea, 0x0000000000000000], [0x00000000000025dd, 0x0000000000000000]]), // uminv h31, v31.8h
    (0x6eb1a820, [[0x000000000289cc28, 0x0000000000000000], [0x000000006d278932, 0x0000000000000000]]), // uminv s0, v1.4s
    (0x6eb1abff, [[0x0000000030ea8ca9, 0x0000000000000000], [0x0000000025dd2a55, 0x0000000000000000]]), // uminv s31, v31.4s
    (0x0e303820, [[0x000000000000ffcb, 0x0000000000000000], [0x000000000000ffa0, 0x0000000000000000]]), // saddlv h0, v1.8b
    (0x0e303bff, [[0x00000000000000da, 0x0000000000000000], [0x000000000000fe73, 0x0000000000000000]]), // saddlv h31, v31.8b
    (0x4e303820, [[0x00000000000000c4, 0x0000000000000000], [0x0000000000000056, 0x0000000000000000]]), // saddlv h0, v1.16b
    (0x4e303bff, [[0x000000000000ffaf, 0x0000000000000000], [0x000000000000fecf, 0x0000000000000000]]), // saddlv h31, v31.16b
    (0x0e703820, [[0x00000000ffffe0ec, 0x0000000000000000], [0x00000000ffff3a67, 0x0000000000000000]]), // saddlv s0, v1.4h
    (0x0e703bff, [[0x00000000ffff7863, 0x0000000000000000], [0x00000000ffff7402, 0x0000000000000000]]), // saddlv s31, v31.4h
    (0x4e703820, [[0x0000000000009c2b, 0x0000000000000000], [0x00000000ffffa9af, 0x0000000000000000]]), // saddlv s0, v1.8h
    (0x4e703bff, [[0x00000000ffff3182, 0x0000000000000000], [0x00000000ffffdcf7, 0x0000000000000000]]), // saddlv s31, v31.8h
    (0x4eb03820, [[0x0000000130fb6b32, 0x0000000000000000], [0x0000000053da55d7, 0x0000000000000000]]), // saddlv d0, v1.4s
    (0x4eb03bff, [[0x000000008249af3b, 0x0000000000000000], [0xffffffffe691f667, 0x0000000000000000]]), // saddlv d31, v31.4s
    (0x2e303820, [[0x00000000000003cb, 0x0000000000000000], [0x00000000000003a0, 0x0000000000000000]]), // uaddlv h0, v1.8b
    (0x2e303bff, [[0x00000000000003da, 0x0000000000000000], [0x0000000000000573, 0x0000000000000000]]), // uaddlv h31, v31.8b
    (0x6e303820, [[0x00000000000006c4, 0x0000000000000000], [0x0000000000000756, 0x0000000000000000]]), // uaddlv h0, v1.16b
    (0x6e303bff, [[0x00000000000008af, 0x0000000000000000], [0x00000000000008cf, 0x0000000000000000]]), // uaddlv h31, v31.16b
    (0x2e703820, [[0x000000000001e0ec, 0x0000000000000000], [0x0000000000023a67, 0x0000000000000000]]), // uaddlv s0, v1.4h
    (0x2e703bff, [[0x0000000000027863, 0x0000000000000000], [0x0000000000027402, 0x0000000000000000]]), // uaddlv s31, v31.4h
    (0x6e703820, [[0x0000000000039c2b, 0x0000000000000000], [0x000000000004a9af, 0x0000000000000000]]), // uaddlv s0, v1.8h
    (0x6e703bff, [[0x0000000000043182, 0x0000000000000000], [0x000000000003dcf7, 0x0000000000000000]]), // uaddlv s31, v31.8h
    (0x6eb03820, [[0x0000000130fb6b32, 0x0000000000000000], [0x0000000253da55d7, 0x0000000000000000]]), // uaddlv d0, v1.4s
    (0x6eb03bff, [[0x000000018249af3b, 0x0000000000000000], [0x00000001e691f667, 0x0000000000000000]]), // uaddlv d31, v31.4s
];

#[rustfmt::skip]
const PAIRWISE_CASES: &[OracleCase] = &[
    (0x0e22bc20, [[0xefc599dfa0ac8bf4, 0x0000000000000000], [0xb204c5c977da94bb, 0x0000000000000000]]), // addp v0.8b, v1.8b, v2.8b
    (0x0e22bc21, [[0xefc599dfa0ac8bf4, 0x0000000000000000], [0xb204c5c977da94bb, 0x0000000000000000]]), // addp v1.8b, v1.8b, v2.8b
    (0x0e22bc22, [[0xefc599dfa0ac8bf4, 0x0000000000000000], [0xb204c5c977da94bb, 0x0000000000000000]]), // addp v2.8b, v1.8b, v2.8b
    (0x4e22bc20, [[0x5568a993a0ac8bf4, 0xad427784efc599df], [0x2511fa8677da94bb, 0x3cf3dc90b204c5c9]]), // addp v0.16b, v1.16b, v2.16b
    (0x4e22bc21, [[0x5568a993a0ac8bf4, 0xad427784efc599df], [0x2511fa8677da94bb, 0x3cf3dc90b204c5c9]]), // addp v1.16b, v1.16b, v2.16b
    (0x4e22bc22, [[0x5568a993a0ac8bf4, 0xad427784efc599df], [0x2511fa8677da94bb, 0x3cf3dc90b204c5c9]]), // addp v2.16b, v1.16b, v2.16b
    (0x0e62bc20, [[0xb5006b0e123bceb1, 0x0000000000000000], [0x6750800f440ef659, 0x0000000000000000]]), // addp v0.4h, v1.4h, v2.4h
    (0x0e62bc21, [[0xb5006b0e123bceb1, 0x0000000000000000], [0x6750800f440ef659, 0x0000000000000000]]), // addp v1.4h, v1.4h, v2.4h
    (0x0e62bc22, [[0xb5006b0e123bceb1, 0x0000000000000000], [0x6750800f440ef659, 0x0000000000000000]]), // addp v2.4h, v1.4h, v2.4h
    (0x4e62bc20, [[0x05b8b587123bceb1, 0x98579962b5006b0e], [0x8babe39d440ef659, 0x7ab688e56750800f]]), // addp v0.8h, v1.8h, v2.8h
    (0x4e62bc21, [[0x05b8b587123bceb1, 0x98579962b5006b0e], [0x8babe39d440ef659, 0x7ab688e56750800f]]), // addp v1.8h, v1.8h, v2.8h
    (0x4e62bc22, [[0x05b8b587123bceb1, 0x98579962b5006b0e], [0x8babe39d440ef659, 0x7ab688e56750800f]]), // addp v2.8h, v1.8h, v2.8h
    (0x0ea2bc20, [[0x6821b7ed62ca7e23, 0x0000000000000000], [0xa1d6458920ec197c, 0x0000000000000000]]), // addp v0.2s, v1.2s, v2.2s
    (0x0ea2bc21, [[0x6821b7ed62ca7e23, 0x0000000000000000], [0xa1d6458920ec197c, 0x0000000000000000]]), // addp v1.2s, v1.2s, v2.2s
    (0x0ea2bc22, [[0x6821b7ed62ca7e23, 0x0000000000000000], [0xa1d6458920ec197c, 0x0000000000000000]]), // addp v2.2s, v1.2s, v2.2s
    (0x4ea2bc20, [[0xce30ed0f62ca7e23, 0xe53f4c7a6821b7ed], [0x32ee3c5b20ec197c, 0x4fcab3d1a1d64589]]), // addp v0.4s, v1.4s, v2.4s
    (0x4ea2bc21, [[0xce30ed0f62ca7e23, 0xe53f4c7a6821b7ed], [0x32ee3c5b20ec197c, 0x4fcab3d1a1d64589]]), // addp v1.4s, v1.4s, v2.4s
    (0x4ea2bc22, [[0xce30ed0f62ca7e23, 0xe53f4c7a6821b7ed], [0x32ee3c5b20ec197c, 0x4fcab3d1a1d64589]]), // addp v2.4s, v1.4s, v2.4s
    (0x4ee2bc20, [[0xb54162b37bba087f, 0xb1eb9b6c9b7568fb], [0x702e5f8ce3abf64b, 0x9c5345b4554db3a7]]), // addp v0.2d, v1.2d, v2.2d
    (0x4ee2bc21, [[0xb54162b37bba087f, 0xb1eb9b6c9b7568fb], [0x702e5f8ce3abf64b, 0x9c5345b4554db3a7]]), // addp v1.2d, v1.2d, v2.2d
    (0x4ee2bc22, [[0xb54162b37bba087f, 0xb1eb9b6c9b7568fb], [0x702e5f8ce3abf64b, 0x9c5345b4554db3a7]]), // addp v2.2d, v1.2d, v2.2d
    (0x0e22a420, [[0x4272744560fb0228, 0x0000000000000000], [0x7b2f6a15c44a6d32, 0x0000000000000000]]), // smaxp v0.8b, v1.8b, v2.8b
    (0x0e22a421, [[0x4272744560fb0228, 0x0000000000000000], [0x7b2f6a15c44a6d32, 0x0000000000000000]]), // smaxp v1.8b, v1.8b, v2.8b
    (0x0e22a422, [[0x4272744560fb0228, 0x0000000000000000], [0x7b2f6a15c44a6d32, 0x0000000000000000]]), // smaxp v2.8b, v1.8b, v2.8b
    (0x4e22a420, [[0x55b8795760fb0228, 0x6f29766142727445], [0x6942766dc44a6d32, 0x6415f2f37b2f6a15]]), // smaxp v0.16b, v1.16b, v2.16b
    (0x4e22a421, [[0x55b8795760fb0228, 0x6f29766142727445], [0x6942766dc44a6d32, 0x6415f2f37b2f6a15]]), // smaxp v1.16b, v1.16b, v2.16b
    (0x4e22a422, [[0x55b8795760fb0228, 0x6f29766142727445], [0x6942766dc44a6d32, 0x6415f2f37b2f6a15]]), // smaxp v2.16b, v1.16b, v2.16b
    (0x0e62a420, [[0x7253459a60400289, 0x0000000000000000], [0x377b6a5bb3c46d27, 0x0000000000000000]]), // smaxp v0.4h, v1.4h, v2.4h
    (0x0e62a421, [[0x7253459a60400289, 0x0000000000000000], [0x377b6a5bb3c46d27, 0x0000000000000000]]), // smaxp v1.4h, v1.4h, v2.4h
    (0x0e62a422, [[0x7253459a60400289, 0x0000000000000000], [0x377b6a5bb3c46d27, 0x0000000000000000]]), // smaxp v2.4h, v1.4h, v2.4h
    (0x4e62a420, [[0x5500793060400289, 0x6f3e76017253459a], [0xcf427684b3c46d27, 0x64d8eaf2377b6a5b]]), // smaxp v0.8h, v1.8h, v2.8h
    (0x4e62a421, [[0x5500793060400289, 0x6f3e76017253459a], [0xcf427684b3c46d27, 0x64d8eaf2377b6a5b]]), // smaxp v1.8h, v1.8h, v2.8h
    (0x4e62a422, [[0x5500793060400289, 0x6f3e76017253459a], [0xcf427684b3c46d27, 0x64d8eaf2377b6a5b]]), // smaxp v2.8h, v1.8h, v2.8h
    (0x0ea2a420, [[0x42ad72536040b1fb, 0x0000000000000000], [0x6a5b15b46d278932, 0x0000000000000000]]), // smaxp v0.2s, v1.2s, v2.2s
    (0x0ea2a421, [[0x42ad72536040b1fb, 0x0000000000000000], [0x6a5b15b46d278932, 0x0000000000000000]]), // smaxp v1.2s, v1.2s, v2.2s
    (0x0ea2a422, [[0x42ad72536040b1fb, 0x0000000000000000], [0x6a5b15b46d278932, 0x0000000000000000]]), // smaxp v2.2s, v1.2s, v2.2s
    (0x4ea2a420, [[0x79303c576040b1fb, 0x7601236142ad7253], [0x76846d196d278932, 0x64d815de6a5b15b4]]), // smaxp v0.4s, v1.4s, v2.4s
    (0x4ea2a421, [[0x79303c576040b1fb, 0x7601236142ad7253], [0x76846d196d278932, 0x64d815de6a5b15b4]]), // smaxp v1.4s, v1.4s, v2.4s
    (0x4ea2a422, [[0x79303c576040b1fb, 0x7601236142ad7253], [0x76846d196d278932, 0x64d815de6a5b15b4]]), // smaxp v2.4s, v1.4s, v2.4s
    (0x0e22ac20, [[0xad53259a40b189cc, 0x0000000000000000], [0x37d55bb4b3902789, 0x0000000000000000]]), // sminp v0.8b, v1.8b, v2.8b
    (0x0e22ac21, [[0xad53259a40b189cc, 0x0000000000000000], [0x37d55bb4b3902789, 0x0000000000000000]]), // sminp v1.8b, v1.8b, v2.8b
    (0x0e22ac22, [[0xad53259a40b189cc, 0x0000000000000000], [0x37d55bb4b3902789, 0x0000000000000000]]), // sminp v2.8b, v1.8b, v2.8b
    (0x4e22ac20, [[0x00b0303c40b189cc, 0x3e190123ad53259a], [0xbccf8419b3902789, 0xd8deea9d37d55bb4]]), // sminp v0.16b, v1.16b, v2.16b
    (0x4e22ac21, [[0x00b0303c40b189cc, 0x3e190123ad53259a], [0xbccf8419b3902789, 0xd8deea9d37d55bb4]]), // sminp v1.16b, v1.16b, v2.16b
    (0x4e22ac22, [[0x00b0303c40b189cc, 0x3e190123ad53259a], [0xbccf8419b3902789, 0xd8deea9d37d55bb4]]), // sminp v2.16b, v1.16b, v2.16b
    (0x0e62ac20, [[0x42ad2574b1fbcc28, 0x0000000000000000], [0x2fd515b4904a8932, 0x0000000000000000]]), // sminp v0.4h, v1.4h, v2.4h
    (0x0e62ac21, [[0x42ad2574b1fbcc28, 0x0000000000000000], [0x2fd515b4904a8932, 0x0000000000000000]]), // sminp v1.4h, v1.4h, v2.4h
    (0x0e62ac22, [[0x42ad2574b1fbcc28, 0x0000000000000000], [0x2fd515b4904a8932, 0x0000000000000000]]), // sminp v2.4h, v1.4h, v2.4h
    (0x4e62ac20, [[0xb0b83c57b1fbcc28, 0x2919236142ad2574], [0xbc696d19904a8932, 0x15de9df32fd515b4]]), // sminp v0.8h, v1.8h, v2.8h
    (0x4e62ac21, [[0xb0b83c57b1fbcc28, 0x2919236142ad2574], [0xbc696d19904a8932, 0x15de9df32fd515b4]]), // sminp v1.8h, v1.8h, v2.8h
    (0x4e62ac22, [[0xb0b83c57b1fbcc28, 0x2919236142ad2574], [0xbc696d19904a8932, 0x15de9df32fd515b4]]), // sminp v2.8h, v1.8h, v2.8h
    (0x0ea2ac20, [[0x2574459a0289cc28, 0x0000000000000000], [0x377b2fd5b3c4904a, 0x0000000000000000]]), // sminp v0.2s, v1.2s, v2.2s
    (0x0ea2ac21, [[0x2574459a0289cc28, 0x0000000000000000], [0x377b2fd5b3c4904a, 0x0000000000000000]]), // sminp v1.2s, v1.2s, v2.2s
    (0x0ea2ac22, [[0x2574459a0289cc28, 0x0000000000000000], [0x377b2fd5b3c4904a, 0x0000000000000000]]), // sminp v2.2s, v1.2s, v2.2s
    (0x4ea2ac20, [[0x5500b0b80289cc28, 0x6f3e29192574459a], [0xbc69cf42b3c4904a, 0xeaf29df3377b2fd5]]), // sminp v0.4s, v1.4s, v2.4s
    (0x4ea2ac21, [[0x5500b0b80289cc28, 0x6f3e29192574459a], [0xbc69cf42b3c4904a, 0xeaf29df3377b2fd5]]), // sminp v1.4s, v1.4s, v2.4s
    (0x4ea2ac22, [[0x5500b0b80289cc28, 0x6f3e29192574459a], [0xbc69cf42b3c4904a, 0xeaf29df3377b2fd5]]), // sminp v2.4s, v1.4s, v2.4s
    (0x2e22a420, [[0xad72749a60fb89cc, 0x0000000000000000], [0x7bd56ab4c4906d89, 0x0000000000000000]]), // umaxp v0.8b, v1.8b, v2.8b
    (0x2e22a421, [[0xad72749a60fb89cc, 0x0000000000000000], [0x7bd56ab4c4906d89, 0x0000000000000000]]), // umaxp v1.8b, v1.8b, v2.8b
    (0x2e22a422, [[0xad72749a60fb89cc, 0x0000000000000000], [0x7bd56ab4c4906d89, 0x0000000000000000]]), // umaxp v2.8b, v1.8b, v2.8b
    (0x6e22a420, [[0x55b8795760fb89cc, 0x6f297661ad72749a], [0xbccf846dc4906d89, 0xd8def2f37bd56ab4]]), // umaxp v0.16b, v1.16b, v2.16b
    (0x6e22a421, [[0x55b8795760fb89cc, 0x6f297661ad72749a], [0xbccf846dc4906d89, 0xd8def2f37bd56ab4]]), // umaxp v1.16b, v1.16b, v2.16b
    (0x6e22a422, [[0x55b8795760fb89cc, 0x6f297661ad72749a], [0xbccf846dc4906d89, 0xd8def2f37bd56ab4]]), // umaxp v2.16b, v1.16b, v2.16b
    (0x2e62a420, [[0x7253459ab1fbcc28, 0x0000000000000000], [0x377b6a5bb3c48932, 0x0000000000000000]]), // umaxp v0.4h, v1.4h, v2.4h
    (0x2e62a421, [[0x7253459ab1fbcc28, 0x0000000000000000], [0x377b6a5bb3c48932, 0x0000000000000000]]), // umaxp v1.4h, v1.4h, v2.4h
    (0x2e62a422, [[0x7253459ab1fbcc28, 0x0000000000000000], [0x377b6a5bb3c48932, 0x0000000000000000]]), // umaxp v2.4h, v1.4h, v2.4h
    (0x6e62a420, [[0xb0b87930b1fbcc28, 0x6f3e76017253459a], [0xcf427684b3c48932, 0x64d8eaf2377b6a5b]]), // umaxp v0.8h, v1.8h, v2.8h
    (0x6e62a421, [[0xb0b87930b1fbcc28, 0x6f3e76017253459a], [0xcf427684b3c48932, 0x64d8eaf2377b6a5b]]), // umaxp v1.8h, v1.8h, v2.8h
    (0x6e62a422, [[0xb0b87930b1fbcc28, 0x6f3e76017253459a], [0xcf427684b3c48932, 0x64d8eaf2377b6a5b]]), // umaxp v2.8h, v1.8h, v2.8h
    (0x2ea2a420, [[0x42ad72536040b1fb, 0x0000000000000000], [0x6a5b15b4b3c4904a, 0x0000000000000000]]), // umaxp v0.2s, v1.2s, v2.2s
    (0x2ea2a421, [[0x42ad72536040b1fb, 0x0000000000000000], [0x6a5b15b4b3c4904a, 0x0000000000000000]]), // umaxp v1.2s, v1.2s, v2.2s
    (0x2ea2a422, [[0x42ad72536040b1fb, 0x0000000000000000], [0x6a5b15b4b3c4904a, 0x0000000000000000]]), // umaxp v2.2s, v1.2s, v2.2s
    (0x6ea2a420, [[0x79303c576040b1fb, 0x7601236142ad7253], [0xbc69cf42b3c4904a, 0xeaf29df36a5b15b4]]), // umaxp v0.4s, v1.4s, v2.4s
    (0x6ea2a421, [[0x79303c576040b1fb, 0x7601236142ad7253], [0xbc69cf42b3c4904a, 0xeaf29df36a5b15b4]]), // umaxp v1.4s, v1.4s, v2.4s
    (0x6ea2a422, [[0x79303c576040b1fb, 0x7601236142ad7253], [0xbc69cf42b3c4904a, 0xeaf29df36a5b15b4]]), // umaxp v2.4s, v1.4s, v2.4s
    (0x2e22ac20, [[0x4253254540b10228, 0x0000000000000000], [0x372f5b15b34a2732, 0x0000000000000000]]), // uminp v0.8b, v1.8b, v2.8b
    (0x2e22ac21, [[0x4253254540b10228, 0x0000000000000000], [0x372f5b15b34a2732, 0x0000000000000000]]), // uminp v1.8b, v1.8b, v2.8b
    (0x2e22ac22, [[0x4253254540b10228, 0x0000000000000000], [0x372f5b15b34a2732, 0x0000000000000000]]), // uminp v2.8b, v1.8b, v2.8b
    (0x6e22ac20, [[0x00b0303c40b10228, 0x3e19012342532545], [0x69427619b34a2732, 0x6415ea9d372f5b15]]), // uminp v0.16b, v1.16b, v2.16b
    (0x6e22ac21, [[0x00b0303c40b10228, 0x3e19012342532545], [0x69427619b34a2732, 0x6415ea9d372f5b15]]), // uminp v1.16b, v1.16b, v2.16b
    (0x6e22ac22, [[0x00b0303c40b10228, 0x3e19012342532545], [0x69427619b34a2732, 0x6415ea9d372f5b15]]), // uminp v2.16b, v1.16b, v2.16b
    (0x2e62ac20, [[0x42ad257460400289, 0x0000000000000000], [0x2fd515b4904a6d27, 0x0000000000000000]]), // uminp v0.4h, v1.4h, v2.4h
    (0x2e62ac21, [[0x42ad257460400289, 0x0000000000000000], [0x2fd515b4904a6d27, 0x0000000000000000]]), // uminp v1.4h, v1.4h, v2.4h
    (0x2e62ac22, [[0x42ad257460400289, 0x0000000000000000], [0x2fd515b4904a6d27, 0x0000000000000000]]), // uminp v2.4h, v1.4h, v2.4h
    (0x6e62ac20, [[0x55003c5760400289, 0x2919236142ad2574], [0xbc696d19904a6d27, 0x15de9df32fd515b4]]), // uminp v0.8h, v1.8h, v2.8h
    (0x6e62ac21, [[0x55003c5760400289, 0x2919236142ad2574], [0xbc696d19904a6d27, 0x15de9df32fd515b4]]), // uminp v1.8h, v1.8h, v2.8h
    (0x6e62ac22, [[0x55003c5760400289, 0x2919236142ad2574], [0xbc696d19904a6d27, 0x15de9df32fd515b4]]), // uminp v2.8h, v1.8h, v2.8h
    (0x2ea2ac20, [[0x2574459a0289cc28, 0x0000000000000000], [0x377b2fd56d278932, 0x0000000000000000]]), // uminp v0.2s, v1.2s, v2.2s
    (0x2ea2ac21, [[0x2574459a0289cc28, 0x0000000000000000], [0x377b2fd56d278932, 0x0000000000000000]]), // uminp v1.2s, v1.2s, v2.2s
    (0x2ea2ac22, [[0x2574459a0289cc28, 0x0000000000000000], [0x377b2fd56d278932, 0x0000000000000000]]), // uminp v2.2s, v1.2s, v2.2s
    (0x6ea2ac20, [[0x5500b0b80289cc28, 0x6f3e29192574459a], [0x76846d196d278932, 0x64d815de377b2fd5]]), // uminp v0.4s, v1.4s, v2.4s
    (0x6ea2ac21, [[0x5500b0b80289cc28, 0x6f3e29192574459a], [0x76846d196d278932, 0x64d815de377b2fd5]]), // uminp v1.4s, v1.4s, v2.4s
    (0x6ea2ac22, [[0x5500b0b80289cc28, 0x6f3e29192574459a], [0x76846d196d278932, 0x64d815de377b2fd5]]), // uminp v2.4s, v1.4s, v2.4s
    (0x5ef1b820, [[0xb54162b37bba087f, 0x0000000000000000], [0x702e5f8ce3abf64b, 0x0000000000000000]]), // addp d0, v1.2d
    (0x5ef1bbff, [[0xbd468514c5032a27, 0x0000000000000000], [0xeec1eb34f7d00b33, 0x0000000000000000]]), // addp d31, v31.2d
    (0x0e202820, [[0x00a0ffacff8bfff4, 0x0000000000000000], [0xff77ffda0094ffbb, 0x0000000000000000]]), // saddlp v0.4h, v1.8b
    (0x0e202bff, [[0xffe7006300800010, 0x0000000000000000], [0xff11ffe1ffc3ffbe, 0x0000000000000000]]), // saddlp v31.4h, v31.8b
    (0x4e202820, [[0x00a0ffacff8bfff4, 0x0055ff6800a90093], [0xff77ffda0094ffbb, 0x00250011fffa0086]]), // saddlp v0.8h, v1.16b
    (0x4e202bff, [[0xffe7006300800010, 0x001aff350046ff40], [0xff11ffe1ffc3ffbe, 0x009eff3d0002007f]]), // saddlp v31.8h, v31.16b
    (0x0e602820, [[0x0000123bffffceb1, 0x0000000000000000], [0xffff440efffff659, 0x0000000000000000]]), // saddlp v0.2s, v1.4h
    (0x0e602bff, [[0xffff84c6fffff39d, 0x0000000000000000], [0xffffc132ffffb2d0, 0x0000000000000000]]), // saddlp v31.2s, v31.4h
    (0x4e602820, [[0x0000123bffffceb1, 0x000005b80000b587], [0xffff440efffff659, 0xffff8bab0000e39d]]), // saddlp v0.4s, v1.8h
    (0x4e602bff, [[0xffff84c6fffff39d, 0xffffbd93fffffb8c], [0xffffc132ffffb2d0, 0x000018c300005032]]), // saddlp v31.4s, v31.8h
    (0x0ea02820, [[0x0000000062ca7e23, 0x0000000000000000], [0x0000000020ec197c, 0x0000000000000000]]), // saddlp v0.1d, v1.2s
    (0x0ea02bff, [[0xffffffffe38594df, 0x0000000000000000], [0xffffffff5f77148c, 0x0000000000000000]]), // saddlp v31.1d, v31.2s
    (0x4ea02820, [[0x0000000062ca7e23, 0x00000000ce30ed0f], [0x0000000020ec197c, 0x0000000032ee3c5b]]), // saddlp v0.2d, v1.4s
    (0x4ea02bff, [[0xffffffffe38594df, 0x000000009ec41a5c], [0xffffffff5f77148c, 0x00000000871ae1db]]), // saddlp v31.2d, v31.4s
    (0x2e202820, [[0x00a001ac008b00f4, 0x0000000000000000], [0x017700da009400bb, 0x0000000000000000]]), // uaddlp v0.4h, v1.8b
    (0x2e202bff, [[0x00e7016300800110, 0x0000000000000000], [0x011100e101c301be, 0x0000000000000000]]), // uaddlp v31.4h, v31.8b
    (0x6e202820, [[0x00a001ac008b00f4, 0x0055016800a90093], [0x017700da009400bb, 0x0125011100fa0086]]), // uaddlp v0.8h, v1.16b
    (0x6e202bff, [[0x00e7016300800110, 0x011a013501460140], [0x011100e101c301be, 0x009e013d0102007f]]), // uaddlp v31.8h, v31.16b
    (0x2e602820, [[0x0001123b0000ceb1, 0x0000000000000000], [0x0001440e0000f659, 0x0000000000000000]]), // uaddlp v0.2s, v1.4h
    (0x2e602bff, [[0x000184c60000f39d, 0x0000000000000000], [0x0000c1320001b2d0, 0x0000000000000000]]), // uaddlp v31.2s, v31.4h
    (0x6e602820, [[0x0001123b0000ceb1, 0x000105b80000b587], [0x0001440e0000f659, 0x00018bab0000e39d]]), // uaddlp v0.4s, v1.8h
    (0x6e602bff, [[0x000184c60000f39d, 0x0000bd930000fb8c], [0x0000c1320001b2d0, 0x000118c300005032]]), // uaddlp v31.4s, v31.8h
    (0x2ea02820, [[0x0000000062ca7e23, 0x0000000000000000], [0x0000000120ec197c, 0x0000000000000000]]), // uaddlp v0.1d, v1.2s
    (0x2ea02bff, [[0x00000000e38594df, 0x0000000000000000], [0x000000015f77148c, 0x0000000000000000]]), // uaddlp v31.1d, v31.2s
    (0x6ea02820, [[0x0000000062ca7e23, 0x00000000ce30ed0f], [0x0000000120ec197c, 0x0000000132ee3c5b]]), // uaddlp v0.2d, v1.4s
    (0x6ea02bff, [[0x00000000e38594df, 0x000000009ec41a5c], [0x000000015f77148c, 0x00000000871ae1db]]), // uaddlp v31.2d, v31.4s
    (0x0e206820, [[0x13c1904d43293f7a, 0x0000000000000000], [0x2c61edfbbfdabbbb, 0x0000000000000000]]), // sadalp v0.4h, v1.8b
    (0x0e206bff, [[0x8c42f8ce57a99c84, 0x0000000000000000], [0x8c95338fd1b5e09c, 0x0000000000000000]]), // sadalp v31.4h, v31.8b
    (0x4e206820, [[0x13c1904d43293f7a, 0x06b320501d632670], [0x2c61edfbbfdabbbb, 0xaaa5755e1a148dd5]]), // sadalp v0.8h, v1.16b
    (0x4e206bff, [[0x8c42f8ce57a99c84, 0x31048bde6e1f8cf3], [0x8c95338fd1b5e09c, 0x61dbb6c325df2ad4]]), // sadalp v31.8h, v31.16b
    (0x0e606820, [[0x1321a2dc439e0e37, 0x0000000000000000], [0x2cea322fbf46b259, 0x0000000000000000]]), // sadalp v0.2s, v1.4h
    (0x0e606bff, [[0x8c5b7d3157299011, 0x0000000000000000], [0x8d83f4e0d1f293ae, 0x0000000000000000]]), // sadalp v31.2s, v31.4h
    (0x4e606820, [[0x1321a2dc439e0e37, 0x065e26a01cbadb64], [0x2cea322fbf46b259, 0xaa8000f81a1b70ec]]), // sadalp v0.4s, v1.8h
    (0x4e606bff, [[0x8c5b7d3157299011, 0x30ea4a3c6dd9893f], [0x8d83f4e0d1f293ae, 0x613dd04925dd7a87]]), // sadalp v31.4s, v31.8h
    (0x0ea06820, [[0x132190a1a668bda9, 0x0000000000000000], [0x2ceaee21e032d57c, 0x0000000000000000]]), // sadalp v0.1d, v1.2s
    (0x0ea06bff, [[0x8c5bf86b3aaf3153, 0x0000000000000000], [0x8d8433ae3169f56a, 0x0000000000000000]]), // sadalp v31.1d, v31.2s
    (0x4ea06820, [[0x132190a1a668bda9, 0x065e20e8eaeb12ec], [0x2ceaee21e032d57c, 0xaa80754d4d08c9aa]]), // sadalp v0.2d, v1.4s
    (0x4ea06bff, [[0x8c5bf86b3aaf3153, 0x30ea8caa0c9da80f], [0x8d8433ae3169f56a, 0x613db786acf80c30]]), // sadalp v31.2d, v31.4s
    (0x2e206820, [[0x13c1924d4429407a, 0x0000000000000000], [0x2e61eefbbfdabcbb, 0x0000000000000000]]), // uadalp v0.4h, v1.8b
    (0x2e206bff, [[0x8d42f9ce57a99d84, 0x0000000000000000], [0x8e95348fd3b5e29c, 0x0000000000000000]]), // uadalp v31.4h, v31.8b
    (0x6e206820, [[0x13c1924d4429407a, 0x06b322501d632670], [0x2e61eefbbfdabcbb, 0xaba5765e1b148dd5]]), // uadalp v0.8h, v1.16b
    (0x6e206bff, [[0x8d42f9ce57a99d84, 0x32048dde6f1f8ef3], [0x8e95348fd3b5e29c, 0x61dbb8c326df2ad4]]), // uadalp v31.8h, v31.16b
    (0x2e606820, [[0x1322a2dc439f0e37, 0x0000000000000000], [0x2cec322fbf47b259, 0x0000000000000000]]), // uadalp v0.2s, v1.4h
    (0x2e606bff, [[0x8c5d7d31572a9011, 0x0000000000000000], [0x8d84f4e0d1f493ae, 0x0000000000000000]]), // uadalp v31.2s, v31.4h
    (0x6e606820, [[0x1322a2dc439f0e37, 0x065f26a01cbadb64], [0x2cec322fbf47b259, 0xaa8200f81a1b70ec]]), // uadalp v0.4s, v1.8h
    (0x6e606bff, [[0x8c5d7d31572a9011, 0x30eb4a3c6dda893f], [0x8d84f4e0d1f493ae, 0x613ed04925dd7a87]]), // uadalp v31.4s, v31.8h
    (0x2ea06820, [[0x132190a1a668bda9, 0x0000000000000000], [0x2ceaee22e032d57c, 0x0000000000000000]]), // uadalp v0.1d, v1.2s
    (0x2ea06bff, [[0x8c5bf86c3aaf3153, 0x0000000000000000], [0x8d8433b03169f56a, 0x0000000000000000]]), // uadalp v31.1d, v31.2s
    (0x6ea06820, [[0x132190a1a668bda9, 0x065e20e8eaeb12ec], [0x2ceaee22e032d57c, 0xaa80754e4d08c9aa]]), // uadalp v0.2d, v1.4s
    (0x6ea06bff, [[0x8c5bf86c3aaf3153, 0x30ea8caa0c9da80f], [0x8d8433b03169f56a, 0x613db786acf80c30]]), // uadalp v31.2d, v31.4s
];

#[rustfmt::skip]
const RESERVED: &[u32] = &[
    0x0e020820,
    0x0e024820,
    0x0e420020,
    0x0e420820,
    0x0e421020,
    0x0e422020,
    0x0e423020,
    0x0e424020,
    0x0e424820,
    0x0e425020,
    0x0e426020,
    0x0e427020,
    0x0e820020,
    0x0e820820,
    0x0e821020,
    0x0e822020,
    0x0e823020,
    0x0e824020,
    0x0e824820,
    0x0e825020,
    0x0e826020,
    0x0e827020,
    0x0eb03820,
    0x0eb0a820,
    0x0eb1a820,
    0x0eb1b820,
    0x0ec20020,
    0x0ec20820,
    0x0ec21020,
    0x0ec21820,
    0x0ec22020,
    0x0ec22820,
    0x0ec23020,
    0x0ec23820,
    0x0ec24020,
    0x0ec24820,
    0x0ec25020,
    0x0ec25820,
    0x0ec26020,
    0x0ec26820,
    0x0ec27020,
    0x0ec27820,
    0x0ee02820,
    0x0ee06820,
    0x0ee2a420,
    0x0ee2ac20,
    0x0ee2bc20,
    0x0ef03820,
    0x0ef0a820,
    0x0ef1a820,
    0x0ef1b820,
    0x2e024020,
    0x2e024820,
    0x2e025020,
    0x2e025820,
    0x2e026020,
    0x2e026820,
    0x2e027020,
    0x2e027820,
    0x2e028020,
    0x2e31b820,
    0x2e420020,
    0x2e71b820,
    0x2e820020,
    0x2eb03820,
    0x2eb0a820,
    0x2eb1a820,
    0x2ec20020,
    0x2ee02820,
    0x2ee06820,
    0x2ee2a420,
    0x2ee2ac20,
    0x2ef03820,
    0x2ef0a820,
    0x2ef1a820,
    0x4e020820,
    0x4e024820,
    0x4e420020,
    0x4e420820,
    0x4e421020,
    0x4e422020,
    0x4e423020,
    0x4e424020,
    0x4e424820,
    0x4e425020,
    0x4e426020,
    0x4e427020,
    0x4e820020,
    0x4e820820,
    0x4e821020,
    0x4e822020,
    0x4e823020,
    0x4e824020,
    0x4e824820,
    0x4e825020,
    0x4e826020,
    0x4e827020,
    0x4e829820,
    0x4ea2b820,
    0x4eb3b820,
    0x4ec20020,
    0x4ec20820,
    0x4ec21020,
    0x4ec22020,
    0x4ec23020,
    0x4ec24020,
    0x4ec24820,
    0x4ec25020,
    0x4ec26020,
    0x4ec27020,
    0x4ee02820,
    0x4ee06820,
    0x4ee2a420,
    0x4ee2ac20,
    0x4ef03820,
    0x4ef0a820,
    0x4ef1a820,
    0x4ef1b820,
    0x5e31b820,
    0x5e71b820,
    0x5eb1b820,
    0x6e028020,
    0x6e31b820,
    0x6e420020,
    0x6e71b820,
    0x6e820020,
    0x6eb1b820,
    0x6ec20020,
    0x6ee02820,
    0x6ee06820,
    0x6ee2a420,
    0x6ee2ac20,
    0x6ef03820,
    0x6ef0a820,
    0x6ef1a820,
];
// END ORACLE CONSTANTS
