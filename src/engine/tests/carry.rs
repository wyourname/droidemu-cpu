use super::*;
use crate::decoder::{A32Inst, decode_a32, decode_thumb32};

const BASE: u64 = 0x1_0000;
const EXTRA: u32 = 0x080a_0010;
const C: u32 = 1 << 29;
const V: u32 = 1 << 28;

fn state(thumb: bool, flags: u32) -> CpuState {
    let mut state = CpuState {
        pc: BASE,
        sp: 0x1234_5678,
        fpcr: 0x0140_0000,
        fpsr: 0x0800_009f,
        vregs: [[0x1122_3344_5566_7788, 0xffee_ddcc_bbaa_0099]; 32],
        ..Default::default()
    };
    state.write_cpsr(EXTRA | flags | (u32::from(thumb) << 5));
    state.exclusive.set(BASE + 0x800, 0x7654_3210);
    state
}

fn encoding(word: u32, thumb: bool) -> Vec<u8> {
    if thumb && word <= 0xffff {
        (word as u16).to_le_bytes().to_vec()
    } else if thumb {
        word.rotate_left(16).to_le_bytes().to_vec()
    } else {
        word.to_le_bytes().to_vec()
    }
}

fn assert_state(actual: &CpuState, expected: &CpuState) {
    assert_eq!(actual.regs, expected.regs);
    assert_eq!(actual.sp, expected.sp);
    assert_eq!(actual.pc, expected.pc);
    assert_eq!(actual.read_cpsr(), expected.read_cpsr());
    assert_eq!(actual.vregs, expected.vregs);
    assert_eq!((actual.fpcr, actual.fpsr), (expected.fpcr, expected.fpsr));
    assert_eq!(actual.exclusive, expected.exclusive);
}

fn assert_program(body: &[u8], initial: &CpuState, expected: &CpuState, body_count: usize) {
    let mut mem = FastTestMemory::new(BASE, 1, true);
    mem.space = Some(AddressSpaceId::fresh());
    mem.write_raw(BASE, body);
    let stop = BASE + body.len() as u64;
    if initial.thumb_mode {
        mem.write_raw(stop, &0xdf42u16.to_le_bytes());
    } else {
        mem.write_words(stop, &[0xef00_0042]);
    }
    let mut expected = expected.clone();
    expected.pc = stop;
    let bytes = mem.snapshot();
    let mut stepped = initial.clone();
    for _ in 0..body_count {
        let step = interp::step(&mut stepped, &mem, GuestArch::AArch32).unwrap();
        assert_eq!(step.result, ExecResult::Continue);
    }
    assert_eq!(
        interp::step(&mut stepped, &mem, GuestArch::AArch32)
            .unwrap()
            .result,
        ExecResult::Svc(0x42)
    );
    assert_state(&stepped, &expected);
    for enable_jit in [false, true] {
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 1,
        });
        // Register/Carry operations may use the cached interpreter; do not count
        // an enabled JIT as evidence that these instructions were lowered natively.
        for _ in 0..3 {
            let mut actual = initial.clone();
            let (exit, retired) = engine.run(
                &mut actual,
                &mem,
                GuestArch::AArch32,
                u64::MAX,
                body_count + 1,
            );
            assert!(
                matches!(exit, RunExit::Svc { pc, imm: 0x42 } if pc == stop),
                "{exit:?}"
            );
            assert_eq!(retired, body_count + 1);
            assert_state(&actual, &expected);
        }
    }
    assert_eq!(
        mem.snapshot(),
        bytes,
        "data processing must not write memory"
    );
}

#[test]
fn carry_register_shift_counts_are_bytes_and_preserve_v() {
    // value = 0x80000001; columns LSL, LSR, ASR, ROR. Each result and
    // nonzero-count Carry is an architectural constant, not a shift-helper oracle.
    for (count, results, carries) in [
        (0, [0x8000_0001; 4], [false; 4]),
        (1, [2, 0x4000_0000, 0xc000_0000, 0xc000_0000], [true; 4]),
        (31, [0x8000_0000, 1, 0xffff_ffff, 3], [false; 4]),
        (32, [0, 0, 0xffff_ffff, 0x8000_0001], [true; 4]),
        (
            33,
            [0, 0, 0xffff_ffff, 0xc000_0000],
            [false, false, true, true],
        ),
        (255, [0, 0, 0xffff_ffff, 3], [false, false, true, false]),
        (256, [0x8000_0001; 4], [false; 4]),
        (288, [0, 0, 0xffff_ffff, 0x8000_0001], [true; 4]),
    ] {
        for (thumb, words) in [
            (false, [0xe1b0_0211, 0xe1b0_0231, 0xe1b0_0251, 0xe1b0_0271]),
            (true, [0x4090, 0x40d0, 0x4110, 0x41d0]),
            (true, [0xfa11_f002, 0xfa31_f002, 0xfa51_f002, 0xfa71_f002]),
        ] {
            for (kind, word) in words.into_iter().enumerate() {
                for carry in [false, true] {
                    let mut initial = state(thumb, V | if carry { C } else { 0 });
                    initial.regs[0] = 0x8000_0001;
                    initial.regs[1] = 0x8000_0001;
                    initial.regs[2] = count;
                    let mut expected = initial.clone();
                    expected.regs[0] = results[kind];
                    let out_c = if count as u8 == 0 {
                        carry
                    } else {
                        carries[kind]
                    };
                    expected.nzcv = (results[kind] as u32 & 0x8000_0000)
                        | (u32::from(results[kind] == 0) << 30)
                        | (u32::from(out_c) << 29)
                        | V;
                    assert_program(&encoding(word, thumb), &initial, &expected, 1);
                }
            }
        }
    }
}

#[test]
fn carry_adc_sbc_and_rsc_use_unfolded_input_carry() {
    for (arm, narrow, wide, lhs, rhs, carry, result, flags) in [
        (
            0xe0b1_0002,
            0x4150,
            0xeb51_0002,
            0,
            0xffff_ffff,
            true,
            0,
            0x6000_0000,
        ),
        (
            0xe0b1_0002,
            0x4150,
            0xeb51_0002,
            0,
            0x7fff_ffff,
            true,
            0x8000_0000,
            0x9000_0000,
        ),
        (
            0xe0b1_0002,
            0x4150,
            0xeb51_0002,
            0xffff_ffff,
            0,
            true,
            0,
            0x6000_0000,
        ),
        (
            0xe0d1_0002,
            0x4190,
            0xeb71_0002,
            0,
            0,
            false,
            0xffff_ffff,
            0x8000_0000,
        ),
        (
            0xe0d1_0002,
            0x4190,
            0xeb71_0002,
            0x8000_0000,
            0x7fff_ffff,
            false,
            0,
            0x7000_0000,
        ),
    ] {
        for (thumb, word) in [(false, arm), (true, narrow), (true, wide)] {
            let mut initial = state(thumb, V | if carry { C } else { 0 });
            initial.regs[0] = lhs;
            initial.regs[1] = lhs;
            initial.regs[2] = rhs;
            let mut expected = initial.clone();
            expected.regs[0] = result;
            expected.nzcv = flags;
            assert_program(&encoding(word, thumb), &initial, &expected, 1);
        }
    }
    for (thumb, word, lhs, rhs, carry, result, flags) in [
        (false, 0xe0f1_0002, 0, 0, false, 0xffff_ffff, 0x8000_0000),
        (false, 0xe0b1_0082, 0, 0x8000_0000, false, 0, 0x4000_0000),
        (true, 0xeb51_0042, 0, 0x8000_0000, false, 0, 0x4000_0000),
        (
            false,
            0xe0b1_0062,
            0xffff_ffff,
            2,
            true,
            0x8000_0001,
            0xa000_0000,
        ),
        (
            true,
            0xeb51_0032,
            0xffff_ffff,
            2,
            true,
            0x8000_0001,
            0xa000_0000,
        ),
    ] {
        let mut initial = state(thumb, V | if carry { C } else { 0 });
        initial.regs[1] = lhs;
        initial.regs[2] = rhs;
        let mut expected = initial.clone();
        expected.regs[0] = result;
        expected.nzcv = flags;
        assert_program(&encoding(word, thumb), &initial, &expected, 1);
    }
}

#[test]
fn carry_rrx_thumb_immediates_orn_and_multiply_preserve_partial_flags() {
    for (thumb, word, inputs, flags, result, output_flags) in [
        (
            false,
            0xe1b0_0061,
            [0, 2, 0],
            C | V,
            0x8000_0001,
            0x9000_0000,
        ),
        (false, 0xe1a0_0061, [0, 2, 0], C | V, 0x8000_0001, C | V),
        (
            true,
            0xea5f_0031,
            [0, 2, 0],
            C | V,
            0x8000_0001,
            0x9000_0000,
        ),
        (true, 0xf45f_7081, [0, 0, 0], C | V, 0x102, V),
        (true, 0xf05f_2080, [0, 0, 0], V, 0x8000_8000, 0x9000_0000),
        (true, 0xea71_0052, [0, 0, 1], V, 0xffff_ffff, 0xb000_0000),
        (
            true,
            0xf471_7081,
            [0, 0, 0],
            C | V,
            0xffff_fefd,
            0x9000_0000,
        ),
        (true, 0x4348, [0x8000_0000, 2, 0], C | V, 0, 0x7000_0000),
        (true, 0x4008, [0xffff_ffff, 0, 0], C | V, 0, 0x7000_0000),
        (true, 0x43c8, [0, 0, 0], C | V, 0xffff_ffff, 0xb000_0000),
    ] {
        let mut initial = state(thumb, flags);
        initial.regs[..3].copy_from_slice(&inputs);
        let mut expected = initial.clone();
        expected.regs[0] = result;
        expected.nzcv = output_flags;
        assert_program(&encoding(word, thumb), &initial, &expected, 1);
    }
}

#[test]
fn carry_register_shifts_in_it_do_not_write_implicit_flags() {
    // IT EQ; LSLEQ r0,r2, with no explicit S inside IT.
    for (flags, result) in [(0x7000_0000, 0), (0x3000_0000, 0x8000_0001)] {
        let mut initial = state(true, flags);
        initial.regs[0] = 0x8000_0001;
        initial.regs[2] = 32;
        let mut expected = initial.clone();
        expected.regs[0] = result;
        assert_program(&[0x08, 0xbf, 0x90, 0x40], &initial, &expected, 2);
    }
}

#[test]
fn carry_register_addressing_uses_rrx_and_unsigned_word_wrapping() {
    // LDR encodings; toggling L and B supplies STR/LDRB/STRB as well.
    for (word, carry, base, rm, address, writeback) in [
        (0xe791_0062, false, 0x2000, 1, 0x2000, 0x2000),
        (0xe791_0062, true, 0x8000_2000, 2, 0x2001, 0x8000_2000),
        (0xe791_0002, true, 0x2000, 0xffff_fff0, 0x1ff0, 0x2000),
        (0xe7b1_0002, true, 0x2000, 0xffff_fff0, 0x1ff0, 0x1ff0),
        (0xe691_0002, true, 0x2000, 0xffff_fff0, 0x2000, 0x1ff0),
        (0xe711_0002, true, 0x2000, 0xffff_fff0, 0x2010, 0x2000),
        (0xe731_0002, true, 0x2000, 0xffff_fff0, 0x2010, 0x2010),
        (0xe611_0002, true, 0x2000, 0xffff_fff0, 0x2000, 0x2010),
    ] {
        for byte in [false, true] {
            for load in [false, true] {
                let opcode =
                    (word & !(1 << 20)) | (u32::from(load) << 20) | (u32::from(byte) << 22);
                let mut mem = FastTestMemory::new(0, 17, true);
                mem.space = Some(AddressSpaceId::fresh());
                mem.write_words(BASE, &[opcode, 0xef00_0042]);
                for enable_jit in [false, true] {
                    let mut engine = ExecutionEngine::new(EngineConfig {
                        enable_jit,
                        jit_threshold: 1,
                    });
                    for pass in 0..3 {
                        mem.write_u32(address, 0x1122_3344).unwrap();
                        let mut expected_memory = mem.snapshot();
                        let mut actual = state(false, V | if carry { C } else { 0 });
                        actual.regs[0] = 0xaabb_ccdd;
                        actual.regs[1] = base;
                        actual.regs[2] = rm;
                        let mut expected = actual.clone();
                        expected.pc = BASE + 4;
                        expected.regs[1] = writeback;
                        if load {
                            expected.regs[0] = if byte { 0x44 } else { 0x1122_3344 };
                        } else {
                            let data = 0xaabb_ccddu32.to_le_bytes();
                            let size = if byte { 1 } else { 4 };
                            expected_memory[address as usize..address as usize + size]
                                .copy_from_slice(&data[..size]);
                        }
                        let before = engine.stats();
                        let (exit, retired) =
                            engine.run(&mut actual, &mem, GuestArch::AArch32, u64::MAX, 2);
                        assert!(
                            matches!(exit, RunExit::Svc { imm: 0x42, .. }),
                            "{opcode:#x}: {exit:?}"
                        );
                        assert_eq!(retired, 2);
                        assert_state(&actual, &expected);
                        assert_eq!(mem.snapshot(), expected_memory);
                        if enable_jit && before.jit.native_enabled && pass > 0 && word & 0x60 == 0 {
                            assert_eq!(engine.stats().jit_entries - before.jit_entries, 1);
                            assert_eq!(
                                engine.stats().native_instructions - before.native_instructions,
                                2
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn carry_invalid_register_shifts_and_zero_replications_are_rejected() {
    for word in [0xe1b0_f211, 0xe1b0_021f, 0xe1b0_0f11] {
        assert_eq!(decode_a32(word).unwrap(), A32Inst::Unimplemented(word));
    }
    for word in [
        0xfa1f_f002,
        0xfa11_ff02,
        0xfa11_f00f,
        0xf05f_1000,
        0xf05f_2000,
        0xf05f_3000,
    ] {
        assert_eq!(decode_thumb32(word).unwrap(), A32Inst::Unimplemented(word));
    }
}
