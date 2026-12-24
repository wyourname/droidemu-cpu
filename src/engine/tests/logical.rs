use super::*;
use crate::decoder::{A64Inst, decode_a64};
use crate::ir::{LogicalOp, Width};

const BASE: u64 = 0x1_0000;
const INITIAL: u32 = 0x3000_0000;
const N: u32 = 0x8000_0000;
const Z: u32 = 0x4000_0000;

#[test]
fn shifted_logical_registers_use_the_encoded_width_and_flags() {
    use LogicalOp::*;
    use Width::*;

    let mut state = CpuState::default();
    state.regs[0] = u64::MAX;
    state.regs[1] = 0xc000_0001_8000_0004;
    state.regs[2] = 0x9000_0001_8000_0003;
    state.nzcv = INITIAL;

    // llvm-mc -triple=aarch64 -show-encoding, with Rd=0, Rn=1, Rm=2.
    for (word, op, width, shift, amount, expected, flags) in [
        (0x0ac2_0420, And, W32, 3, 1, 0x8000_0000, INITIAL),
        (0x2a42_7c20, Orr, W32, 1, 31, 0x8000_0005, INITIAL),
        (0x4a82_7c20, Eor, W32, 2, 31, 0x7fff_fffb, INITIAL),
        (0x6a02_7c20, Ands, W32, 0, 31, 0x8000_0000, N),
        (0x0a22_0420, Bic, W32, 0, 1, 0x8000_0000, INITIAL),
        (0x2a62_0420, Orn, W32, 1, 1, 0xbfff_fffe, INITIAL),
        (0x4ae2_1020, Eon, W32, 3, 4, 0x47ff_fffb, INITIAL),
        (0x6aa2_7c20, Bics, W32, 2, 31, 0, Z),
        (0x8a42_fc20, And, W64, 1, 63, 0, INITIAL),
        (0xaac2_fc20, Orr, W64, 3, 63, 0xe000_0003_8000_0007, INITIAL),
        (0xcac2_8020, Eor, W64, 3, 32, 0x4000_0002_1000_0005, INITIAL),
        (0xeac2_0420, Ands, W64, 3, 1, 0xc000_0000_8000_0000, N),
        (0x8aa2_fc20, Bic, W64, 2, 63, 0, INITIAL),
        (0xaa22_8020, Orn, W64, 0, 32, 0xffff_fffd_ffff_ffff, INITIAL),
        (0xca62_8020, Eon, W64, 1, 32, 0x3fff_fffe_efff_fffa, INITIAL),
        (0xea22_0420, Bics, W64, 0, 1, 0xc000_0000_8000_0000, N),
    ] {
        assert_eq!(
            decode_a64(word).unwrap(),
            A64Inst::LogicalReg {
                op,
                width,
                rd: 0,
                rn: 1,
                rm: 2,
                shift,
                amount,
            }
        );
        let (result, stats) = run_differential(&[word], &state, &[], BASE + 4);
        assert_eq!(
            (result.regs[0], result.nzcv),
            (expected, flags),
            "{word:#x}"
        );
        if cfg!(all(
            feature = "jit",
            target_arch = "x86_64",
            any(unix, windows)
        )) {
            assert_eq!(stats.native_instructions, 1, "{word:#x}");
        }
    }
}

#[test]
fn logical_aliases_use_zero_registers_and_read_before_write() {
    let mut state = CpuState {
        sp: 0x1234,
        nzcv: INITIAL,
        ..Default::default()
    };
    state.regs[1] = 0xffff_ffff_8000_0005;
    state.regs[2] = 0xffff_ffff_8000_0003;
    let code = [
        0x2a02_03e0, // mov w0, w2
        0x2ac2_0422, // orr w2, w1, w2, ror #1
        0x6ac2_043f, // tst w1, w2, ror #1
    ];
    let (result, _) = run_differential(&code, &state, &[], BASE + 12);
    assert_eq!(result.regs[0], 0x8000_0003);
    assert_eq!(result.regs[2], 0xc000_0005);
    assert_eq!(result.nzcv, N);
    assert_eq!(result.sp, state.sp);

    for (word, expected, flags) in [
        (0x2a22_03e0, 0x7fff_fffc, INITIAL), // mvn w0, w2
        (0x6a3f_0020, 0x8000_0005, N),       // bics w0, w1, wzr
        (0xea21_003f, 0, Z),                 // bics xzr, x1, x1
        (0xea42_fc20, 1, 0),                 // ands x0, x1, x2, lsr #63
    ] {
        let (result, _) = run_differential(&[word], &state, &[], BASE + 4);
        assert_eq!(
            (result.regs[0], result.nzcv),
            (expected, flags),
            "{word:#x}"
        );
        assert_eq!(result.sp, state.sp);
    }
}

#[test]
fn word_logical_registers_reject_reserved_shift_amounts() {
    for word in [0x0a02_8020, 0x4ac2_8020, 0x6ae2_fc20] {
        assert_eq!(decode_a64(word).unwrap(), A64Inst::Unimplemented(word));
    }
}
