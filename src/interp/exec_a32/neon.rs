use crate::callback::MemoryCallbacks;
use crate::decoder::{
    A32Inst, NeonAesOp, NeonNarrowMode, NeonNarrowOp, NeonPostIndex, NeonSha1ThreeOp,
    NeonSha1TwoOp, NeonSha256ThreeOp, NeonStructureMode, NeonThreeSameOp,
};
use crate::error::Result;
use crate::interp::ExecResult;
use crate::interp::crypto::{
    Sha1HashFunction, aes_mix_columns, aes_round, sha1_fixed_rotate, sha1_hash, sha1_schedule0,
    sha1_schedule1, sha256_hash, sha256_schedule0, sha256_schedule1, words_from_u64x2,
    words_to_u64x2,
};
use crate::state::CpuState;

use super::helpers::{read_a32_reg, write_a32_reg};

const FPSCR_QC: u32 = 1 << 27;

pub fn execute(
    state: &mut CpuState,
    inst: &A32Inst,
    mem: &dyn MemoryCallbacks,
    current_pc: u64,
) -> Result<Option<ExecResult>> {
    if let A32Inst::NeonLoadStoreStructures {
        mode,
        vd,
        rn,
        structure_count,
        register_count,
        register_stride,
        element_bits,
        alignment_bits: _,
        post_index,
    } = inst
    {
        let load = match mode {
            NeonStructureMode::Multiple { load } | NeonStructureMode::SingleLane { load, .. } => {
                *load
            }
            NeonStructureMode::Duplicate => true,
        };
        let base = read_a32_reg(state, *rn, current_pc);
        let element_bytes = (*element_bits / 8) as usize;
        let transfer_size = match mode {
            NeonStructureMode::Multiple { .. } => *register_count as usize * 8,
            NeonStructureMode::SingleLane { .. } | NeonStructureMode::Duplicate => {
                *structure_count as usize * element_bytes
            }
        };
        let registers_per_structure = *register_count as usize / *structure_count as usize;
        let writeback_offset = match post_index {
            NeonPostIndex::None => None,
            NeonPostIndex::Immediate => Some(transfer_size as u32),
            NeonPostIndex::Register(rm) => Some(read_a32_reg(state, *rm, current_pc) as u32),
        };

        let mut register_bytes = vec![[0u8; 8]; *register_count as usize];
        if *mode == NeonStructureMode::Duplicate {
            let mut bytes = vec![0u8; transfer_size];
            mem.read_bytes(base, &mut bytes)?;
            for (logical, reg) in register_bytes.iter_mut().enumerate() {
                let structure = if *structure_count == 1 { 0 } else { logical };
                let element = &bytes[structure * element_bytes..(structure + 1) * element_bytes];
                for lane in reg.chunks_exact_mut(element_bytes) {
                    lane.copy_from_slice(element);
                }
            }
            for (logical, reg) in register_bytes.iter().enumerate() {
                let physical = *vd as usize + logical * *register_stride as usize;
                state.write_vreg(physical as u8, u64::from_le_bytes(*reg));
            }
            if let Some(offset) = writeback_offset {
                write_a32_reg(state, *rn, (base as u32).wrapping_add(offset) as u64);
            }
            return Ok(Some(ExecResult::Continue));
        }

        let lanes = match mode {
            NeonStructureMode::SingleLane { lane, .. } => *lane as usize..*lane as usize + 1,
            NeonStructureMode::Multiple { .. } | NeonStructureMode::Duplicate => {
                0..8 / element_bytes
            }
        };
        for chunk in 0..registers_per_structure {
            for structure in 0..*structure_count as usize {
                let logical = structure * registers_per_structure + chunk;
                let physical = *vd as usize + logical * *register_stride as usize;
                if !load || matches!(mode, NeonStructureMode::SingleLane { .. }) {
                    register_bytes[logical] = state.read_vreg(physical as u8).to_le_bytes();
                }
            }
        }

        if load {
            // Read the complete structure before mutating any architectural
            // register, so a guest fault cannot leave a partially loaded list.
            let mut bytes = vec![0u8; transfer_size];
            mem.read_bytes(base, &mut bytes)?;
            scatter_structures(
                &bytes,
                &mut register_bytes,
                element_bytes,
                *structure_count as usize,
                registers_per_structure,
                lanes,
            );
            for chunk in 0..registers_per_structure {
                for structure in 0..*structure_count as usize {
                    let logical = structure * registers_per_structure + chunk;
                    let physical = *vd as usize + logical * *register_stride as usize;
                    state.write_vreg(physical as u8, u64::from_le_bytes(register_bytes[logical]));
                }
            }
        } else {
            // Publish the assembled structure with one callback. A failing
            // callback may commit memory partially, but never base writeback.
            let (buf, byte_len) = gather_structures(
                &register_bytes,
                element_bytes,
                *structure_count as usize,
                registers_per_structure,
                lanes,
            );
            mem.write_bytes(base, &buf[..byte_len])?;
        }

        if let Some(offset) = writeback_offset {
            let new_base = (base as u32).wrapping_add(offset) as u64;
            write_a32_reg(state, *rn, new_base);
        }
        return Ok(Some(ExecResult::Continue));
    }

    if let A32Inst::NeonAes { dd, dm, op } = inst {
        let lhs = read_q(state, *dd);
        let rhs = read_q(state, *dm);
        let result = match op {
            NeonAesOp::EncryptRound => aes_round(lhs, rhs, false),
            NeonAesOp::DecryptRound => aes_round(lhs, rhs, true),
            NeonAesOp::MixColumns => aes_mix_columns(rhs, false),
            NeonAesOp::InverseMixColumns => aes_mix_columns(rhs, true),
        };
        write_q(state, *dd, result);
        return Ok(Some(ExecResult::Continue));
    }

    if let A32Inst::NeonSha256Three { dd, dn, dm, op } = inst {
        let destination = read_q_words(state, *dd);
        let second = read_q_words(state, *dn);
        let third = read_q_words(state, *dm);
        let result = match op {
            NeonSha256ThreeOp::HashUpdate1 => sha256_hash(destination, second, third).0,
            NeonSha256ThreeOp::HashUpdate2 => sha256_hash(second, destination, third).1,
            NeonSha256ThreeOp::ScheduleUpdate1 => sha256_schedule1(destination, second, third),
        };
        write_q_words(state, *dd, result);
        return Ok(Some(ExecResult::Continue));
    }

    if let A32Inst::NeonSha256Schedule0 { dd, dm } = inst {
        let result = sha256_schedule0(read_q_words(state, *dd), read_q_words(state, *dm));
        write_q_words(state, *dd, result);
        return Ok(Some(ExecResult::Continue));
    }

    if let A32Inst::NeonSha1Three { dd, dn, dm, op } = inst {
        let destination = read_q_words(state, *dd);
        let second = read_q_words(state, *dn);
        let third = read_q_words(state, *dm);
        let result = match op {
            NeonSha1ThreeOp::Choose => {
                sha1_hash(destination, second[0], third, Sha1HashFunction::Choose)
            }
            NeonSha1ThreeOp::Parity => {
                sha1_hash(destination, second[0], third, Sha1HashFunction::Parity)
            }
            NeonSha1ThreeOp::Majority => {
                sha1_hash(destination, second[0], third, Sha1HashFunction::Majority)
            }
            NeonSha1ThreeOp::ScheduleUpdate0 => sha1_schedule0(destination, second, third),
        };
        write_q_words(state, *dd, result);
        return Ok(Some(ExecResult::Continue));
    }

    if let A32Inst::NeonSha1Two { dd, dm, op } = inst {
        let destination = read_q_words(state, *dd);
        let source = read_q_words(state, *dm);
        let result = match op {
            NeonSha1TwoOp::FixedRotate => sha1_fixed_rotate(source),
            NeonSha1TwoOp::ScheduleUpdate1 => sha1_schedule1(destination, source),
        };
        write_q_words(state, *dd, result);
        return Ok(Some(ExecResult::Continue));
    }

    if let A32Inst::NeonNarrow {
        dd,
        dm,
        source_bits,
        mode,
        op,
    } = inst
    {
        let (result, saturated) = narrow_vector(
            state.read_vreg(*dm),
            state.read_vreg(*dm + 1),
            *source_bits,
            *mode,
            *op,
        );
        state.write_vreg(*dd, result);
        if saturated {
            state.fpsr |= FPSCR_QC;
        }
        return Ok(Some(ExecResult::Continue));
    }

    let A32Inst::NeonThreeSame {
        dd,
        dn,
        dm,
        element_bits,
        q,
        op,
    } = inst
    else {
        return Ok(None);
    };

    let words = if *q { 2 } else { 1 };
    for word in 0..words {
        let lhs = state.read_vreg(*dn + word);
        let rhs = state.read_vreg(*dm + word);
        let (result, saturated) = match op {
            NeonThreeSameOp::Add
            | NeonThreeSameOp::Sub
            | NeonThreeSameOp::Mul
            | NeonThreeSameOp::SaturatingAdd { .. }
            | NeonThreeSameOp::SaturatingSub { .. } => {
                lane_arithmetic(lhs, rhs, *element_bits, *op)
            }
            NeonThreeSameOp::And => (lhs & rhs, false),
            NeonThreeSameOp::Orr => (lhs | rhs, false),
            NeonThreeSameOp::Eor => (lhs ^ rhs, false),
            NeonThreeSameOp::Bic => (lhs & !rhs, false),
            NeonThreeSameOp::Orn => (lhs | !rhs, false),
        };
        state.write_vreg(*dd + word, result);
        if saturated {
            state.fpsr |= FPSCR_QC;
        }
    }

    Ok(Some(ExecResult::Continue))
}

fn scatter_structures(
    memory: &[u8],
    registers: &mut [[u8; 8]],
    element_bytes: usize,
    structure_count: usize,
    registers_per_structure: usize,
    lanes: std::ops::Range<usize>,
) {
    let lanes_per_register = lanes.len();
    for chunk in 0..registers_per_structure {
        for lane in 0..lanes_per_register {
            for structure in 0..structure_count {
                let logical = structure * registers_per_structure + chunk;
                let memory_offset = ((chunk * lanes_per_register + lane) * structure_count
                    + structure)
                    * element_bytes;
                let register_offset = (lanes.start + lane) * element_bytes;
                registers[logical][register_offset..register_offset + element_bytes]
                    .copy_from_slice(&memory[memory_offset..memory_offset + element_bytes]);
            }
        }
    }
}

fn gather_structures(
    registers: &[[u8; 8]],
    element_bytes: usize,
    structure_count: usize,
    registers_per_structure: usize,
    lanes: std::ops::Range<usize>,
) -> ([u8; 32], usize) {
    let lanes_per_register = lanes.len();
    let total_bytes = registers.len() * lanes_per_register * element_bytes;
    let mut memory = [0u8; 32];
    for chunk in 0..registers_per_structure {
        for lane in 0..lanes_per_register {
            for structure in 0..structure_count {
                let logical = structure * registers_per_structure + chunk;
                let memory_offset = ((chunk * lanes_per_register + lane) * structure_count
                    + structure)
                    * element_bytes;
                let register_offset = (lanes.start + lane) * element_bytes;
                memory[memory_offset..memory_offset + element_bytes].copy_from_slice(
                    &registers[logical][register_offset..register_offset + element_bytes],
                );
            }
        }
    }
    (memory, total_bytes)
}

fn lane_arithmetic(lhs: u64, rhs: u64, element_bits: u8, op: NeonThreeSameOp) -> (u64, bool) {
    debug_assert!(matches!(element_bits, 8 | 16 | 32 | 64));
    let lane_mask = if element_bits == 64 {
        u64::MAX
    } else {
        (1u64 << element_bits) - 1
    };
    let lane_count = 64 / element_bits as usize;
    let mut result = 0u64;
    let mut saturated = false;

    for lane in 0..lane_count {
        let offset = lane * element_bits as usize;
        let left = (lhs >> offset) & lane_mask;
        let right = (rhs >> offset) & lane_mask;
        let (value, lane_saturated) = match op {
            NeonThreeSameOp::Add => (left.wrapping_add(right), false),
            NeonThreeSameOp::Sub => (left.wrapping_sub(right), false),
            NeonThreeSameOp::Mul => (left.wrapping_mul(right), false),
            NeonThreeSameOp::SaturatingAdd { unsigned } => {
                saturating_lane(left, right, element_bits, unsigned, false)
            }
            NeonThreeSameOp::SaturatingSub { unsigned } => {
                saturating_lane(left, right, element_bits, unsigned, true)
            }
            _ => unreachable!("logical operation passed to lane arithmetic"),
        };
        let value = value & lane_mask;
        saturated |= lane_saturated;
        result |= value << offset;
    }

    (result, saturated)
}

fn saturating_lane(
    left: u64,
    right: u64,
    element_bits: u8,
    unsigned: bool,
    subtract: bool,
) -> (u64, bool) {
    if unsigned {
        let left = left as u128;
        let right = right as u128;
        let max = if element_bits == 64 {
            u64::MAX as u128
        } else {
            (1u128 << element_bits) - 1
        };
        let (value, saturated) = if subtract {
            (left.saturating_sub(right), left < right)
        } else {
            let sum = left + right;
            (sum.min(max), sum > max)
        };
        return (value as u64, saturated);
    }

    let sign_shift = 64 - element_bits;
    let left = ((left << sign_shift) as i64 >> sign_shift) as i128;
    let right = ((right << sign_shift) as i64 >> sign_shift) as i128;
    let min = -(1i128 << (element_bits - 1));
    let max = (1i128 << (element_bits - 1)) - 1;
    let value = if subtract { left - right } else { left + right };
    (value.clamp(min, max) as u64, value < min || value > max)
}

fn narrow_vector(
    low: u64,
    high: u64,
    source_bits: u8,
    mode: NeonNarrowMode,
    op: NeonNarrowOp,
) -> (u64, bool) {
    debug_assert!(matches!(source_bits, 16 | 32 | 64));
    let source = (low as u128) | ((high as u128) << 64);
    let destination_bits = source_bits / 2;
    let destination_mask = (1u128 << destination_bits) - 1;
    let source_mask = (1u128 << source_bits) - 1;
    let lane_count = 128 / source_bits as usize;
    let mut result = 0u64;
    let mut saturated = false;

    for lane in 0..lane_count {
        let offset = lane * source_bits as usize;
        let raw = (source >> offset) & source_mask;
        let value = match mode {
            NeonNarrowMode::Move => {
                if matches!(
                    op,
                    NeonNarrowOp::SaturatingSigned | NeonNarrowOp::SaturatingSignedToUnsigned
                ) {
                    sign_extend(raw, source_bits)
                } else {
                    raw as i128
                }
            }
            NeonNarrowMode::ShiftRight { amount, rounding } => {
                let signed = matches!(
                    op,
                    NeonNarrowOp::SaturatingSigned | NeonNarrowOp::SaturatingSignedToUnsigned
                );
                let shifted = if signed {
                    sign_extend(raw, source_bits) >> amount
                } else {
                    (raw >> amount) as i128
                };
                if rounding {
                    shifted + ((raw >> (amount - 1)) & 1) as i128
                } else {
                    shifted
                }
            }
        };

        let narrowed = match op {
            NeonNarrowOp::Truncate => (value as u128) & destination_mask,
            NeonNarrowOp::SaturatingSigned => {
                let min = -(1i128 << (destination_bits - 1));
                let max = (1i128 << (destination_bits - 1)) - 1;
                let clamped = value.clamp(min, max);
                saturated |= clamped != value;
                (clamped as u128) & destination_mask
            }
            NeonNarrowOp::SaturatingUnsigned => {
                let max = destination_mask as i128;
                let clamped = value.clamp(0, max);
                saturated |= clamped != value;
                clamped as u128
            }
            NeonNarrowOp::SaturatingSignedToUnsigned => {
                let max = destination_mask as i128;
                let clamped = value.clamp(0, max);
                saturated |= clamped != value;
                clamped as u128
            }
        };
        result |= (narrowed as u64) << (lane * destination_bits as usize);
    }

    (result, saturated)
}

fn sign_extend(value: u128, bits: u8) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

fn read_q(state: &CpuState, first_d: u8) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&state.read_vreg(first_d).to_le_bytes());
    bytes[8..].copy_from_slice(&state.read_vreg(first_d + 1).to_le_bytes());
    bytes
}

fn read_q_words(state: &CpuState, first_d: u8) -> [u32; 4] {
    words_from_u64x2(state.read_vreg(first_d), state.read_vreg(first_d + 1))
}

fn write_q_words(state: &mut CpuState, first_d: u8, words: [u32; 4]) {
    let (lo, hi) = words_to_u64x2(words);
    state.write_vreg(first_d, lo);
    state.write_vreg(first_d + 1, hi);
}

fn write_q(state: &mut CpuState, first_d: u8, bytes: [u8; 16]) {
    state.write_vreg(first_d, u64::from_le_bytes(bytes[..8].try_into().unwrap()));
    state.write_vreg(
        first_d + 1,
        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::CpuError;
    use std::cell::RefCell;

    struct NoMemory;

    impl MemoryCallbacks for NoMemory {
        fn read_bytes(&self, addr: u64, _buf: &mut [u8]) -> Result<()> {
            Err(CpuError::MemoryFault {
                addr,
                msg: "unexpected memory read".to_string(),
            })
        }

        fn write_bytes(&self, addr: u64, _buf: &[u8]) -> Result<()> {
            Err(CpuError::MemoryFault {
                addr,
                msg: "unexpected memory write".to_string(),
            })
        }
    }

    struct TestMemory {
        base: u64,
        bytes: RefCell<Vec<u8>>,
    }

    impl TestMemory {
        fn new(base: u64, bytes: Vec<u8>) -> Self {
            Self {
                base,
                bytes: RefCell::new(bytes),
            }
        }

        fn offset(&self, addr: u64, len: usize) -> Result<usize> {
            let offset = addr
                .checked_sub(self.base)
                .ok_or_else(|| CpuError::MemoryFault {
                    addr,
                    msg: "address below test memory".to_string(),
                })? as usize;
            if offset + len > self.bytes.borrow().len() {
                return Err(CpuError::MemoryFault {
                    addr,
                    msg: "address beyond test memory".to_string(),
                });
            }
            Ok(offset)
        }
    }

    impl MemoryCallbacks for TestMemory {
        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> Result<()> {
            let offset = self.offset(addr, buf.len())?;
            buf.copy_from_slice(&self.bytes.borrow()[offset..offset + buf.len()]);
            Ok(())
        }

        fn write_bytes(&self, addr: u64, buf: &[u8]) -> Result<()> {
            let offset = self.offset(addr, buf.len())?;
            self.bytes.borrow_mut()[offset..offset + buf.len()].copy_from_slice(buf);
            Ok(())
        }
    }

    #[test]
    fn integer_add_wraps_independently_per_lane_and_covers_both_q_halves() {
        let mut state = CpuState::default();
        state.write_vreg(2, 0xffff_0001_7fff_8000);
        state.write_vreg(3, 0x0102_0304_0506_0708);
        state.write_vreg(4, 0x0002_ffff_0001_ffff);
        state.write_vreg(5, 0x0807_0605_0403_0201);

        let result = execute(
            &mut state,
            &A32Inst::NeonThreeSame {
                dd: 0,
                dn: 2,
                dm: 4,
                element_bits: 16,
                q: true,
                op: NeonThreeSameOp::Add,
            },
            &NoMemory,
            0,
        )
        .unwrap();

        assert_eq!(result, Some(ExecResult::Continue));
        assert_eq!(state.read_vreg(0), 0x0001_0000_8000_7fff);
        assert_eq!(state.read_vreg(1), 0x0909_0909_0909_0909);
    }

    #[test]
    fn logical_operations_use_complete_vector_bit_patterns() {
        let mut state = CpuState::default();
        state.write_vreg(1, 0xf0f0_aaaa_1234_5678);
        state.write_vreg(2, 0x0ff0_0f0f_ffff_0000);

        execute(
            &mut state,
            &A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 64,
                q: false,
                op: NeonThreeSameOp::Bic,
            },
            &NoMemory,
            0,
        )
        .unwrap();

        assert_eq!(state.read_vreg(0), 0xf000_a0a0_0000_5678);
    }

    #[test]
    fn saturating_signed_and_unsigned_lanes_clamp_without_cross_lane_carry() {
        let mut state = CpuState::default();
        state.write_vreg(1, 0x7fff_8000_00ff_ffff);
        state.write_vreg(2, 0x0001_ffff_0001_0002);
        execute(
            &mut state,
            &A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 16,
                q: false,
                op: NeonThreeSameOp::SaturatingAdd { unsigned: false },
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(0), 0x7fff_8000_0100_0001);
        assert_ne!(state.fpsr & FPSCR_QC, 0);

        state.fpsr = 0;
        state.write_vreg(1, 0x0000_ffff_00ff_0000);
        state.write_vreg(2, 0x0001_0002_0002_0001);
        execute(
            &mut state,
            &A32Inst::NeonThreeSame {
                dd: 0,
                dn: 1,
                dm: 2,
                element_bits: 16,
                q: false,
                op: NeonThreeSameOp::SaturatingSub { unsigned: true },
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(0), 0x0000_fffd_00fd_0000);
        assert_ne!(state.fpsr & FPSCR_QC, 0);
    }

    #[test]
    fn vld1_vst1_transfer_complete_lists_then_commit_writeback() {
        let initial = (0u8..64).collect::<Vec<_>>();
        let memory = TestMemory::new(0x1000, initial);
        let mut state = CpuState::default();
        state.regs[0] = 0x1000;

        execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: true },
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Immediate,
            },
            &memory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(0), 0x0706_0504_0302_0100);
        assert_eq!(state.read_vreg(1), 0x0f0e_0d0c_0b0a_0908);
        assert_eq!(state.regs[0], 0x1010);

        state.write_vreg(2, 0x8877_6655_4433_2211);
        state.write_vreg(3, 0xffee_ddcc_bbaa_9900);
        state.regs[1] = 0x1020;
        state.regs[2] = 0x10;
        execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: false },
                vd: 2,
                rn: 1,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 32,
                alignment_bits: Some(128),
                post_index: NeonPostIndex::Register(2),
            },
            &memory,
            0,
        )
        .unwrap();
        assert_eq!(state.regs[1], 0x1030);
        assert_eq!(
            &memory.bytes.borrow()[0x20..0x30],
            &[
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x00, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff,
            ]
        );
    }

    #[test]
    fn faulting_vld1_preserves_destination_list_and_base_register() {
        let mut state = CpuState::default();
        state.regs[0] = 0xdead_0000;
        state.write_vreg(0, 0x1111_2222_3333_4444);
        state.write_vreg(1, 0x5555_6666_7777_8888);

        let result = execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Multiple { load: true },
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Immediate,
            },
            &NoMemory,
            0,
        );
        assert!(matches!(result, Err(CpuError::MemoryFault { .. })));
        assert_eq!(state.read_vreg(0), 0x1111_2222_3333_4444);
        assert_eq!(state.read_vreg(1), 0x5555_6666_7777_8888);
        assert_eq!(state.regs[0], 0xdead_0000);
    }

    #[test]
    fn vld4_byte_lane_reads_four_bytes_and_preserves_every_other_lane() {
        for (thumb, encoding) in [(false, 0xf4a1_030d), (true, 0xf9a1_030d)] {
            let memory = TestMemory::new(0x1003, vec![0x11, 0x22, 0x33, 0x44]);
            let mut state = CpuState {
                vregs: [[0x8877_6655_4433_2210, 0x1234_5678_9abc_def0]; 32],
                sp: 0x9000,
                ..CpuState::default()
            };
            state.regs[1] = 0x1003;
            let mut expected = state.vregs;
            expected[0][0] = 0x8877_6655_4433_2211;
            expected[1][0] = 0x8877_6655_4433_2222;
            expected[2][0] = 0x8877_6655_4433_2233;
            expected[3][0] = 0x8877_6655_4433_2244;
            let inst = if thumb {
                crate::decoder::decode_thumb32(encoding).unwrap()
            } else {
                crate::decoder::decode_a32(encoding).unwrap()
            };

            assert_eq!(
                execute(&mut state, &inst, &memory, 0).unwrap(),
                Some(ExecResult::Continue)
            );
            assert_eq!(state.vregs, expected);
            assert_eq!(state.regs[1], 0x1007);
            assert_eq!(state.sp, 0x9000); // Rm=13 is immediate writeback, not SP.
            assert_eq!(*memory.bytes.borrow(), [0x11, 0x22, 0x33, 0x44]);
        }
    }

    #[test]
    fn single_lane_post_index_reads_aliased_base_before_writeback() {
        // VLD4/VST4.32 {d4[1],d6[1],d8[1],d10[1]}, [r1], r1
        for (encoding, load) in [(0xf4a1_4bc1, true), (0xf481_4bc1, false)] {
            let memory = TestMemory::new(0x1003, (1u8..=16).collect());
            let mut state = CpuState::default();
            state.regs[1] = 0x1003;
            state.vregs = [[0xaabb_ccdd_1122_3344, 0x0123_4567_89ab_cdef]; 32];
            state.write_vreg(4, 0x4433_2211_8877_6655);
            state.write_vreg(6, 0x8877_6655_4433_2211);
            state.write_vreg(8, 0xccbb_aa99_0f1e_2d3c);
            state.write_vreg(10, 0x00ff_eedd_4b5a_6978);
            let mut expected = state.vregs;
            if load {
                expected[4][0] = 0x0403_0201_8877_6655;
                expected[6][0] = 0x0807_0605_4433_2211;
                expected[8][0] = 0x0c0b_0a09_0f1e_2d3c;
                expected[10][0] = 0x100f_0e0d_4b5a_6978;
            }

            let inst = crate::decoder::decode_a32(encoding).unwrap();
            execute(&mut state, &inst, &memory, 0).unwrap();
            assert_eq!(state.regs[1], 0x2006);
            assert_eq!(state.vregs, expected);
            let expected_bytes = if load {
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
            } else {
                [
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                    0xee, 0xff, 0x00,
                ]
            };
            assert_eq!(*memory.bytes.borrow(), expected_bytes);
        }
    }

    #[test]
    fn single_lane_immediate_writeback_wraps_at_32_bits() {
        let memory = TestMemory::new(0xffff_fffc, vec![1, 2, 3, 4]);
        let mut state = CpuState::default();
        state.regs[1] = 0xffff_fffc;
        let inst = crate::decoder::decode_a32(0xf4a1_030d).unwrap();
        execute(&mut state, &inst, &memory, 0).unwrap();
        assert_eq!(state.regs[1], 0);
        assert_eq!(&state.vregs[..4], &[[1, 0], [2, 0], [3, 0], [4, 0]]);
    }

    #[test]
    fn duplicate_loads_replicate_elements_and_use_architectural_layout() {
        let memory = TestMemory::new(0x1000, vec![0xa5, 0x00, 0x34, 0x12, 0x10, 0x20, 0x30, 0x00]);
        let mut state = CpuState::default();
        state.regs[0] = 0x1000;

        execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 1,
                register_count: 1,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Immediate,
            },
            &memory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(0), 0xa5a5_a5a5_a5a5_a5a5);
        assert_eq!(state.regs[0], 0x1001);

        state.regs[0] = 0x1002;
        execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 2,
                rn: 0,
                structure_count: 1,
                register_count: 2,
                register_stride: 1,
                element_bits: 16,
                alignment_bits: None,
                post_index: NeonPostIndex::Immediate,
            },
            &memory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(2), 0x1234_1234_1234_1234);
        assert_eq!(state.read_vreg(3), 0x1234_1234_1234_1234);
        assert_eq!(state.regs[0], 0x1004);

        state.regs[0] = 0x1004;
        state.regs[3] = 0x20;
        execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 4,
                rn: 0,
                structure_count: 2,
                register_count: 2,
                register_stride: 2,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Register(3),
            },
            &memory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(4), 0x1010_1010_1010_1010);
        assert_eq!(state.read_vreg(6), 0x2020_2020_2020_2020);
        assert_eq!(state.regs[0], 0x1024);
    }

    #[test]
    fn faulting_duplicate_load_preserves_destinations_and_base() {
        let mut state = CpuState::default();
        state.regs[0] = 0xdead_0000;
        state.write_vreg(0, 0x1111_2222_3333_4444);
        state.write_vreg(1, 0x5555_6666_7777_8888);

        let result = execute(
            &mut state,
            &A32Inst::NeonLoadStoreStructures {
                mode: NeonStructureMode::Duplicate,
                vd: 0,
                rn: 0,
                structure_count: 2,
                register_count: 2,
                register_stride: 1,
                element_bits: 8,
                alignment_bits: None,
                post_index: NeonPostIndex::Immediate,
            },
            &NoMemory,
            0,
        );
        assert!(matches!(result, Err(CpuError::MemoryFault { .. })));
        assert_eq!(state.read_vreg(0), 0x1111_2222_3333_4444);
        assert_eq!(state.read_vreg(1), 0x5555_6666_7777_8888);
        assert_eq!(state.regs[0], 0xdead_0000);
    }

    #[test]
    fn narrowing_moves_and_saturates_q_source_into_d_destination() {
        let mut state = CpuState::default();
        state.write_vreg(2, 0xabcd_80ff_5678_1234);
        state.write_vreg(3, 0x0708_0506_0304_0102);

        execute(
            &mut state,
            &A32Inst::NeonNarrow {
                dd: 0,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::Move,
                op: NeonNarrowOp::Truncate,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(0), 0x0806_0402_cdff_7834);

        state.fpsr = 0;
        execute(
            &mut state,
            &A32Inst::NeonNarrow {
                dd: 4,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::Move,
                op: NeonNarrowOp::SaturatingSigned,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(4), 0x7f7f_7f7f_8080_7f7f);
        assert_ne!(state.fpsr & FPSCR_QC, 0);

        state.fpsr = 0;
        execute(
            &mut state,
            &A32Inst::NeonNarrow {
                dd: 5,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::Move,
                op: NeonNarrowOp::SaturatingSignedToUnsigned,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(5), 0xffff_ffff_0000_ffff);
        assert_ne!(state.fpsr & FPSCR_QC, 0);
    }

    #[test]
    fn narrowing_shifts_rounds_and_sets_qc_per_lane() {
        let mut state = CpuState::default();
        state.write_vreg(2, 0xabcd_80ff_5678_1234);
        state.write_vreg(3, 0x0708_0506_0304_0102);

        execute(
            &mut state,
            &A32Inst::NeonNarrow {
                dd: 0,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::ShiftRight {
                    amount: 3,
                    rounding: false,
                },
                op: NeonNarrowOp::Truncate,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(0), 0xe1a06020791fcf46);

        state.write_vreg(2, 0x0000_0004_0014_000c);
        state.write_vreg(3, 0);
        execute(
            &mut state,
            &A32Inst::NeonNarrow {
                dd: 1,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::ShiftRight {
                    amount: 3,
                    rounding: true,
                },
                op: NeonNarrowOp::Truncate,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(1), 0x0000_0000_0001_0302);

        state.write_vreg(2, 0x7fff_0100_7fff_8000);
        state.write_vreg(3, 0);
        state.fpsr = 0;
        execute(
            &mut state,
            &A32Inst::NeonNarrow {
                dd: 6,
                dm: 2,
                source_bits: 16,
                mode: NeonNarrowMode::ShiftRight {
                    amount: 4,
                    rounding: false,
                },
                op: NeonNarrowOp::SaturatingSigned,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(state.read_vreg(6), 0x7f107f80);
        assert_ne!(state.fpsr & FPSCR_QC, 0);
    }

    #[test]
    fn aes_instruction_uses_shared_round_and_mix_primitives() {
        let state: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let key: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        assert_eq!(
            aes_round(state, key, false),
            [
                0x63, 0x53, 0xe0, 0x8c, 0x09, 0x60, 0xe1, 0x04, 0xcd, 0x70, 0xb7, 0x51, 0xba, 0xca,
                0xd0, 0xe7,
            ]
        );
        assert_eq!(aes_mix_columns(aes_mix_columns(state, false), true), state);

        let mut cpu = CpuState::default();
        write_q(&mut cpu, 0, state);
        write_q(&mut cpu, 2, key);
        execute(
            &mut cpu,
            &A32Inst::NeonAes {
                dd: 0,
                dm: 2,
                op: NeonAesOp::EncryptRound,
            },
            &NoMemory,
            0,
        )
        .unwrap();
        assert_eq!(
            read_q(&cpu, 0),
            [
                0x63, 0x53, 0xe0, 0x8c, 0x09, 0x60, 0xe1, 0x04, 0xcd, 0x70, 0xb7, 0x51, 0xba, 0xca,
                0xd0, 0xe7,
            ]
        );
    }
}
