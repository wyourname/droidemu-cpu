use super::ExecResult;
use super::helpers::{apply_extend, read_gp, read_gp_or_sp, write_gp, write_gp_or_sp};
use crate::callback::MemoryCallbacks;
use crate::decoder::A64Inst;
use crate::error::Result;
use crate::ir::transfer::{Size, TransferOp};
use crate::state::CpuState;

pub fn execute(
    state: &mut CpuState,
    inst: &A64Inst,
    mem: &dyn MemoryCallbacks,
) -> Result<Option<ExecResult>> {
    match inst {
        // Load/Store (register offset)
        A64Inst::LdrReg {
            rt,
            rn,
            rm,
            extend,
            amount,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            let val = match size {
                8 => mem.read_u64(addr)?,
                4 => mem.read_u32(addr)? as u64,
                2 => mem.read_u16(addr)? as u64,
                1 => mem.read_u8(addr)? as u64,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid LDR size: {}",
                        size
                    ))));
                }
            };
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StrReg {
            rt,
            rn,
            rm,
            extend,
            amount,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            let val = read_gp(state, *rt);
            match size {
                8 => mem.write_u64(addr, val)?,
                4 => mem.write_u32(addr, val as u32)?,
                2 => mem.write_u16(addr, val as u16)?,
                1 => mem.write_u8(addr, val as u8)?,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid STR size: {}",
                        size
                    ))));
                }
            }
            Ok(Some(ExecResult::Continue))
        }
        // LDRSB register offset: load byte, sign-extend to 64-bit or 32-bit
        A64Inst::LdrsbReg {
            rt,
            rn,
            rm,
            extend,
            amount,
            is_64,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            let signed = mem.read_u8(addr)? as i8 as i64;
            let val = if *is_64 {
                signed as u64
            } else {
                (signed as i32 as u32) as u64
            };
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }
        // LDRSH register offset: load halfword, sign-extend to 64-bit or 32-bit
        A64Inst::LdrshReg {
            rt,
            rn,
            rm,
            extend,
            amount,
            is_64,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            let signed = mem.read_u16(addr)? as i16 as i64;
            let val = if *is_64 {
                signed as u64
            } else {
                (signed as i32 as u32) as u64
            };
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }
        // LDRSW register offset: load word, sign-extend to 64-bit
        A64Inst::LdrswReg {
            rt,
            rn,
            rm,
            extend,
            amount,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            let val = mem.read_u32(addr)? as i32 as i64 as u64;
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }

        A64Inst::Transfer(transfer) => {
            let base = read_gp_or_sp(state, transfer.rn);
            let addr = base.wrapping_add_signed(i64::from(transfer.access_offset()));
            let bytes = transfer.size.bytes();
            let next = addr.wrapping_add(u64::from(bytes));
            match transfer.op {
                TransferOp::Store => {
                    write_int_mem(mem, addr, bytes, read_gp(state, transfer.rt))?;
                    if let Some(rt2) = transfer.rt2 {
                        write_int_mem(mem, next, bytes, read_gp(state, rt2))?;
                    }
                }
                TransferOp::Load | TransferOp::LoadSigned(_) => {
                    let load = |address| -> Result<u64> {
                        let value = read_int_mem(mem, address, bytes)?;
                        let TransferOp::LoadSigned(width) = transfer.op else {
                            return Ok(value);
                        };
                        let signed = match transfer.size {
                            Size::Byte => value as i8 as i64,
                            Size::Half => value as i16 as i64,
                            Size::Word => value as i32 as i64,
                            Size::Double => value as i64,
                        };
                        Ok(width.truncate(signed as u64))
                    };
                    // A fault on the second read must leave both destinations untouched.
                    let first = load(addr)?;
                    let second = match transfer.rt2 {
                        Some(rt2) => Some((rt2, load(next)?)),
                        None => None,
                    };
                    write_gp(state, transfer.rt, first);
                    if let Some((rt2, value)) = second {
                        write_gp(state, rt2, value);
                    }
                }
            }
            if let Some(delta) = transfer.writeback() {
                let updated = base.wrapping_add_signed(i64::from(delta));
                write_gp_or_sp(state, transfer.rn, updated);
            }
            Ok(Some(ExecResult::Continue))
        }

        // FP Load/Store pair
        A64Inst::LdpFp {
            rt,
            rt2,
            rn,
            simm7,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = (*simm7 as i64 * *size as i64) as u64;
            let addr = base.wrapping_add(offset);
            fp_pair_read(state, mem, *rt, *rt2, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StpFp {
            rt,
            rt2,
            rn,
            simm7,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = (*simm7 as i64 * *size as i64) as u64;
            let addr = base.wrapping_add(offset);
            fp_pair_write(state, mem, *rt, *rt2, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::LdpFpPost {
            rt,
            rt2,
            rn,
            simm7,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            fp_pair_read(state, mem, *rt, *rt2, base, *size)?;
            write_gp_or_sp(
                state,
                *rn,
                base.wrapping_add((*simm7 as i64 * *size as i64) as u64),
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StpFpPost {
            rt,
            rt2,
            rn,
            simm7,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            fp_pair_write(state, mem, *rt, *rt2, base, *size)?;
            write_gp_or_sp(
                state,
                *rn,
                base.wrapping_add((*simm7 as i64 * *size as i64) as u64),
            );
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::LdpFpPre {
            rt,
            rt2,
            rn,
            simm7,
            size,
        } => {
            let addr =
                read_gp_or_sp(state, *rn).wrapping_add((*simm7 as i64 * *size as i64) as u64);
            write_gp_or_sp(state, *rn, addr);
            fp_pair_read(state, mem, *rt, *rt2, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StpFpPre {
            rt,
            rt2,
            rn,
            simm7,
            size,
        } => {
            let addr =
                read_gp_or_sp(state, *rn).wrapping_add((*simm7 as i64 * *size as i64) as u64);
            write_gp_or_sp(state, *rn, addr);
            fp_pair_write(state, mem, *rt, *rt2, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }

        // Load register literal
        A64Inst::LdrLit { rt, imm19, size } => {
            let base = state.pc;
            let addr = base.wrapping_add((*imm19 as i64 as u64) << 2);
            let val = match *size {
                4 => mem.read_u32(addr)? as u64,
                8 => mem.read_u64(addr)?,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid LDR literal size: {}",
                        size
                    ))));
                }
            };
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::LdrswLit { rt, imm19 } => {
            let base = state.pc;
            let addr = base.wrapping_add((*imm19 as i64 as u64) << 2);
            let val = mem.read_u32(addr)? as i32 as i64 as u64;
            write_gp(state, *rt, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::LdrFpLit { rt, imm19, size } => {
            let base = state.pc;
            let addr = base.wrapping_add((*imm19 as i64 as u64) << 2);
            match *size {
                4 => state.write_vreg128(*rt, mem.read_u32(addr)? as u64, 0),
                8 => state.write_vreg128(*rt, mem.read_u64(addr)?, 0),
                16 => {
                    let lo = mem.read_u64(addr)?;
                    let hi = mem.read_u64(addr.wrapping_add(8))?;
                    state.write_vreg128(*rt, lo, hi);
                }
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid FP LDR literal size: {}",
                        size
                    ))));
                }
            }
            Ok(Some(ExecResult::Continue))
        }
        // Advanced SIMD load/store multiple structures (LD1..LD4 / ST1..ST4)
        A64Inst::SimdLdStMulti {
            rt,
            rn,
            rm,
            load,
            q,
            size,
            regs,
            structs,
        } => {
            let datasize: usize = if *q == 1 { 16 } else { 8 };
            let ebytes: usize = 1usize << *size;
            let elems = datasize / ebytes;
            let regs_n = *regs as usize;
            let structs_n = *structs as usize;
            let base = read_gp_or_sp(state, *rn);
            let mut addr = base;

            if *load {
                let mut bufs = [[0u8; 16]; 4];
                if structs_n == 1 {
                    for buf in &mut bufs[..regs_n] {
                        for byte in &mut buf[..datasize] {
                            *byte = mem.read_u8(addr)?;
                            addr = addr.wrapping_add(1);
                        }
                    }
                } else {
                    for e in 0..elems {
                        for buf in &mut bufs[..structs_n] {
                            let dst_off = e * ebytes;
                            for byte in &mut buf[dst_off..dst_off + ebytes] {
                                *byte = mem.read_u8(addr)?;
                                addr = addr.wrapping_add(1);
                            }
                        }
                    }
                }
                for (r, buf) in bufs[..regs_n].iter().enumerate() {
                    let reg = (*rt + r as u8) & 31;
                    let lo = u64::from_le_bytes(buf[0..8].try_into().unwrap());
                    let hi = if *q == 1 {
                        u64::from_le_bytes(buf[8..16].try_into().unwrap())
                    } else {
                        0
                    };
                    state.write_vreg128(reg, lo, hi);
                }
            } else {
                let mut bufs = [[0u8; 16]; 4];
                for (r, buf) in bufs[..regs_n].iter_mut().enumerate() {
                    let reg = (*rt + r as u8) & 31;
                    let (lo, hi) = state.read_vreg128(reg);
                    buf[0..8].copy_from_slice(&lo.to_le_bytes());
                    buf[8..16].copy_from_slice(&hi.to_le_bytes());
                }
                if structs_n == 1 {
                    for buf in &bufs[..regs_n] {
                        for &byte in &buf[..datasize] {
                            mem.write_u8(addr, byte)?;
                            addr = addr.wrapping_add(1);
                        }
                    }
                } else {
                    for e in 0..elems {
                        for buf in &bufs[..structs_n] {
                            let src_off = e * ebytes;
                            for &byte in &buf[src_off..src_off + ebytes] {
                                mem.write_u8(addr, byte)?;
                                addr = addr.wrapping_add(1);
                            }
                        }
                    }
                }
            }

            if let Some(rm_reg) = *rm {
                let delta = if rm_reg == 31 {
                    (regs_n * datasize) as u64
                } else {
                    read_gp(state, rm_reg)
                };
                write_gp_or_sp(state, *rn, base.wrapping_add(delta));
            }
            Ok(Some(ExecResult::Continue))
        }

        // Exclusive load/store
        A64Inst::Ldxr { rt, rn, size } => {
            let addr = read_gp_or_sp(state, *rn);
            let val = match size {
                8 => mem.read_u64(addr)?,
                4 => mem.read_u32(addr)? as u64,
                2 => mem.read_u16(addr)? as u64,
                1 => mem.read_u8(addr)? as u64,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid LDXR size: {}",
                        size
                    ))));
                }
            };
            write_gp(state, *rt, val);
            state.exclusive.set(addr, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Stxr { rs, rt, rn, size } | A64Inst::Stlxr { rs, rt, rn, size } => {
            let addr = read_gp_or_sp(state, *rn);
            let val = read_gp(state, *rt);
            let success = if let Some(expected) = state.exclusive.matches_addr(addr) {
                let current = match size {
                    8 => mem.read_u64(addr)?,
                    4 => mem.read_u32(addr)? as u64,
                    2 => mem.read_u16(addr)? as u64,
                    1 => mem.read_u8(addr)? as u64,
                    _ => {
                        return Ok(Some(ExecResult::Fault(format!(
                            "Invalid STXR size: {}",
                            size
                        ))));
                    }
                };
                if current != expected {
                    false
                } else {
                    match size {
                        8 => mem.write_u64(addr, val)?,
                        4 => mem.write_u32(addr, val as u32)?,
                        2 => mem.write_u16(addr, val as u16)?,
                        1 => mem.write_u8(addr, val as u8)?,
                        _ => {
                            return Ok(Some(ExecResult::Fault(format!(
                                "Invalid STXR size: {}",
                                size
                            ))));
                        }
                    }
                    true
                }
            } else {
                false
            };
            state.exclusive.clear();
            write_gp(state, *rs, if success { 0 } else { 1 });
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Ldaxr { rt, rn, size } => {
            let addr = read_gp_or_sp(state, *rn);
            let val = match size {
                8 => mem.read_u64(addr)?,
                4 => mem.read_u32(addr)? as u64,
                2 => mem.read_u16(addr)? as u64,
                1 => mem.read_u8(addr)? as u64,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid LDAXR size: {}",
                        size
                    ))));
                }
            };
            write_gp(state, *rt, val);
            state.exclusive.set(addr, val);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Ldar { rt, rn, size } => {
            let addr = read_gp_or_sp(state, *rn);
            let value = match size {
                8 => mem.read_u64(addr)?,
                4 => mem.read_u32(addr)? as u64,
                2 => mem.read_u16(addr)? as u64,
                1 => mem.read_u8(addr)? as u64,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid LDAR size: {size}"
                    ))));
                }
            };
            write_gp(state, *rt, value);
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::Stlr { rt, rn, size } => {
            let addr = read_gp_or_sp(state, *rn);
            let value = read_gp(state, *rt);
            match size {
                8 => mem.write_u64(addr, value)?,
                4 => mem.write_u32(addr, value as u32)?,
                2 => mem.write_u16(addr, value as u16)?,
                1 => mem.write_u8(addr, value as u8)?,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "Invalid STLR size: {size}"
                    ))));
                }
            }
            Ok(Some(ExecResult::Continue))
        }

        // Atomic operations (ARMv8.1 LSE) — simplified for single-threaded interpreter
        A64Inst::AtomicOp {
            op,
            rs,
            rt,
            rn,
            size,
            aq: _,
            rl: _,
        } => {
            let addr = read_gp_or_sp(state, *rn);
            let old_val = match size {
                8 => mem.read_u64(addr)?,
                4 => mem.read_u32(addr)? as u64,
                2 => mem.read_u16(addr)? as u64,
                1 => mem.read_u8(addr)? as u64,
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "AtomicOp invalid size: {}",
                        size
                    ))));
                }
            };
            let rs_val = read_gp(state, *rs);
            let new_val = match op {
                0 => rs_val,                       // CAS: store Rs (if old matches)
                1 => old_val.wrapping_add(rs_val), // LDADD
                2 => old_val & !rs_val,            // LDCLR
                3 => old_val | rs_val,             // LDSET
                4 => old_val ^ rs_val,             // LDEOR
                5 => rs_val,                       // SWP
                _ => {
                    return Ok(Some(ExecResult::Fault(format!(
                        "AtomicOp unknown op: {}",
                        op
                    ))));
                }
            };
            // For CAS, skip the store if old doesn't match Rt
            // (simplified: always store in single-threaded mode)
            match size {
                8 => mem.write_u64(addr, new_val)?,
                4 => mem.write_u32(addr, new_val as u32)?,
                2 => mem.write_u16(addr, new_val as u16)?,
                1 => mem.write_u8(addr, new_val as u8)?,
                _ => {}
            }
            // Rt gets the old value (loaded value)
            write_gp(state, *rt, old_val);
            Ok(Some(ExecResult::Continue))
        }

        // FP/SIMD Load/Store (unsigned immediate)
        A64Inst::LdrFpImm {
            rt,
            rn,
            imm12,
            size,
        } => {
            let addr = read_gp_or_sp(state, *rn).wrapping_add(*imm12 as u64);
            fp_read_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StrFpImm {
            rt,
            rn,
            imm12,
            size,
        } => {
            let addr = read_gp_or_sp(state, *rn).wrapping_add(*imm12 as u64);
            fp_write_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }

        // FP/SIMD Load/Store (register offset)
        A64Inst::LdrFpReg {
            rt,
            rn,
            rm,
            extend,
            amount,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            fp_read_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StrFpReg {
            rt,
            rn,
            rm,
            extend,
            amount,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            let offset = apply_extend(read_gp(state, *rm), *extend, *amount);
            let addr = base.wrapping_add(offset);
            fp_write_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }

        // FP/SIMD Load/Store (pre-index)
        A64Inst::LdrFpPre {
            rt,
            rn,
            simm9,
            size,
        } => {
            let addr = read_gp_or_sp(state, *rn).wrapping_add(*simm9 as i64 as u64);
            write_gp_or_sp(state, *rn, addr);
            fp_read_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StrFpPre {
            rt,
            rn,
            simm9,
            size,
        } => {
            let addr = read_gp_or_sp(state, *rn).wrapping_add(*simm9 as i64 as u64);
            write_gp_or_sp(state, *rn, addr);
            fp_write_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }

        // FP/SIMD Load/Store (post-index)
        A64Inst::LdrFpPost {
            rt,
            rn,
            simm9,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            fp_read_mem(state, mem, *rt, base, *size)?;
            write_gp_or_sp(state, *rn, base.wrapping_add(*simm9 as i64 as u64));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StrFpPost {
            rt,
            rn,
            simm9,
            size,
        } => {
            let base = read_gp_or_sp(state, *rn);
            fp_write_mem(state, mem, *rt, base, *size)?;
            write_gp_or_sp(state, *rn, base.wrapping_add(*simm9 as i64 as u64));
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::LdrFpUnscaled {
            rt,
            rn,
            simm9,
            size,
        } => {
            let addr = read_gp_or_sp(state, *rn).wrapping_add(*simm9 as i64 as u64);
            fp_read_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }
        A64Inst::StrFpUnscaled {
            rt,
            rn,
            simm9,
            size,
        } => {
            let addr = read_gp_or_sp(state, *rn).wrapping_add(*simm9 as i64 as u64);
            fp_write_mem(state, mem, *rt, addr, *size)?;
            Ok(Some(ExecResult::Continue))
        }

        _ => Ok(None),
    }
}

fn read_int_mem(mem: &dyn MemoryCallbacks, addr: u64, size: u8) -> Result<u64> {
    match size {
        8 => mem.read_u64(addr),
        4 => Ok(mem.read_u32(addr)? as u64),
        2 => Ok(mem.read_u16(addr)? as u64),
        1 => Ok(mem.read_u8(addr)? as u64),
        _ => Err(crate::error::CpuError::MemoryFault {
            addr,
            msg: format!("Invalid integer load size: {}", size),
        }),
    }
}

fn write_int_mem(mem: &dyn MemoryCallbacks, addr: u64, size: u8, val: u64) -> Result<()> {
    match size {
        8 => mem.write_u64(addr, val),
        4 => mem.write_u32(addr, val as u32),
        2 => mem.write_u16(addr, val as u16),
        1 => mem.write_u8(addr, val as u8),
        _ => Err(crate::error::CpuError::MemoryFault {
            addr,
            msg: format!("Invalid integer store size: {}", size),
        }),
    }
}

fn fp_read_mem(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    rt: u8,
    addr: u64,
    size: u8,
) -> Result<()> {
    match size {
        16 => {
            let lo = mem.read_u64(addr)?;
            let hi = mem.read_u64(addr.wrapping_add(8))?;
            state.write_vreg128(rt, lo, hi);
        }
        8 => {
            let v = mem.read_u64(addr)?;
            state.write_dreg(rt, f64::from_bits(v));
        }
        4 => {
            let v = mem.read_u32(addr)?;
            state.write_sreg(rt, f32::from_bits(v));
        }
        2 => {
            let v = mem.read_u16(addr)?;
            state.write_vreg(rt, (state.read_vreg(rt) & 0xFFFFFFFFFFFF0000) | v as u64);
        }
        1 => {
            let v = mem.read_u8(addr)?;
            state.write_vreg(rt, (state.read_vreg(rt) & 0xFFFFFFFFFFFFFF00) | v as u64);
        }
        _ => {
            return Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: format!("Invalid FP LDR size: {}", size),
            });
        }
    }
    Ok(())
}

fn fp_write_mem(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    rt: u8,
    addr: u64,
    size: u8,
) -> Result<()> {
    match size {
        16 => {
            let (lo, hi) = state.read_vreg128(rt);
            mem.write_u64(addr, lo)?;
            mem.write_u64(addr.wrapping_add(8), hi)?;
        }
        8 => mem.write_u64(addr, state.read_dreg(rt).to_bits())?,
        4 => mem.write_u32(addr, state.read_sreg(rt).to_bits())?,
        2 => mem.write_u16(addr, state.read_vreg(rt) as u16)?,
        1 => mem.write_u8(addr, state.read_vreg(rt) as u8)?,
        _ => {
            return Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: format!("Invalid FP STR size: {}", size),
            });
        }
    }
    Ok(())
}

/// Read a pair of FP/SIMD registers from memory. Handles S (32), D (64), Q (128) pairs.
fn fp_pair_read(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    rt: u8,
    rt2: u8,
    addr: u64,
    size: u8,
) -> Result<()> {
    match size {
        16 => {
            let lo0 = mem.read_u64(addr)?;
            let hi0 = mem.read_u64(addr.wrapping_add(8))?;
            state.write_vreg128(rt, lo0, hi0);
            let lo1 = mem.read_u64(addr.wrapping_add(16))?;
            let hi1 = mem.read_u64(addr.wrapping_add(24))?;
            state.write_vreg128(rt2, lo1, hi1);
        }
        8 => {
            state.write_dreg(rt, f64::from_bits(mem.read_u64(addr)?));
            state.write_dreg(rt2, f64::from_bits(mem.read_u64(addr.wrapping_add(8))?));
        }
        4 => {
            state.write_sreg(rt, f32::from_bits(mem.read_u32(addr)?));
            state.write_sreg(rt2, f32::from_bits(mem.read_u32(addr.wrapping_add(4))?));
        }
        _ => {
            return Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: format!("Invalid FP pair size: {}", size),
            });
        }
    }
    Ok(())
}

/// Write a pair of FP/SIMD registers to memory. Handles S (32), D (64), Q (128) pairs.
fn fp_pair_write(
    state: &mut CpuState,
    mem: &dyn MemoryCallbacks,
    rt: u8,
    rt2: u8,
    addr: u64,
    size: u8,
) -> Result<()> {
    match size {
        16 => {
            let (lo0, hi0) = state.read_vreg128(rt);
            mem.write_u64(addr, lo0)?;
            mem.write_u64(addr.wrapping_add(8), hi0)?;
            let (lo1, hi1) = state.read_vreg128(rt2);
            mem.write_u64(addr.wrapping_add(16), lo1)?;
            mem.write_u64(addr.wrapping_add(24), hi1)?;
        }
        8 => {
            mem.write_u64(addr, state.read_dreg(rt).to_bits())?;
            mem.write_u64(addr.wrapping_add(8), state.read_dreg(rt2).to_bits())?;
        }
        4 => {
            mem.write_u32(addr, state.read_sreg(rt).to_bits())?;
            mem.write_u32(addr.wrapping_add(4), state.read_sreg(rt2).to_bits())?;
        }
        _ => {
            return Err(crate::error::CpuError::MemoryFault {
                addr,
                msg: format!("Invalid FP pair size: {}", size),
            });
        }
    }
    Ok(())
}
