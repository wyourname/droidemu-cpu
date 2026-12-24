//! Straight-line integer regions. An entry guard proves all admitted accesses
//! are non-faulting before any guest effects or dead flag elimination apply.
use super::{
    Width,
    transfer::{Addressing, BlockTransfer, RegisterAddressing, Size, Transfer, TransferOp},
};
use crate::callback::{FAST_PERM_READ, FAST_PERM_WRITE, PAGE_SIZE};
use crate::state::Condition;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Arithmetic {
    Add,
    Sub,
}

#[derive(Clone, Copy)]
pub(crate) enum Operand {
    Register(u8),
    Immediate(u32),
}

#[derive(Clone, Copy)]
pub(crate) struct Operation {
    pub kind: Arithmetic,
    pub width: Width,
    pub dst: Option<u8>,
    pub lhs: u8,
    pub rhs: Operand,
    pub sets_flags: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Binary {
    Xor,
    MultiplyLow,
}

#[derive(Clone, Copy)]
pub(crate) enum Instruction {
    Binary {
        kind: Binary,
        width: Width,
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    Alu(Operation),
    Transfer(Transfer),
    BlockTransfer(BlockTransfer),
}

#[derive(Clone, Copy)]
pub(crate) enum Exit {
    Branch { condition: Condition, target: u64 },
    Svc { pc: u64, imm: u32 },
}

pub(crate) struct Region {
    pub body: Vec<Instruction>,
    pub exit: Exit,
}

/// A single base and a bounded span allow one page probe per region entry.
/// A stream advances one element per iteration. Its native back edge stops
/// before leaving the guarded page.
pub(crate) struct MemoryWindow {
    pub base: u8,
    pub first: i32,
    pub end: i32,
    pub permissions: u8,
    pub stride: Option<Size>,
    /// A32 block transfers use 32-bit wrapping addresses and a first-byte anchor.
    pub wraps32: bool,
    pub anchor_at_first: bool,
    /// Net block-transfer writeback applied by one compiled iteration.
    pub iteration_delta: i32,
    /// A load or non-transfer operation redefines the block-transfer base.
    pub base_redefined: bool,
}

pub(crate) struct Plan {
    pub memory: Option<MemoryWindow>,
    pub flags: Option<Arithmetic>,
    pub live_in: u32,
    pub dirty: u32,
}

impl Instruction {
    /// Guest register reads and writes, including address writeback.
    pub(crate) fn effects(self) -> (u32, u32) {
        match self {
            Self::Alu(op) => {
                let mut reads = 1 << op.lhs;
                if let Operand::Register(rhs) = op.rhs {
                    reads |= 1 << rhs;
                }
                (reads, op.dst.map_or(0, |dst| 1 << dst))
            }
            Self::Binary { dst, lhs, rhs, .. } => ((1 << lhs) | (1 << rhs), 1 << dst),
            Self::Transfer(transfer) => {
                let writeback = if transfer.has_writeback() {
                    1 << transfer.rn
                } else {
                    0
                };
                let mut base_reads = 1 << transfer.rn;
                if let Some(addressing) = transfer.register_addressing() {
                    let rm = match addressing {
                        RegisterAddressing::Offset { rm, .. }
                        | RegisterAddressing::Pre { rm, .. }
                        | RegisterAddressing::Post { rm, .. } => rm,
                    };
                    base_reads |= 1 << rm;
                }
                match transfer.op {
                    TransferOp::Load | TransferOp::LoadSigned(_) => {
                        let mut writes = writeback | (1 << transfer.rt);
                        if let Some(rt2) = transfer.rt2 {
                            writes |= 1 << rt2;
                        }
                        (base_reads, writes)
                    }
                    TransferOp::Store => {
                        let mut reads = base_reads | (1 << transfer.rt);
                        if let Some(rt2) = transfer.rt2 {
                            reads |= 1 << rt2;
                        }
                        (reads, writeback)
                    }
                }
            }
            Self::BlockTransfer(transfer) => {
                let list = u32::from(transfer.register_list);
                let base = 1 << transfer.rn;
                let writeback = if transfer.writeback { base } else { 0 };
                match transfer.op {
                    TransferOp::Load => (base, list | writeback),
                    TransferOp::Store => (base | list, writeback),
                    TransferOp::LoadSigned(_) => {
                        unreachable!("block transfers do not support signed loads")
                    }
                }
            }
        }
    }
}

impl Region {
    pub fn optimize(&mut self) -> Option<Plan> {
        let mut flags = None;
        for inst in self.body.iter_mut().rev() {
            if let Instruction::Alu(op) = inst
                && op.sets_flags
            {
                if flags.is_none() {
                    flags = Some(op.kind);
                } else {
                    op.sets_flags = false;
                }
            }
        }
        self.body.retain(|inst| {
            !matches!(
                inst,
                Instruction::Alu(Operation {
                    dst: None,
                    sets_flags: false,
                    ..
                })
            )
        });

        // Keep NZCV in host flags. Sink the last producer across independent
        // operations only. Plain memory MOVs and address LEAs preserve flags.
        if let Some(index) = self.body.iter().rposition(|inst| {
            matches!(
                inst,
                Instruction::Alu(Operation {
                    sets_flags: true,
                    ..
                })
            )
        }) {
            let tail = &self.body[index + 1..];
            if tail.iter().any(|inst| {
                !matches!(
                    inst,
                    Instruction::Transfer(_) | Instruction::BlockTransfer(_)
                )
            }) {
                let (reads, writes) = self.body[index].effects();
                for next in tail {
                    let (inputs, outputs) = next.effects();
                    if writes & inputs != 0 || (reads | writes) & outputs != 0 {
                        return None;
                    }
                }
                self.body[index..].rotate_left(1);
            }
        }

        let mut memory: Option<MemoryWindow> = None;
        let mut live_in = 0;
        let mut dirty = 0;
        let mut computed = 0;
        let mut block_transfer_seen = false;
        for &inst in &self.body {
            let (reads, writes) = inst.effects();
            live_in |= reads & !dirty;
            dirty |= writes;
            match inst {
                Instruction::Transfer(transfer) => {
                    let advance = match transfer.addressing {
                        Addressing::Offset => false,
                        Addressing::Post if transfer.offset == i16::from(transfer.size.bytes()) => {
                            true
                        }
                        Addressing::Register(_) => return None,
                        _ => return None,
                    };
                    // Streaming pairs need a pair-sized iteration limit. Keep them
                    // on the precise path until the stream model represents that.
                    if advance && (transfer.rt2.is_some() || transfer.rt == transfer.rn) {
                        return None;
                    }
                    let offset = i32::from(transfer.access_offset());
                    let elements = if transfer.rt2.is_some() { 2 } else { 1 };
                    let end = offset + i32::from(transfer.size.bytes()) * elements;
                    let permission = match transfer.op {
                        TransferOp::Load | TransferOp::LoadSigned(_) => {
                            computed |= 1 << transfer.rt;
                            if let Some(rt2) = transfer.rt2 {
                                computed |= 1 << rt2;
                            }
                            FAST_PERM_READ
                        }
                        TransferOp::Store => FAST_PERM_WRITE,
                    };
                    if let Some(window) = &mut memory {
                        if window.anchor_at_first
                            || window.base != transfer.rn
                            || window.stride.is_some()
                            || advance
                        {
                            return None;
                        }
                        window.first = window.first.min(offset);
                        window.end = window.end.max(end);
                        window.permissions |= permission;
                    } else {
                        if block_transfer_seen {
                            return None;
                        }
                        memory = Some(MemoryWindow {
                            base: transfer.rn,
                            first: offset,
                            end,
                            permissions: permission,
                            stride: advance.then_some(transfer.size),
                            wraps32: false,
                            anchor_at_first: false,
                            iteration_delta: 0,
                            base_redefined: false,
                        });
                    }
                }
                Instruction::BlockTransfer(transfer) => {
                    if transfer.register_list & (1 << 15) != 0 {
                        return None;
                    }
                    let count = transfer.register_list.count_ones() as i32;
                    let (first, end) = match (transfer.p, transfer.u) {
                        (false, true) => (0, count * 4),
                        (true, true) => (4, (count + 1) * 4),
                        (false, false) => (-(count - 1) * 4, 4),
                        (true, false) => (-count * 4, 0),
                    };
                    let permission = match transfer.op {
                        TransferOp::Load => FAST_PERM_READ,
                        TransferOp::Store => FAST_PERM_WRITE,
                        TransferOp::LoadSigned(_) => {
                            unreachable!("block transfers do not support signed loads")
                        }
                    };
                    if transfer.writeback
                        && transfer.op == TransferOp::Load
                        && transfer.register_list & (1 << transfer.rn) != 0
                    {
                        return None;
                    }
                    let Some(window) = &mut memory else {
                        if block_transfer_seen || computed & (1 << transfer.rn) != 0 {
                            return None;
                        }
                        let writeback = if transfer.writeback {
                            count * 4 * if transfer.u { 1 } else { -1 }
                        } else {
                            0
                        };
                        memory = Some(MemoryWindow {
                            base: transfer.rn,
                            first,
                            end,
                            permissions: permission,
                            stride: None,
                            wraps32: true,
                            anchor_at_first: true,
                            iteration_delta: writeback,
                            base_redefined: transfer.op == TransferOp::Load
                                && !transfer.writeback
                                && transfer.register_list & (1 << transfer.rn) != 0,
                        });
                        block_transfer_seen = true;
                        if transfer.op == TransferOp::Load {
                            computed |= u32::from(transfer.register_list);
                        }
                        if transfer.writeback {
                            computed |= 1 << transfer.rn;
                        }
                        continue;
                    };
                    if !window.wraps32 || window.base != transfer.rn || window.base_redefined {
                        return None;
                    }
                    let access_first = window.iteration_delta + first;
                    let access_end = window.iteration_delta + end;
                    window.first = window.first.min(access_first);
                    window.end = window.end.max(access_end);
                    window.permissions |= permission;
                    if transfer.writeback {
                        let delta = count * 4 * if transfer.u { 1 } else { -1 };
                        window.iteration_delta += delta;
                    }
                    if transfer.op == TransferOp::Load {
                        computed |= u32::from(transfer.register_list);
                        if transfer.register_list & (1 << window.base) != 0 {
                            window.base_redefined = !transfer.writeback;
                        }
                    }
                    if transfer.writeback {
                        computed |= 1 << transfer.rn;
                    }
                }
                Instruction::Alu(_) | Instruction::Binary { .. } => {
                    if let Some(window) = &mut memory
                        && window.wraps32
                        && writes & (1 << window.base) != 0
                    {
                        window.base_redefined = true;
                    }
                    computed |= writes;
                }
            }
        }
        if let Some(window) = &memory {
            if window.wraps32
                && self
                    .body
                    .iter()
                    .any(|inst| matches!(inst, Instruction::Transfer(_)))
            {
                return None;
            }
            if (!window.wraps32 && computed & (1 << window.base) != 0)
                || window.end - window.first > PAGE_SIZE as i32
            {
                return None;
            }
        }
        Some(Plan {
            memory,
            flags,
            live_in,
            dirty,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::transfer::BlockTransfer;

    fn block_transfer(op: TransferOp, p: bool, u: bool, register_list: u16) -> Instruction {
        Instruction::BlockTransfer(BlockTransfer {
            op,
            rn: 1,
            register_list,
            p,
            u,
            writeback: true,
        })
    }

    #[test]
    fn block_transfer_window_rejects_redefined_base() {
        let mut region = Region {
            body: vec![
                block_transfer(TransferOp::Load, false, true, 1 << 5),
                Instruction::Alu(Operation {
                    kind: Arithmetic::Add,
                    width: Width::W32,
                    dst: Some(1),
                    lhs: 1,
                    rhs: Operand::Immediate(4),
                    sets_flags: false,
                }),
                block_transfer(TransferOp::Store, false, true, 1 << 4),
            ],
            exit: Exit::Svc { pc: 0, imm: 0 },
        };
        assert!(region.optimize().is_none());
    }

    #[test]
    fn writeback_load_rejects_base_in_register_list() {
        let mut region = Region {
            body: vec![block_transfer(
                TransferOp::Load,
                false,
                true,
                (1 << 1) | (1 << 4),
            )],
            exit: Exit::Svc { pc: 0, imm: 0 },
        };
        assert!(region.optimize().is_none());
    }

    #[test]
    fn loaded_base_cannot_anchor_a_later_block_transfer() {
        let mut region = Region {
            body: vec![
                Instruction::BlockTransfer(BlockTransfer {
                    op: TransferOp::Load,
                    rn: 1,
                    register_list: 1 << 1,
                    p: false,
                    u: true,
                    writeback: false,
                }),
                block_transfer(TransferOp::Store, false, true, 1 << 4),
            ],
            exit: Exit::Svc { pc: 0, imm: 0 },
        };
        assert!(region.optimize().is_none());
    }

    #[test]
    fn sequential_block_transfer_modes_build_a_zero_delta_window() {
        for (first_p, first_u, second_p, second_u, first, end) in [
            (false, true, true, false, 0, 12),
            (true, true, false, false, 4, 16),
            (false, false, true, true, -8, 4),
            (true, false, false, true, -12, 0),
        ] {
            let mut region = Region {
                body: vec![
                    block_transfer(
                        TransferOp::Store,
                        first_p,
                        first_u,
                        (1 << 2) | (1 << 6) | (1 << 9),
                    ),
                    block_transfer(
                        TransferOp::Load,
                        second_p,
                        second_u,
                        (1 << 3) | (1 << 7) | (1 << 10),
                    ),
                ],
                exit: Exit::Svc { pc: 0, imm: 0 },
            };
            let plan = region
                .optimize()
                .expect("block transfers form a linear region");
            let window = plan
                .memory
                .expect("block transfers require a memory window");
            assert!(window.wraps32);
            assert!(window.anchor_at_first);
            assert_eq!((window.first, window.end), (first, end));
            assert_eq!(window.iteration_delta, 0);
            assert_eq!(window.permissions, FAST_PERM_READ | FAST_PERM_WRITE);
        }
    }
}
