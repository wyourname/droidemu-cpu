//! Integer memory transfers. All offsets are in bytes relative to the original base.

use super::Width;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    Byte = 1,
    Half = 2,
    Word = 4,
    Double = 8,
}

impl Size {
    pub fn bytes(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterAddressing {
    Offset {
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        add: bool,
    },
    Pre {
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        add: bool,
    },
    Post {
        rm: u8,
        shift_type: u8,
        shift_imm: u8,
        add: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Addressing {
    Offset,
    Pre,
    Post,
    Register(RegisterAddressing),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferOp {
    Load,
    /// Sign-extend each element to the destination register width.
    LoadSigned(Width),
    Store,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockTransfer {
    pub op: TransferOp,
    pub rn: u8,
    pub register_list: u16,
    pub p: bool,
    pub u: bool,
    pub writeback: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub op: TransferOp,
    pub size: Size,
    pub rt: u8,
    /// A pair's second element follows the first at one element's stride.
    pub rt2: Option<u8>,
    pub rn: u8,
    pub offset: i16,
    pub addressing: Addressing,
}

impl Transfer {
    pub fn access_offset(self) -> i16 {
        match self.addressing {
            Addressing::Offset | Addressing::Pre => self.offset,
            Addressing::Post | Addressing::Register(_) => 0,
        }
    }

    pub fn register_addressing(self) -> Option<RegisterAddressing> {
        match self.addressing {
            Addressing::Register(addressing) => Some(addressing),
            Addressing::Offset | Addressing::Pre | Addressing::Post => None,
        }
    }

    pub fn has_writeback(self) -> bool {
        matches!(
            self.addressing,
            Addressing::Pre
                | Addressing::Post
                | Addressing::Register(RegisterAddressing::Pre { .. })
                | Addressing::Register(RegisterAddressing::Post { .. })
        )
    }

    /// Apply this delta to the original base only after all accesses succeed.
    /// Register-offset writeback is computed by the lowering path from its
    /// register operand, so this immediate helper returns `None` for it.
    pub fn writeback(self) -> Option<i16> {
        match self.addressing {
            Addressing::Pre | Addressing::Post => Some(self.offset),
            Addressing::Offset | Addressing::Register(_) => None,
        }
    }
}
