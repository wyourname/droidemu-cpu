pub mod cache;
pub mod translate;

use std::sync::Arc;

use crate::callback::{PAGE_MASK, PAGE_SIZE};
use crate::decoder::{A32Inst, A64Inst};
use crate::interp::GuestArch;
use crate::interp::exec_a32::A32OpGroup;
use crate::interp::exec_a64::A64OpGroup;
use crate::state::CpuState;

pub use cache::{BlockCache, BlockCacheStats};
pub use translate::{MAX_BLOCK_INSNS, translate_block};

/// Unique translation key for a basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockKey {
    pub pc: u64,
    pub arch: GuestArch,
    pub thumb_mode: bool,
    pub itstate: u8,
}

impl BlockKey {
    #[inline(always)]
    pub fn from_state(state: &CpuState, arch: GuestArch) -> Self {
        let thumb_mode = arch == GuestArch::AArch32 && state.thumb_mode;
        let itstate = if thumb_mode { state.itstate } else { 0 };
        Self {
            pc: state.pc,
            arch,
            thumb_mode,
            itstate,
        }
    }

    /// Fast direct-mapped L1 slot hash.
    #[inline(always)]
    pub(crate) fn l1_slot(self, mask: usize) -> usize {
        let mixed = (self.pc >> 1)
            ^ (self.pc >> 16)
            ^ ((self.thumb_mode as u64) << 11)
            ^ ((self.itstate as u64) << 3)
            ^ ((self.arch as u64) << 12);
        (mixed as usize) & mask
    }
}

/// One decoded AArch64 instruction inside a cached basic block.
#[derive(Debug, Clone)]
pub struct A64Op {
    /// Byte offset from `DecodedBlock::key.pc`.
    pub offset: u16,
    pub inst: A64Inst,
    pub(crate) group: A64OpGroup,
}

/// One decoded, normalized AArch32/Thumb instruction inside a cached basic block.
#[derive(Debug, Clone)]
pub struct A32Op {
    /// Byte offset from `DecodedBlock::key.pc`.
    pub offset: u16,
    /// Encoded instruction size (2 or 4 bytes).
    pub size: u8,
    /// Normalized ARM condition code (`0xE` = always).
    pub cond: u8,
    /// Whether this instruction executes inside a Thumb IT block.
    pub in_it: bool,
    pub inst: A32Inst,
    pub(crate) group: A32OpGroup,
}

/// Decoded instruction payload for a cached basic block.
#[derive(Debug, Clone)]
pub enum BlockOps {
    A64(Arc<[A64Op]>),
    A32(Arc<[A32Op]>),
}

/// A translated, page-bounded guest basic block.
pub struct DecodedBlock {
    pub key: BlockKey,
    pub byte_len: u32,
    pub spans_next_page: bool,
    pub ops: BlockOps,
    pub hits: u32,
    /// Entrypoint of the compiled native x86-64 code, if JIT-compiled.
    #[cfg(feature = "jit")]
    pub jit_entry: Option<*const u8>,
}

// SAFETY: `jit_entry` points into the Engine's immutable executable arena,
// and `Engine` is externally synchronized (owned or mutex-guarded).
#[cfg(feature = "jit")]
unsafe impl Send for DecodedBlock {}
#[cfg(feature = "jit")]
unsafe impl Sync for DecodedBlock {}

impl DecodedBlock {
    #[inline(always)]
    pub fn start_pc(&self) -> u64 {
        self.key.pc
    }

    #[inline(always)]
    pub fn end_pc(&self) -> u64 {
        self.key.pc.wrapping_add(self.byte_len as u64)
    }

    #[inline(always)]
    pub fn page(&self) -> u64 {
        self.key.pc & PAGE_MASK
    }

    #[inline(always)]
    pub fn next_page(&self) -> u64 {
        self.page().wrapping_add(PAGE_SIZE)
    }

    #[inline(always)]
    pub fn insn_count(&self) -> usize {
        match &self.ops {
            BlockOps::A64(ops) => ops.len(),
            BlockOps::A32(ops) => ops.len(),
        }
    }

    /// True if `addr` lies strictly inside the block after its entry instruction.
    #[inline(always)]
    pub fn contains_mid_address(&self, addr: u64) -> bool {
        let delta = addr.wrapping_sub(self.key.pc);
        delta > 0 && delta < self.byte_len as u64
    }
}
