//! W^X-safe direct block linking registry for compiled A64 blocks.
//!
//! Static exits (`B`, `BL`, `B.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`, fallthrough)
//! emit a patchable 5-byte `jmp rel32` initially targeting an out-of-line
//! dispatch stub. When the target block is compiled and not covered by the
//! active `until_pc`, the jump is patched through the writable alias of the
//! dual-mapped code slab directly to the target's `chain_entry` (forward edges)
//! or `backedge_entry` (backward/self edges that poll the cooperative stop byte).
use crate::block::BlockCache;
use crate::block::cache::{FastBuildHasher, FastHashMap};
use crate::callback::PAGE_MASK;

use super::code_buffer::CodeAllocation;

/// One patchable static exit site emitted inside a compiled A64 block.
#[derive(Clone, Copy)]
pub(crate) struct LinkExitSite {
    /// Offset of the `0xE9` opcode of `jmp rel32` from the block allocation start.
    pub site_offset: usize,
    /// Offset of the out-of-line unlinked fallback stub from the block allocation start.
    pub unlink_offset: usize,
    /// Static A64 target PC.
    pub target_pc: u64,
    /// True when `target_pc <= src_block_pc` (requires stop-flag polling on entry).
    pub is_backedge: bool,
}

/// Assembled A64 block code together with its entry points and patchable exit sites.
pub(crate) struct CompiledA64 {
    pub code: Vec<u8>,
    /// Offset of the forward-link entry (`chain_entry`) from byte 0 (`backedge_entry`).
    pub chain_entry_offset: usize,
    /// Offset of the normal entry (used by `run_jit` and `JitDispatchTable`).
    pub entry_offset: usize,
    /// Static outgoing link sites within `code`.
    pub exits: Vec<LinkExitSite>,
}

#[derive(Clone, Copy)]
struct LinkTarget {
    backedge_entry: *const u8,
    chain_entry: *const u8,
}

unsafe impl Send for LinkTarget {}
unsafe impl Sync for LinkTarget {}

#[derive(Clone, Copy)]
struct LinkRecord {
    src_pc: u64,
    src_alloc: CodeAllocation,
    site_offset: usize,
    unlink_rx: *const u8,
    is_backedge: bool,
}

unsafe impl Send for LinkRecord {}
unsafe impl Sync for LinkRecord {}

/// Tracks live A64 targets and patchable jump sites for direct block chaining.
pub(crate) struct LinkTable {
    targets: FastHashMap<u64, LinkTarget>,
    incoming: FastHashMap<u64, Vec<LinkRecord>>,
    outgoing: FastHashMap<u64, Vec<u64>>,
    active_until: Option<u64>,
    guarded_targets: Vec<u64>,
}

impl LinkTable {
    pub fn new() -> Self {
        Self {
            targets: FastHashMap::with_capacity_and_hasher(1024, FastBuildHasher),
            incoming: FastHashMap::with_capacity_and_hasher(1024, FastBuildHasher),
            outgoing: FastHashMap::with_capacity_and_hasher(1024, FastBuildHasher),
            active_until: None,
            guarded_targets: Vec::new(),
        }
    }

    #[inline(always)]
    fn is_guarded(&self, target_pc: u64) -> bool {
        self.guarded_targets.contains(&target_pc)
    }

    #[inline(always)]
    fn patch_record(record: &LinkRecord, target: &LinkTarget) {
        let dst = if record.is_backedge {
            target.backedge_entry
        } else {
            target.chain_entry
        };
        unsafe {
            record.src_alloc.patch_jmp_rel32(record.site_offset, dst);
        }
    }

    #[inline(always)]
    fn unlink_record(record: &LinkRecord) {
        unsafe {
            let ok = record
                .src_alloc
                .patch_jmp_rel32(record.site_offset, record.unlink_rx);
            debug_assert!(ok, "intra-block unlink target must be within i32 range");
        }
    }

    /// Synchronize the guarded-target set with the current run's `until` address.
    ///
    /// Any compiled block whose byte span `[pc, pc + byte_len)` contains `until`
    /// has its incoming direct links unlinked so execution falls through the
    /// dispatch trampoline and exits accurately at `until`.
    pub fn set_active_until(&mut self, until: u64, cache: &BlockCache) {
        if self.active_until == Some(until) {
            return;
        }
        self.active_until = Some(until);

        // Re-link any blocks that were only guarded for a previous `until`.
        if !self.guarded_targets.is_empty() {
            let previous = std::mem::take(&mut self.guarded_targets);
            for pc in previous {
                if let Some(target) = self.targets.get(&pc).copied()
                    && let Some(records) = self.incoming.get(&pc)
                {
                    for record in records {
                        Self::patch_record(record, &target);
                    }
                }
            }
        }

        if !cache.is_code_page(until & PAGE_MASK) {
            return;
        }

        for pc in cache.blocks_covering(until) {
            if self.targets.contains_key(&pc) && !self.guarded_targets.contains(&pc) {
                self.guarded_targets.push(pc);
                if let Some(records) = self.incoming.get(&pc) {
                    for record in records {
                        Self::unlink_record(record);
                    }
                }
            }
        }
    }

    /// Register a newly compiled A64 block, patch all waiting incoming links,
    /// and link its own outgoing static exits whose targets are already compiled.
    pub fn register_a64(
        &mut self,
        src_pc: u64,
        byte_len: u32,
        alloc: CodeAllocation,
        compiled: &CompiledA64,
    ) {
        // Retire any stale link metadata if `src_pc` was replaced without an
        // explicit prior invalidation.
        if self.targets.contains_key(&src_pc) || self.outgoing.contains_key(&src_pc) {
            self.invalidate_pc(src_pc);
        }

        let target = LinkTarget {
            backedge_entry: alloc.rx,
            chain_entry: unsafe { alloc.rx.add(compiled.chain_entry_offset) },
        };
        self.targets.insert(src_pc, target);

        let covered_by_until = self
            .active_until
            .is_some_and(|u| u.wrapping_sub(src_pc) < u64::from(byte_len));
        if covered_by_until {
            if !self.guarded_targets.contains(&src_pc) {
                self.guarded_targets.push(src_pc);
            }
        } else if let Some(records) = self.incoming.get(&src_pc) {
            for record in records {
                Self::patch_record(record, &target);
            }
        }

        if compiled.exits.is_empty() {
            return;
        }

        let mut out_targets = Vec::with_capacity(compiled.exits.len());
        for exit in &compiled.exits {
            let record = LinkRecord {
                src_pc,
                src_alloc: alloc,
                site_offset: exit.site_offset,
                unlink_rx: unsafe { alloc.rx.add(exit.unlink_offset) },
                is_backedge: exit.is_backedge,
            };
            if !self.is_guarded(exit.target_pc)
                && let Some(dst_target) = self.targets.get(&exit.target_pc)
            {
                Self::patch_record(&record, dst_target);
            }
            self.incoming
                .entry(exit.target_pc)
                .or_default()
                .push(record);
            if !out_targets.contains(&exit.target_pc) {
                out_targets.push(exit.target_pc);
            }
        }
        self.outgoing.insert(src_pc, out_targets);
    }

    /// Unlink all incoming edges targeting any PC in `pcs` and remove dead
    /// outgoing records owned by invalidated blocks.
    pub fn invalidate_pcs(&mut self, pcs: &[u64]) {
        for &pc in pcs {
            self.invalidate_pc(pc);
        }
    }

    fn invalidate_pc(&mut self, pc: u64) {
        if self.targets.remove(&pc).is_some()
            && let Some(records) = self.incoming.get(&pc)
        {
            for record in records {
                Self::unlink_record(record);
            }
        }
        if let Some(out_targets) = self.outgoing.remove(&pc) {
            for target_pc in out_targets {
                if let Some(records) = self.incoming.get_mut(&target_pc) {
                    records.retain(|r| r.src_pc != pc);
                    if records.is_empty() {
                        self.incoming.remove(&target_pc);
                    }
                }
            }
        }
        if let Some(pos) = self.guarded_targets.iter().position(|&p| p == pc) {
            self.guarded_targets.swap_remove(pos);
        }
    }

    pub fn clear(&mut self) {
        self.targets.clear();
        self.incoming.clear();
        self.outgoing.clear();
        self.guarded_targets.clear();
    }
}
