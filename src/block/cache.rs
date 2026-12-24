use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use super::{BlockKey, DecodedBlock};
use crate::callback::{PAGE_MASK, PAGE_SIZE};

const L1_BITS: usize = 15;
const L1_SIZE: usize = 1 << L1_BITS;
const L1_MASK: usize = L1_SIZE - 1;
const EMPTY_SLOT: u32 = u32::MAX;

/// Fast non-cryptographic hasher for internal guest address and [`BlockKey`] maps.
///
/// Translation tables are keyed solely by guest PCs and page addresses inside a
/// single engine instance, so SipHash overhead is unnecessary.
#[derive(Default)]
pub(crate) struct FastHasher {
    state: u64,
}

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for &b in rem {
                tail = (tail << 8) | u64::from(b);
            }
            self.mix(tail);
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher::default()
    }
}

pub(crate) type FastHashMap<K, V> = HashMap<K, V, FastBuildHasher>;

/// Diagnostic counters for the block translation cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockCacheStats {
    pub live_blocks: usize,
    pub tracked_code_pages: usize,
    pub translations: u64,
    pub invalidations: u64,
}

/// Two-level basic-block translation cache with O(1) L1 probe and exact
/// page-granularity invalidation.
pub struct BlockCache {
    l1: Box<[u32]>,
    blocks: Vec<Option<DecodedBlock>>,
    free_ids: Vec<u32>,
    by_key: FastHashMap<BlockKey, u32>,
    by_page: FastHashMap<u64, Vec<u32>>,
    translations: u64,
    invalidations: u64,
}

impl BlockCache {
    pub fn new() -> Self {
        Self {
            l1: vec![EMPTY_SLOT; L1_SIZE].into_boxed_slice(),
            blocks: Vec::with_capacity(1024),
            free_ids: Vec::new(),
            by_key: FastHashMap::with_capacity_and_hasher(1024, FastBuildHasher),
            by_page: FastHashMap::with_capacity_and_hasher(128, FastBuildHasher),
            translations: 0,
            invalidations: 0,
        }
    }

    #[inline(always)]
    pub fn lookup_id(&mut self, key: BlockKey) -> Option<u32> {
        let slot = key.l1_slot(L1_MASK);
        let candidate = self.l1[slot];
        if candidate != EMPTY_SLOT
            && let Some(block) = self.blocks[candidate as usize].as_ref()
            && block.key == key
        {
            return Some(candidate);
        }
        let id = *self.by_key.get(&key)?;
        self.l1[slot] = id;
        Some(id)
    }

    /// Inspect a translation without disturbing the execution lookup cache.
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    pub(crate) fn find(&self, key: BlockKey) -> Option<&DecodedBlock> {
        self.by_key.get(&key).map(|&id| self.get(id))
    }

    #[inline(always)]
    pub fn get(&self, id: u32) -> &DecodedBlock {
        self.blocks[id as usize]
            .as_ref()
            .expect("live block id must exist in BlockCache")
    }

    #[inline(always)]
    pub fn get_mut(&mut self, id: u32) -> &mut DecodedBlock {
        self.blocks[id as usize]
            .as_mut()
            .expect("live block id must exist in BlockCache")
    }

    pub fn insert(&mut self, block: DecodedBlock) -> u32 {
        let key = block.key;
        let page = block.page();
        let next_page = block.spans_next_page.then(|| block.next_page());

        if let Some(&existing_id) = self.by_key.get(&key) {
            let old = self.get(existing_id);
            if old.spans_next_page != block.spans_next_page {
                if let Some(second_page) = next_page {
                    self.by_page
                        .entry(second_page)
                        .or_default()
                        .push(existing_id);
                } else {
                    self.unlink_page(old.next_page(), existing_id);
                }
            }
            self.blocks[existing_id as usize] = Some(block);
            self.l1[key.l1_slot(L1_MASK)] = existing_id;
            return existing_id;
        }

        let id = if let Some(reused) = self.free_ids.pop() {
            self.blocks[reused as usize] = Some(block);
            reused
        } else {
            let id = self.blocks.len() as u32;
            self.blocks.push(Some(block));
            id
        };

        self.by_key.insert(key, id);
        self.l1[key.l1_slot(L1_MASK)] = id;
        self.by_page.entry(page).or_default().push(id);
        if let Some(second_page) = next_page {
            self.by_page.entry(second_page).or_default().push(id);
        }
        self.translations += 1;
        id
    }

    #[inline(always)]
    pub fn is_code_page(&self, page_addr: u64) -> bool {
        self.by_page.contains_key(&(page_addr & PAGE_MASK))
    }

    /// Return start PCs of all live blocks whose byte span `[pc, pc + byte_len)`
    /// contains `addr`.
    pub fn blocks_covering(&self, addr: u64) -> Vec<u64> {
        let Some(ids) = self.by_page.get(&(addr & PAGE_MASK)) else {
            return Vec::new();
        };
        ids.iter()
            .filter_map(|&id| {
                let block = self.get(id);
                (addr.wrapping_sub(block.key.pc) < u64::from(block.byte_len))
                    .then_some(block.key.pc)
            })
            .collect()
    }

    fn unlink_page(&mut self, page: u64, id: u32) {
        let ids = self.by_page.get_mut(&page).expect("missing block page");
        ids.retain(|&other| other != id);
        if ids.is_empty() {
            self.by_page.remove(&page);
        }
    }

    /// Invalidate all blocks residing on `page_addr`, returning their start PCs.
    pub fn invalidate_page(&mut self, page_addr: u64) -> Vec<u64> {
        let page = page_addr & PAGE_MASK;
        let Some(ids) = self.by_page.remove(&page) else {
            return Vec::new();
        };
        let mut removed_pcs = Vec::with_capacity(ids.len());
        for id in ids {
            let block = self.blocks[id as usize].take().expect("missing page block");
            if block.spans_next_page {
                // Unlink both memberships before recycling this ID for another block.
                let other = if block.page() == page {
                    block.next_page()
                } else {
                    block.page()
                };
                self.unlink_page(other, id);
            }
            self.by_key.remove(&block.key);
            let slot = block.key.l1_slot(L1_MASK);
            if self.l1[slot] == id {
                self.l1[slot] = EMPTY_SLOT;
            }
            self.free_ids.push(id);
            removed_pcs.push(block.key.pc);
            self.invalidations += 1;
        }
        removed_pcs
    }

    /// Invalidate all pages overlapped by `[addr, addr + len)`.
    pub fn invalidate_range(&mut self, addr: u64, len: usize) -> Vec<u64> {
        if len == 0 || self.by_page.is_empty() {
            return Vec::new();
        }
        let first_page = addr & PAGE_MASK;
        let last_page = addr.saturating_add(len as u64 - 1) & PAGE_MASK;
        let mut removed = Vec::new();
        // Sparse unmaps can cover terabytes. Bound work by the number of
        // tracked pages, even when the guest range is almost empty.
        if (last_page - first_page) / PAGE_SIZE >= self.by_page.len() as u64 {
            let pages: Vec<_> = self
                .by_page
                .keys()
                .copied()
                .filter(|page| (first_page..=last_page).contains(page))
                .collect();
            for page in pages {
                removed.extend(self.invalidate_page(page));
            }
            return removed;
        }
        let mut page = first_page;
        loop {
            removed.extend(self.invalidate_page(page));
            if page == last_page {
                break;
            }
            page = page.wrapping_add(PAGE_SIZE);
        }
        removed
    }

    pub fn clear(&mut self) {
        self.l1.fill(EMPTY_SLOT);
        self.blocks.clear();
        self.free_ids.clear();
        self.by_key.clear();
        self.by_page.clear();
    }

    pub fn stats(&self) -> BlockCacheStats {
        BlockCacheStats {
            live_blocks: self.by_key.len(),
            tracked_code_pages: self.by_page.len(),
            translations: self.translations,
            invalidations: self.invalidations,
        }
    }
}

impl Default for BlockCache {
    fn default() -> Self {
        Self::new()
    }
}
