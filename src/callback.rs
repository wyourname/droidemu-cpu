use crate::error::Result;

/// Guest virtual memory page size (4 KiB).
pub const PAGE_SHIFT: u32 = 12;
pub const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
pub const PAGE_MASK: u64 = !(PAGE_SIZE - 1);

/// Fast-path page permission bits exposed by [`MemoryCallbacks::translate_fast_page`].
pub const FAST_PERM_READ: u8 = 1 << 0;
pub const FAST_PERM_WRITE: u8 = 1 << 1;
pub const FAST_PERM_EXEC: u8 = 1 << 2;

/// Number of direct-mapped entries in [`SoftTlb`].
pub const SOFT_TLB_BITS: u32 = 10;
pub const SOFT_TLB_ENTRIES: usize = 1 << SOFT_TLB_BITS;
pub const SOFT_TLB_MASK: usize = SOFT_TLB_ENTRIES - 1;

/// Sentinel stored in empty or unpermitted [`SoftTlbEntry`] tag fields.
///
/// Valid guest page bases always have their low 12 bits cleared, so `u64::MAX`
/// never collides with a mapped page.
pub const INVALID_TLB_PAGE: u64 = u64::MAX;

/// One 32-byte aligned entry in the direct-mapped software TLB.
///
/// Separate `read_tag` and `write_tag` fields allow the native x86-64 JIT to
/// verify page-crossing, tag match, read/write permission, and SMC code-page
/// write protection with a single comparison and a single branch.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct SoftTlbEntry {
    /// Page-aligned guest address if `FAST_PERM_READ` is permitted, else [`INVALID_TLB_PAGE`].
    pub read_tag: u64,
    /// Page-aligned guest address if `FAST_PERM_WRITE` is permitted and the page
    /// contains no translated code, else [`INVALID_TLB_PAGE`].
    pub write_tag: u64,
    /// Precomputed `(host_page as u64).wrapping_sub(guest_page)` so the JIT can
    /// compute `host_ptr = guest_addr.wrapping_add(host_addend)` in one op.
    pub host_addend: u64,
    /// Page-aligned guest address when occupied, or [`INVALID_TLB_PAGE`] when empty.
    pub guest_page: u64,
}

// SAFETY: Host pointers come from the embedder's mapped guest memory, which is
// synchronized by the embedder's own memory epoch and backend locks.
unsafe impl Send for SoftTlbEntry {}
unsafe impl Sync for SoftTlbEntry {}

impl SoftTlbEntry {
    pub const EMPTY: Self = Self {
        read_tag: INVALID_TLB_PAGE,
        write_tag: INVALID_TLB_PAGE,
        host_addend: 0,
        guest_page: INVALID_TLB_PAGE,
    };
}

/// Direct-mapped software TLB used by both the cached block interpreter and the
/// native x86-64 JIT.
pub struct SoftTlb {
    entries: Box<[SoftTlbEntry; SOFT_TLB_ENTRIES]>,
    epoch: u64,
}

impl SoftTlb {
    pub fn new() -> Self {
        Self {
            entries: Box::new([SoftTlbEntry::EMPTY; SOFT_TLB_ENTRIES]),
            epoch: u64::MAX,
        }
    }

    #[inline(always)]
    pub fn index(addr: u64) -> usize {
        ((addr >> PAGE_SHIFT) as usize) & SOFT_TLB_MASK
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut SoftTlbEntry {
        self.entries.as_mut_ptr()
    }

    /// Flush all entries if the embedder's memory mapping epoch changed.
    #[inline(always)]
    pub fn sync_epoch(&mut self, current_epoch: u64) {
        if self.epoch != current_epoch {
            self.flush();
            self.epoch = current_epoch;
        }
    }

    pub fn flush(&mut self) {
        self.entries.fill(SoftTlbEntry::EMPTY);
    }

    #[inline(always)]
    pub fn invalidate_page(&mut self, page_addr: u64) {
        let page = page_addr & PAGE_MASK;
        let slot = &mut self.entries[Self::index(page)];
        if slot.guest_page == page {
            *slot = SoftTlbEntry::EMPTY;
        }
    }

    /// Invalidate a nonempty span, limiting the walk to the size of the TLB.
    pub(crate) fn invalidate_range(&mut self, addr: u64, len: usize) {
        let first = addr >> PAGE_SHIFT;
        let last = addr.saturating_add(len as u64 - 1) >> PAGE_SHIFT;
        if last - first + 1 >= SOFT_TLB_ENTRIES as u64 {
            self.flush();
            return;
        }
        for page in first..=last {
            self.invalidate_page(page << PAGE_SHIFT);
        }
    }

    /// Clear write permission on a cached page so guest stores to translated
    /// code pages trap to the slow path for self-modifying-code invalidation.
    #[inline(always)]
    pub fn protect_code_page(&mut self, page_addr: u64) {
        let page = page_addr & PAGE_MASK;
        let slot = &mut self.entries[Self::index(page)];
        if slot.guest_page == page {
            slot.write_tag = INVALID_TLB_PAGE;
        }
    }

    #[inline(always)]
    pub fn insert(&mut self, page_addr: u64, host_page: *mut u8, perms: u8) {
        let page = page_addr & PAGE_MASK;
        let slot = &mut self.entries[Self::index(page)];
        *slot = SoftTlbEntry {
            read_tag: if perms & FAST_PERM_READ != 0 {
                page
            } else {
                INVALID_TLB_PAGE
            },
            write_tag: if perms & FAST_PERM_WRITE != 0 {
                page
            } else {
                INVALID_TLB_PAGE
            },
            host_addend: (host_page as usize as u64).wrapping_sub(page),
            guest_page: page,
        };
    }

    /// Fast-path lookup for a single-page access of `size` bytes with `perm`.
    #[inline(always)]
    pub fn lookup(&self, addr: u64, size: usize, perm: u8) -> Option<*mut u8> {
        let offset = (addr & (PAGE_SIZE - 1)) as usize;
        if size == 0 || offset + size > PAGE_SIZE as usize {
            return None;
        }
        let page = addr & PAGE_MASK;
        let entry = &self.entries[Self::index(addr)];
        let permitted = match perm {
            FAST_PERM_READ => entry.read_tag == page,
            FAST_PERM_WRITE => entry.write_tag == page,
            p if p == (FAST_PERM_READ | FAST_PERM_WRITE) => {
                entry.read_tag == page && entry.write_tag == page
            }
            _ => false,
        };
        permitted.then(|| addr.wrapping_add(entry.host_addend) as usize as *mut u8)
    }
}

impl Default for SoftTlb {
    fn default() -> Self {
        Self::new()
    }
}

/// Opaque identity of a guest address space, independent of the provider's address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressSpaceId(u64);

impl AddressSpaceId {
    /// Allocate once per address space. Copy only for handles sharing that space.
    pub fn fresh() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .expect("address space IDs exhausted");
        Self(id)
    }
}

/// Memory access callbacks for the interpreter/JIT to read/write guest memory.
pub trait MemoryCallbacks {
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> Result<()>;
    fn write_bytes(&self, addr: u64, buf: &[u8]) -> Result<()>;

    fn fetch_u16(&self, addr: u64) -> Result<u16> {
        self.read_u16(addr)
    }

    fn fetch_u32(&self, addr: u64) -> Result<u32> {
        self.read_u32(addr)
    }

    fn read_u8(&self, addr: u64) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_bytes(addr, &mut buf)?;
        Ok(buf[0])
    }

    fn read_u16(&self, addr: u64) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_bytes(addr, &mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_u32(&self, addr: u64) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read_bytes(addr, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&self, addr: u64) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_bytes(addr, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn write_u8(&self, addr: u64, val: u8) -> Result<()> {
        self.write_bytes(addr, &[val])
    }

    fn write_u16(&self, addr: u64, val: u16) -> Result<()> {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    fn write_u32(&self, addr: u64, val: u32) -> Result<()> {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    fn write_u64(&self, addr: u64, val: u64) -> Result<()> {
        self.write_bytes(addr, &val.to_le_bytes())
    }

    /// Opt into cache reuse across engine runs. By default each run is isolated.
    ///
    /// Return the same ID only for the same address space. While the ID matches,
    /// code writes, unmaps, and permission removals must be reported to the
    /// engine via `invalidate_range` or `notify_write`, and mapping/hook
    /// changes must bump `memory_epoch` so the `SoftTlb` drops stale pages.
    fn address_space_id(&self) -> Option<AddressSpaceId> {
        None
    }

    /// Optional fast-path page translation for direct host memory access.
    ///
    /// Embedders may return `Some((host_page_ptr, perms))` for the 4 KiB page
    /// starting at `page_addr` only for permission bits that require no memory
    /// hooks. Any missing bit forces accesses with that permission onto the
    /// trait callbacks above. The whole page must remain accessible with those
    /// permissions during execution. Serialize remaps with execution and bump
    /// the epoch before re-entering the engine with changed host pointers.
    fn translate_fast_page(&self, _page_addr: u64) -> Option<(*mut u8, u8)> {
        None
    }

    /// Monotonic counter incremented whenever memory mappings, page
    /// permissions, or memory hooks change.
    fn memory_epoch(&self) -> u64 {
        0
    }
}
