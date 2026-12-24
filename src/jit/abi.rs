//! Host/guest ABI, inline dispatch table, and slow-path helpers for the x86-64 JIT.

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
use std::mem::offset_of;

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
use crate::block::A64Op;
use crate::block::{BlockCache, DecodedBlock};
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
use crate::callback::SoftTlbEntry;
use crate::callback::{
    FAST_PERM_READ, FAST_PERM_WRITE, MemoryCallbacks, PAGE_MASK, PAGE_SIZE, SoftTlb,
};
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
use crate::error::CpuError;
use crate::error::Result;
use crate::interp::GuestArch;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
use crate::interp::exec_a64::{self, ExecResult};
use crate::jit::JitCompiler;
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
use crate::state::{CpuState, ExclusiveMonitor};

pub const DISPATCH_BITS: usize = 16;
pub const DISPATCH_SIZE: usize = 1 << DISPATCH_BITS;
pub const DISPATCH_MASK: usize = DISPATCH_SIZE - 1;
pub const INVALID_DISPATCH_PC: u64 = u64::MAX;

/// Exit reasons written to [`JitRuntimeCtx::exit_kind`].
pub const EXIT_CONTINUE: u32 = 0;
pub const EXIT_SVC: u32 = 1;
pub const EXIT_BRK: u32 = 2;
pub const EXIT_FAULT: u32 = 3;
pub const EXIT_REACHED_UNTIL: u32 = 4;
pub const EXIT_SMC: u32 = 5;

/// Return codes from slow-path C-ABI helpers into JIT code.
pub const HELPER_OK: u32 = 0;
pub const HELPER_FAULT: u32 = 1;
pub const HELPER_SMC: u32 = 2;
pub const HELPER_BRANCH: u32 = 3;
pub const HELPER_SVC: u32 = 4;
pub const HELPER_BRK: u32 = 5;

/// One 32-byte slot in the native block-to-block dispatch table.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct JitDispatchEntry {
    pub guest_pc: u64,
    pub code_ptr: *const u8,
    pub byte_len: u32,
    pub insn_count: u32,
    /// A32 uses the Thumb byte followed by ITSTATE. A64 has a disjoint tag.
    pub mode: u32,
}

unsafe impl Send for JitDispatchEntry {}
unsafe impl Sync for JitDispatchEntry {}

impl JitDispatchEntry {
    pub const EMPTY: Self = Self {
        guest_pc: INVALID_DISPATCH_PC,
        code_ptr: std::ptr::null(),
        byte_len: 0,
        insn_count: 0,
        mode: u32::MAX,
    };
}

/// Direct-mapped native dispatch table probed inline at the tail of every JIT block.
pub struct JitDispatchTable {
    entries: Box<[JitDispatchEntry]>,
}

impl JitDispatchTable {
    pub fn new() -> Self {
        Self {
            entries: vec![JitDispatchEntry::EMPTY; DISPATCH_SIZE].into_boxed_slice(),
        }
    }

    #[inline(always)]
    pub(crate) const fn shift(arch: GuestArch) -> u8 {
        match arch {
            GuestArch::AArch32 => 1,
            GuestArch::AArch64 => 2,
        }
    }

    pub(crate) const A64_MODE: u32 = 1 << 16;

    #[inline(always)]
    const fn encode_mode(key: crate::block::BlockKey) -> u32 {
        match key.arch {
            GuestArch::AArch32 => (key.thumb_mode as u32) | ((key.itstate as u32) << 8),
            GuestArch::AArch64 => Self::A64_MODE,
        }
    }

    #[inline(always)]
    pub fn index(pc: u64, arch: GuestArch) -> usize {
        let shifted = pc >> Self::shift(arch);
        ((shifted ^ (shifted >> DISPATCH_BITS)) as usize) & DISPATCH_MASK
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut JitDispatchEntry {
        self.entries.as_mut_ptr()
    }

    #[inline(always)]
    pub fn insert(&mut self, block: &DecodedBlock, code_ptr: *const u8) {
        let key = block.key;
        self.entries[Self::index(key.pc, key.arch)] = JitDispatchEntry {
            guest_pc: key.pc,
            code_ptr,
            byte_len: block.byte_len,
            insn_count: block.insn_count() as u32,
            mode: Self::encode_mode(key),
        };
    }

    /// Re-populate the direct-mapped slot if another colliding block evicted it.
    #[inline(always)]
    pub fn refresh(&mut self, block: &DecodedBlock, code_ptr: *const u8) {
        let key = block.key;
        let mode = Self::encode_mode(key);
        let slot = &mut self.entries[Self::index(key.pc, key.arch)];
        if slot.guest_pc != key.pc || slot.code_ptr != code_ptr || slot.mode != mode {
            *slot = JitDispatchEntry {
                guest_pc: key.pc,
                code_ptr,
                byte_len: block.byte_len,
                insn_count: block.insn_count() as u32,
                mode,
            };
        }
    }

    #[inline(always)]
    pub fn invalidate_pc(&mut self, guest_pc: u64) {
        // The page index reports PCs without decode context.
        for arch in [GuestArch::AArch32, GuestArch::AArch64] {
            let slot = &mut self.entries[Self::index(guest_pc, arch)];
            if slot.guest_pc == guest_pc {
                *slot = JitDispatchEntry::EMPTY;
            }
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(JitDispatchEntry::EMPTY);
    }
}

impl Default for JitDispatchTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Rust-side environment borrowed by slow-path JIT helpers for the duration of
/// one `enter_jit` call.
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
pub struct HostEnv<'a> {
    pub mem: &'a dyn MemoryCallbacks,
    pub tlb: *mut SoftTlb,
    pub cache: *mut BlockCache,
    pub dispatch: *mut JitDispatchTable,
    pub jit: *mut JitCompiler,
    pub last_error: Option<CpuError>,
    /// Retired guest operations executed by the interpreter inside native blocks.
    pub helper_instructions: u64,
}

/// Shared runtime context passed in `R12` to every compiled JIT block.
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
#[repr(C)]
pub struct JitRuntimeCtx {
    pub state: *mut CpuState,
    pub tlb: *mut SoftTlbEntry,
    pub dispatch: *mut JitDispatchEntry,
    pub helpers: *const JitHelpers,
    pub host_env: *mut (),
    pub until_pc: u64,
    pub budget: u64,
    pub executed_insns: u64,
    pub exit_kind: u32,
    pub exit_imm: u32,
    pub scratch_val: u64,
    /// Pointer to the cooperative stop byte polled at native block boundaries.
    pub stop_flag: *const u8,
}

/// Table of SysV64-ABI helper entrypoints pinned in `R14`.
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
#[repr(C)]
pub struct JitHelpers {
    pub exit_trampoline: *const u8,
    /// Shared A64 tail dispatch expecting `RCX = next_pc` and `R8 = delta_insns`.
    pub dispatch_a64: *const u8,
    /// Shared A64 tail dispatch reading already-committed `STATE_PC` and `CTX_EXECUTED`.
    pub dispatch_a64_committed: *const u8,
    /// Shared A32/Thumb tail dispatch reading already-committed `STATE_PC` and `CTX_EXECUTED`.
    pub dispatch_a32: *const u8,
    pub read_u8: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64) -> u32,
    pub read_u16: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64) -> u32,
    pub read_u32: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64) -> u32,
    pub read_u64: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64) -> u32,
    pub write_u8: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64, u64) -> u32,
    pub write_u16: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64, u64) -> u32,
    pub write_u32: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64, u64) -> u32,
    pub write_u64: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u64, u64) -> u32,
    pub exec_a64_op: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, *const A64Op, u64) -> u32,
    pub read_sysreg: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u32) -> u64,
    pub write_sysreg: unsafe extern "sysv64" fn(*mut JitRuntimeCtx, u32, u64),
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe impl Send for JitHelpers {}
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe impl Sync for JitHelpers {}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
impl JitHelpers {
    pub fn new(
        exit_trampoline: *const u8,
        dispatch_a64: *const u8,
        dispatch_a64_committed: *const u8,
        dispatch_a32: *const u8,
    ) -> Self {
        Self {
            exit_trampoline,
            dispatch_a64,
            dispatch_a64_committed,
            dispatch_a32,
            read_u8: helper_read_u8,
            read_u16: helper_read_u16,
            read_u32: helper_read_u32,
            read_u64: helper_read_u64,
            write_u8: helper_write_u8,
            write_u16: helper_write_u16,
            write_u32: helper_write_u32,
            write_u64: helper_write_u64,
            exec_a64_op: helper_exec_a64_op,
            read_sysreg: helper_read_sysreg,
            write_sysreg: helper_write_sysreg,
        }
    }
}

/// Compile-time verified field offsets used by the x86-64 code generator.
#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
pub mod offsets {
    use super::*;

    pub const STATE_REGS: i32 = offset_of!(CpuState, regs) as i32;
    pub const STATE_SP: i32 = offset_of!(CpuState, sp) as i32;
    pub const STATE_PC: i32 = offset_of!(CpuState, pc) as i32;
    pub const STATE_THUMB: i32 = offset_of!(CpuState, thumb_mode) as i32;
    pub const STATE_IT: i32 = offset_of!(CpuState, itstate) as i32;
    pub const STATE_NZCV: i32 = offset_of!(CpuState, nzcv) as i32;
    pub const STATE_FPCR: i32 = offset_of!(CpuState, fpcr) as i32;
    pub const STATE_FPSR: i32 = offset_of!(CpuState, fpsr) as i32;
    pub const STATE_VREGS: i32 = offset_of!(CpuState, vregs) as i32;
    pub const STATE_TPIDR_EL0: i32 = offset_of!(CpuState, tpidr_el0) as i32;
    pub const STATE_TPIDRRO_EL0: i32 = offset_of!(CpuState, tpidrro_el0) as i32;
    pub const STATE_EXCL_ADDR: i32 =
        (offset_of!(CpuState, exclusive) + offset_of!(ExclusiveMonitor, addr)) as i32;
    pub const STATE_EXCL_VALUE: i32 =
        (offset_of!(CpuState, exclusive) + offset_of!(ExclusiveMonitor, value)) as i32;
    pub const STATE_EXCL_VALID: i32 =
        (offset_of!(CpuState, exclusive) + offset_of!(ExclusiveMonitor, valid)) as i32;

    pub const CTX_STATE: i32 = offset_of!(JitRuntimeCtx, state) as i32;
    pub const CTX_TLB: i32 = offset_of!(JitRuntimeCtx, tlb) as i32;
    pub const CTX_DISPATCH: i32 = offset_of!(JitRuntimeCtx, dispatch) as i32;
    pub const CTX_HELPERS: i32 = offset_of!(JitRuntimeCtx, helpers) as i32;
    pub const CTX_UNTIL_PC: i32 = offset_of!(JitRuntimeCtx, until_pc) as i32;
    pub const CTX_BUDGET: i32 = offset_of!(JitRuntimeCtx, budget) as i32;
    pub const CTX_EXECUTED: i32 = offset_of!(JitRuntimeCtx, executed_insns) as i32;
    pub const CTX_EXIT_KIND: i32 = offset_of!(JitRuntimeCtx, exit_kind) as i32;
    pub const CTX_EXIT_IMM: i32 = offset_of!(JitRuntimeCtx, exit_imm) as i32;
    pub const CTX_SCRATCH_VAL: i32 = offset_of!(JitRuntimeCtx, scratch_val) as i32;
    pub const CTX_STOP_FLAG: i32 = offset_of!(JitRuntimeCtx, stop_flag) as i32;

    pub const TLB_READ_TAG: i32 = offset_of!(SoftTlbEntry, read_tag) as i32;
    pub const TLB_WRITE_TAG: i32 = offset_of!(SoftTlbEntry, write_tag) as i32;
    pub const TLB_HOST_ADDEND: i32 = offset_of!(SoftTlbEntry, host_addend) as i32;

    pub const DISPATCH_GUEST_PC: i32 = offset_of!(JitDispatchEntry, guest_pc) as i32;
    pub const DISPATCH_CODE_PTR: i32 = offset_of!(JitDispatchEntry, code_ptr) as i32;
    pub const DISPATCH_COUNT: i32 = offset_of!(JitDispatchEntry, insn_count) as i32;
    pub const DISPATCH_MODE: i32 = offset_of!(JitDispatchEntry, mode) as i32;
    pub const DISPATCH_BYTE_LEN: i32 = offset_of!(JitDispatchEntry, byte_len) as i32;

    pub const HELPERS_EXIT: i32 = offset_of!(JitHelpers, exit_trampoline) as i32;
    pub const HELPERS_DISPATCH_A64: i32 = offset_of!(JitHelpers, dispatch_a64) as i32;
    pub const HELPERS_DISPATCH_A64_COMMITTED: i32 =
        offset_of!(JitHelpers, dispatch_a64_committed) as i32;
    pub const HELPERS_DISPATCH_A32: i32 = offset_of!(JitHelpers, dispatch_a32) as i32;
    pub const HELPERS_READ_U8: i32 = offset_of!(JitHelpers, read_u8) as i32;
    pub const HELPERS_READ_U16: i32 = offset_of!(JitHelpers, read_u16) as i32;
    pub const HELPERS_READ_U32: i32 = offset_of!(JitHelpers, read_u32) as i32;
    pub const HELPERS_READ_U64: i32 = offset_of!(JitHelpers, read_u64) as i32;
    pub const HELPERS_WRITE_U8: i32 = offset_of!(JitHelpers, write_u8) as i32;
    pub const HELPERS_WRITE_U16: i32 = offset_of!(JitHelpers, write_u16) as i32;
    pub const HELPERS_WRITE_U32: i32 = offset_of!(JitHelpers, write_u32) as i32;
    pub const HELPERS_WRITE_U64: i32 = offset_of!(JitHelpers, write_u64) as i32;
    pub const HELPERS_EXEC_A64_OP: i32 = offset_of!(JitHelpers, exec_a64_op) as i32;
    pub const HELPERS_READ_SYSREG: i32 = offset_of!(JitHelpers, read_sysreg) as i32;
    pub const HELPERS_WRITE_SYSREG: i32 = offset_of!(JitHelpers, write_sysreg) as i32;
}

/// Populate one SoftTLB slot if the embedder allows hook-free direct access.
#[inline]
pub(crate) fn populate_tlb_page(
    mem: &dyn MemoryCallbacks,
    tlb: &mut SoftTlb,
    cache: &BlockCache,
    addr: u64,
) {
    let page = addr & PAGE_MASK;
    tlb.sync_epoch(mem.memory_epoch());
    if let Some((host_page, mut perms)) = mem.translate_fast_page(page) {
        if cache.is_code_page(page) {
            perms &= !FAST_PERM_WRITE;
        }
        if perms != 0 {
            tlb.insert(page, host_page, perms);
        }
    }
}

/// Handle potential self-modifying code after a guest write to `[addr, addr + len)`.
#[inline]
pub(crate) fn handle_smc_after_write(
    tlb: &mut SoftTlb,
    cache: &mut BlockCache,
    dispatch: &mut JitDispatchTable,
    jit: &mut JitCompiler,
    addr: u64,
    len: usize,
) -> bool {
    let removed = cache.invalidate_range(addr, len);
    if removed.is_empty() {
        return false;
    }
    for &pc in &removed {
        dispatch.invalidate_pc(pc);
    }
    jit.invalidate_pcs(&removed);
    tlb.invalidate_range(addr, len);
    true
}

/// Memory wrapper used by both the cached block interpreter and fallback JIT
/// instructions so they share the SoftTLB fast path and SMC tracking.
pub(crate) struct FastMemAdapter<'a> {
    pub mem: &'a dyn MemoryCallbacks,
    pub tlb: *mut SoftTlb,
    pub cache: *mut BlockCache,
    pub dispatch: *mut JitDispatchTable,
    pub jit: *mut JitCompiler,
    pub smc_triggered: std::cell::Cell<bool>,
}

impl<'a> FastMemAdapter<'a> {
    #[inline(always)]
    pub fn new(
        mem: &'a dyn MemoryCallbacks,
        tlb: &mut SoftTlb,
        cache: &mut BlockCache,
        dispatch: &mut JitDispatchTable,
        jit: &mut JitCompiler,
    ) -> Self {
        Self {
            mem,
            tlb: tlb as *mut SoftTlb,
            cache: cache as *mut BlockCache,
            dispatch: dispatch as *mut JitDispatchTable,
            jit: jit as *mut JitCompiler,
            smc_triggered: std::cell::Cell::new(false),
        }
    }
}

impl MemoryCallbacks for FastMemAdapter<'_> {
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> Result<()> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, buf.len(), FAST_PERM_READ) {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), buf.len());
            }
            return Ok(());
        }
        self.mem.read_bytes(addr, buf)?;
        let cache = unsafe { &*self.cache };
        populate_tlb_page(self.mem, tlb, cache, addr);
        Ok(())
    }

    fn write_bytes(&self, addr: u64, buf: &[u8]) -> Result<()> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, buf.len(), FAST_PERM_WRITE) {
            unsafe {
                std::ptr::copy_nonoverlapping(buf.as_ptr(), ptr, buf.len());
            }
            return Ok(());
        }
        self.mem.write_bytes(addr, buf)?;
        let cache = unsafe { &mut *self.cache };
        let dispatch = unsafe { &mut *self.dispatch };
        let jit = unsafe { &mut *self.jit };
        if handle_smc_after_write(tlb, cache, dispatch, jit, addr, buf.len()) {
            self.smc_triggered.set(true);
        } else {
            populate_tlb_page(self.mem, tlb, cache, addr);
        }
        Ok(())
    }

    fn fetch_u16(&self, addr: u64) -> Result<u16> {
        self.mem.fetch_u16(addr)
    }

    fn fetch_u32(&self, addr: u64) -> Result<u32> {
        self.mem.fetch_u32(addr)
    }

    #[inline(always)]
    fn read_u8(&self, addr: u64) -> Result<u8> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 1, FAST_PERM_READ) {
            return Ok(unsafe { ptr.read() });
        }
        let val = self.mem.read_u8(addr)?;
        let cache = unsafe { &*self.cache };
        populate_tlb_page(self.mem, tlb, cache, addr);
        Ok(val)
    }

    #[inline(always)]
    fn read_u16(&self, addr: u64) -> Result<u16> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 2, FAST_PERM_READ) {
            return Ok(unsafe { ptr.cast::<u16>().read_unaligned().to_le() });
        }
        let val = self.mem.read_u16(addr)?;
        let cache = unsafe { &*self.cache };
        populate_tlb_page(self.mem, tlb, cache, addr);
        Ok(val)
    }

    #[inline(always)]
    fn read_u32(&self, addr: u64) -> Result<u32> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 4, FAST_PERM_READ) {
            return Ok(unsafe { ptr.cast::<u32>().read_unaligned().to_le() });
        }
        let val = self.mem.read_u32(addr)?;
        let cache = unsafe { &*self.cache };
        populate_tlb_page(self.mem, tlb, cache, addr);
        Ok(val)
    }

    #[inline(always)]
    fn read_u64(&self, addr: u64) -> Result<u64> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 8, FAST_PERM_READ) {
            return Ok(unsafe { ptr.cast::<u64>().read_unaligned().to_le() });
        }
        let val = self.mem.read_u64(addr)?;
        let cache = unsafe { &*self.cache };
        populate_tlb_page(self.mem, tlb, cache, addr);
        Ok(val)
    }

    #[inline(always)]
    fn write_u8(&self, addr: u64, val: u8) -> Result<()> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 1, FAST_PERM_WRITE) {
            unsafe { ptr.write(val) };
            return Ok(());
        }
        self.mem.write_u8(addr, val)?;
        let cache = unsafe { &mut *self.cache };
        let dispatch = unsafe { &mut *self.dispatch };
        let jit = unsafe { &mut *self.jit };
        if handle_smc_after_write(tlb, cache, dispatch, jit, addr, 1) {
            self.smc_triggered.set(true);
        } else {
            populate_tlb_page(self.mem, tlb, cache, addr);
        }
        Ok(())
    }

    #[inline(always)]
    fn write_u16(&self, addr: u64, val: u16) -> Result<()> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 2, FAST_PERM_WRITE) {
            unsafe { ptr.cast::<u16>().write_unaligned(val.to_le()) };
            return Ok(());
        }
        self.mem.write_u16(addr, val)?;
        let cache = unsafe { &mut *self.cache };
        let dispatch = unsafe { &mut *self.dispatch };
        let jit = unsafe { &mut *self.jit };
        if handle_smc_after_write(tlb, cache, dispatch, jit, addr, 2) {
            self.smc_triggered.set(true);
        } else {
            populate_tlb_page(self.mem, tlb, cache, addr);
        }
        Ok(())
    }

    #[inline(always)]
    fn write_u32(&self, addr: u64, val: u32) -> Result<()> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 4, FAST_PERM_WRITE) {
            unsafe { ptr.cast::<u32>().write_unaligned(val.to_le()) };
            return Ok(());
        }
        self.mem.write_u32(addr, val)?;
        let cache = unsafe { &mut *self.cache };
        let dispatch = unsafe { &mut *self.dispatch };
        let jit = unsafe { &mut *self.jit };
        if handle_smc_after_write(tlb, cache, dispatch, jit, addr, 4) {
            self.smc_triggered.set(true);
        } else {
            populate_tlb_page(self.mem, tlb, cache, addr);
        }
        Ok(())
    }

    #[inline(always)]
    fn write_u64(&self, addr: u64, val: u64) -> Result<()> {
        let tlb = unsafe { &mut *self.tlb };
        if let Some(ptr) = tlb.lookup(addr, 8, FAST_PERM_WRITE) {
            unsafe { ptr.cast::<u64>().write_unaligned(val.to_le()) };
            return Ok(());
        }
        self.mem.write_u64(addr, val)?;
        let cache = unsafe { &mut *self.cache };
        let dispatch = unsafe { &mut *self.dispatch };
        let jit = unsafe { &mut *self.jit };
        if handle_smc_after_write(tlb, cache, dispatch, jit, addr, 8) {
            self.smc_triggered.set(true);
        } else {
            populate_tlb_page(self.mem, tlb, cache, addr);
        }
        Ok(())
    }
}

// ===== SysV64-ABI Slow-Path Helpers Called From JIT Code =====

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
#[inline(always)]
unsafe fn host_env<'a>(ctx: *mut JitRuntimeCtx) -> &'a mut HostEnv<'a> {
    unsafe { &mut *((*ctx).host_env.cast::<HostEnv<'a>>()) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe fn helper_read_impl(
    ctx: *mut JitRuntimeCtx,
    addr: u64,
    size: usize,
    read_fn: impl FnOnce(&dyn MemoryCallbacks, u64) -> Result<u64>,
) -> u32 {
    let env = unsafe { host_env(ctx) };
    match read_fn(env.mem, addr) {
        Ok(val) => {
            unsafe {
                (*ctx).scratch_val = val;
            }
            let tlb = unsafe { &mut *env.tlb };
            let cache = unsafe { &*env.cache };
            if ((addr & (PAGE_SIZE - 1)) as usize + size) <= PAGE_SIZE as usize {
                populate_tlb_page(env.mem, tlb, cache, addr);
            } else {
                tlb.sync_epoch(env.mem.memory_epoch());
            }
            HELPER_OK
        }
        Err(err) => {
            env.last_error = Some(err);
            HELPER_FAULT
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe fn helper_write_impl(
    ctx: *mut JitRuntimeCtx,
    addr: u64,
    size: usize,
    write_fn: impl FnOnce(&dyn MemoryCallbacks, u64) -> Result<()>,
) -> u32 {
    let env = unsafe { host_env(ctx) };
    match write_fn(env.mem, addr) {
        Ok(()) => {
            let tlb = unsafe { &mut *env.tlb };
            let cache = unsafe { &mut *env.cache };
            let dispatch = unsafe { &mut *env.dispatch };
            let jit = unsafe { &mut *env.jit };
            if handle_smc_after_write(tlb, cache, dispatch, jit, addr, size) {
                // A store can be only the first effect of a guest instruction.
                // Keep the invalidation pending until the emitter commits it.
                unsafe { (*ctx).exit_kind = EXIT_SMC };
                return HELPER_OK;
            }
            if ((addr & (PAGE_SIZE - 1)) as usize + size) <= PAGE_SIZE as usize {
                populate_tlb_page(env.mem, tlb, cache, addr);
            } else {
                tlb.sync_epoch(env.mem.memory_epoch());
            }
            HELPER_OK
        }
        Err(err) => {
            env.last_error = Some(err);
            HELPER_FAULT
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_read_u8(ctx: *mut JitRuntimeCtx, addr: u64) -> u32 {
    unsafe { helper_read_impl(ctx, addr, 1, |m, a| m.read_u8(a).map(u64::from)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_read_u16(ctx: *mut JitRuntimeCtx, addr: u64) -> u32 {
    unsafe { helper_read_impl(ctx, addr, 2, |m, a| m.read_u16(a).map(u64::from)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_read_u32(ctx: *mut JitRuntimeCtx, addr: u64) -> u32 {
    unsafe { helper_read_impl(ctx, addr, 4, |m, a| m.read_u32(a).map(u64::from)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_read_u64(ctx: *mut JitRuntimeCtx, addr: u64) -> u32 {
    unsafe { helper_read_impl(ctx, addr, 8, |m, a| m.read_u64(a)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_write_u8(ctx: *mut JitRuntimeCtx, addr: u64, val: u64) -> u32 {
    unsafe { helper_write_impl(ctx, addr, 1, |m, a| m.write_u8(a, val as u8)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_write_u16(ctx: *mut JitRuntimeCtx, addr: u64, val: u64) -> u32 {
    unsafe { helper_write_impl(ctx, addr, 2, |m, a| m.write_u16(a, val as u16)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_write_u32(ctx: *mut JitRuntimeCtx, addr: u64, val: u64) -> u32 {
    unsafe { helper_write_impl(ctx, addr, 4, |m, a| m.write_u32(a, val as u32)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_write_u64(ctx: *mut JitRuntimeCtx, addr: u64, val: u64) -> u32 {
    unsafe { helper_write_impl(ctx, addr, 8, |m, a| m.write_u64(a, val)) }
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_exec_a64_op(
    ctx: *mut JitRuntimeCtx,
    op_ptr: *const A64Op,
    pc: u64,
) -> u32 {
    let env = unsafe { host_env(ctx) };
    let state = unsafe { &mut *(*ctx).state };
    // An interpreted store may evict the block containing this operation.
    let (inst, group) = unsafe { ((*op_ptr).inst, (*op_ptr).group) };
    state.pc = pc;

    let adapter = FastMemAdapter {
        mem: env.mem,
        tlb: env.tlb,
        cache: env.cache,
        dispatch: env.dispatch,
        jit: env.jit,
        smc_triggered: std::cell::Cell::new(false),
    };

    let status = match exec_a64::execute_grouped(state, &inst, group, &adapter) {
        Ok(ExecResult::Continue) => {
            if adapter.smc_triggered.get() {
                HELPER_SMC
            } else {
                HELPER_OK
            }
        }
        Ok(ExecResult::BranchTaken) => HELPER_BRANCH,
        Ok(ExecResult::Svc(imm)) => {
            unsafe { (*ctx).exit_imm = imm };
            HELPER_SVC
        }
        Ok(ExecResult::Brk(imm)) => {
            unsafe { (*ctx).exit_imm = imm as u32 };
            HELPER_BRK
        }
        Ok(ExecResult::Fault(msg)) => {
            env.last_error = Some(CpuError::Generic(msg));
            HELPER_FAULT
        }
        Err(err) => {
            env.last_error = Some(err);
            HELPER_FAULT
        }
    };
    if status != HELPER_FAULT {
        env.helper_instructions += 1;
    }
    status
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_read_sysreg(ctx: *mut JitRuntimeCtx, packed: u32) -> u64 {
    let state = unsafe { &*(*ctx).state };
    let o0 = ((packed >> 24) & 0xFF) as u8;
    let op1 = ((packed >> 16) & 0xFF) as u8;
    let crn = ((packed >> 12) & 0xF) as u8;
    let crm = ((packed >> 8) & 0xF) as u8;
    let op2 = (packed & 0xFF) as u8;
    state.read_sysreg(o0, op1, crn, crm, op2)
}

#[cfg(all(target_arch = "x86_64", any(unix, windows)))]
unsafe extern "sysv64" fn helper_write_sysreg(ctx: *mut JitRuntimeCtx, packed: u32, val: u64) {
    let state = unsafe { &mut *(*ctx).state };
    let o0 = ((packed >> 24) & 0xFF) as u8;
    let op1 = ((packed >> 16) & 0xFF) as u8;
    let crn = ((packed >> 12) & 0xF) as u8;
    let crm = ((packed >> 8) & 0xF) as u8;
    let op2 = (packed & 0xFF) as u8;
    state.write_sysreg(o0, op1, crn, crm, op2, val);
}
