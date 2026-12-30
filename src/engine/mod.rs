//! High-performance hybrid execution engine:
//! - Tier 0: direct single-instruction interpreter (`interp::step`)
//! - Tier 1: cached basic-block interpreter with SoftTLB & pre-classified ops
//! - Tier 2: native x86-64 JIT compiler with inline SoftTLB & direct block chaining

mod control;

pub use control::RunControl;

use crate::block::{BlockCache, BlockCacheStats, BlockKey, BlockOps, translate_block};
use crate::callback::{AddressSpaceId, MemoryCallbacks, SoftTlb};
use crate::error::CpuError;
use crate::interp::{ExecResult, GuestArch, exec_a32, exec_a64, step};
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
use crate::jit::abi::{
    EXIT_BRK, EXIT_CONTINUE, EXIT_FAULT, EXIT_SMC, EXIT_SVC, HostEnv, JitRuntimeCtx,
};
#[cfg(feature = "jit")]
use crate::jit::abi::{FastMemAdapter, JitDispatchTable};
use crate::jit::{JitCompiler, JitStats};
use crate::state::CpuState;

const BLOCK_CAPACITY: usize = 16 * 1024;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
static NEVER_STOP: u8 = 0;

#[cfg(not(feature = "jit"))]
struct SafeMemAdapter<'a> {
    mem: &'a dyn MemoryCallbacks,
    cache: std::cell::RefCell<&'a mut BlockCache>,
    smc_triggered: std::cell::Cell<bool>,
}

#[cfg(not(feature = "jit"))]
impl<'a> SafeMemAdapter<'a> {
    fn new(mem: &'a dyn MemoryCallbacks, cache: &'a mut BlockCache) -> Self {
        Self {
            mem,
            cache: std::cell::RefCell::new(cache),
            smc_triggered: std::cell::Cell::new(false),
        }
    }

    fn note_write(&self, addr: u64, len: usize) {
        if !self
            .cache
            .borrow_mut()
            .invalidate_range(addr, len)
            .is_empty()
        {
            self.smc_triggered.set(true);
        }
    }
}

#[cfg(not(feature = "jit"))]
impl MemoryCallbacks for SafeMemAdapter<'_> {
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> crate::error::Result<()> {
        self.mem.read_bytes(addr, buf)
    }

    fn write_bytes(&self, addr: u64, buf: &[u8]) -> crate::error::Result<()> {
        self.mem.write_bytes(addr, buf)?;
        self.note_write(addr, buf.len());
        Ok(())
    }

    fn fetch_u16(&self, addr: u64) -> crate::error::Result<u16> {
        self.mem.fetch_u16(addr)
    }

    fn fetch_u32(&self, addr: u64) -> crate::error::Result<u32> {
        self.mem.fetch_u32(addr)
    }

    fn read_u8(&self, addr: u64) -> crate::error::Result<u8> {
        self.mem.read_u8(addr)
    }

    fn read_u16(&self, addr: u64) -> crate::error::Result<u16> {
        self.mem.read_u16(addr)
    }

    fn read_u32(&self, addr: u64) -> crate::error::Result<u32> {
        self.mem.read_u32(addr)
    }

    fn read_u64(&self, addr: u64) -> crate::error::Result<u64> {
        self.mem.read_u64(addr)
    }

    fn write_u8(&self, addr: u64, val: u8) -> crate::error::Result<()> {
        self.mem.write_u8(addr, val)?;
        self.note_write(addr, 1);
        Ok(())
    }

    fn write_u16(&self, addr: u64, val: u16) -> crate::error::Result<()> {
        self.mem.write_u16(addr, val)?;
        self.note_write(addr, 2);
        Ok(())
    }

    fn write_u32(&self, addr: u64, val: u32) -> crate::error::Result<()> {
        self.mem.write_u32(addr, val)?;
        self.note_write(addr, 4);
        Ok(())
    }

    fn write_u64(&self, addr: u64, val: u64) -> crate::error::Result<()> {
        self.mem.write_u64(addr, val)?;
        self.note_write(addr, 8);
        Ok(())
    }
}

/// Configuration for [`ExecutionEngine`].
#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    /// Enable native x86-64 JIT compilation when running on a supported host.
    pub enable_jit: bool,
    /// Number of block executions before compiling a block to native code.
    /// `0` compiles immediately on first execution.
    pub jit_threshold: u32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            enable_jit: true,
            jit_threshold: 2,
        }
    }
}

/// Snapshot of runtime execution telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    pub cache: BlockCacheStats,
    pub jit: JitStats,
    pub executed_instructions: u64,
    /// Guest instructions retired by native lowering, including memory slow paths.
    pub native_instructions: u64,
    /// Interpreter fallbacks within JIT blocks, excluded from native_instructions.
    pub helper_instructions: u64,
    pub jit_entries: u64,
    pub cached_block_runs: u64,
    pub capacity_resets: u64,
}

/// Outcome of [`ExecutionEngine::run`] or [`ExecutionEngine::run_controlled`].
#[derive(Debug)]
pub enum RunExit {
    /// Reached the caller-supplied `until` address.
    ReachedUntil,
    /// Executed the requested `max_insns` budget.
    BudgetExhausted,
    /// The CPU halted or a [`RunControl`] requested interruption.
    Halted,
    /// Guest executed `SVC` / `SWI`. `state.pc` points at the trapping instruction.
    Svc { pc: u64, imm: u32 },
    /// Guest executed `BRK` / `BKPT`. `state.pc` points at the trapping instruction.
    Brk { pc: u64, imm: u16 },
    /// Architectural, decode, or memory fault at `pc`.
    Fault { pc: u64, error: CpuError },
}

/// Stateful execution engine owning the translation cache, SoftTLB, native
/// dispatch table, and x86-64 JIT compiler.
pub struct ExecutionEngine {
    #[cfg(feature = "jit")]
    config: EngineConfig,
    address_space: Option<AddressSpaceId>,
    cache: BlockCache,
    tlb: SoftTlb,
    #[cfg(feature = "jit")]
    dispatch: JitDispatchTable,
    jit: JitCompiler,
    executed_instructions: u64,
    native_instructions: u64,
    helper_instructions: u64,
    jit_entries: u64,
    cached_block_runs: u64,
    capacity_resets: u64,
}

impl ExecutionEngine {
    pub fn new(config: EngineConfig) -> Self {
        Self {
            jit: JitCompiler::new(config.enable_jit),
            #[cfg(feature = "jit")]
            config,
            address_space: None,
            cache: BlockCache::new(),
            tlb: SoftTlb::new(),
            #[cfg(feature = "jit")]
            dispatch: JitDispatchTable::new(),
            executed_instructions: 0,
            native_instructions: 0,
            helper_instructions: 0,
            jit_entries: 0,
            cached_block_runs: 0,
            capacity_resets: 0,
        }
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            cache: self.cache.stats(),
            jit: self.jit.stats(),
            executed_instructions: self.executed_instructions,
            native_instructions: self.native_instructions,
            helper_instructions: self.helper_instructions,
            jit_entries: self.jit_entries,
            cached_block_runs: self.cached_block_runs,
            capacity_resets: self.capacity_resets,
        }
    }

    /// Flush all SoftTLB entries (e.g., after page protection or hook changes).
    pub fn flush_tlb(&mut self) {
        self.tlb.flush();
    }

    /// Notify a completed external write without evicting unchanged data mappings.
    pub fn notify_write(&mut self, addr: u64, len: usize) {
        #[cfg(feature = "jit")]
        crate::jit::abi::handle_smc_after_write(
            &mut self.tlb,
            &mut self.cache,
            &mut self.dispatch,
            &mut self.jit,
            addr,
            len,
        );
        #[cfg(not(feature = "jit"))]
        {
            if !self.cache.invalidate_range(addr, len).is_empty() {
                self.tlb.invalidate_range(addr, len);
            }
        }
    }

    /// Invalidate cached blocks and SoftTLB entries overlapped by `[addr, addr + len)`.
    pub fn invalidate_range(&mut self, addr: u64, len: usize) {
        if len == 0 {
            return;
        }
        let removed = self.cache.invalidate_range(addr, len);
        #[cfg(feature = "jit")]
        for &pc in &removed {
            self.dispatch.invalidate_pc(pc);
        }
        self.jit.invalidate_pcs(&removed);
        self.tlb.invalidate_range(addr, len);
    }

    /// Clear every cached block, native dispatch slot, SoftTLB entry, and JIT code slab.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        #[cfg(feature = "jit")]
        self.dispatch.clear();
        self.tlb.flush();
        self.jit.reset();
    }

    /// Run `state` on `mem` until `until`, `max_insns` (if non-zero), a trap,
    /// halt, or fault.
    ///
    /// Returns `(exit_reason, instructions_executed_in_this_call)`.
    pub fn run(
        &mut self,
        state: &mut CpuState,
        mem: &dyn MemoryCallbacks,
        arch: GuestArch,
        until: u64,
        max_insns: usize,
    ) -> (RunExit, usize) {
        self.run_inner(state, mem, arch, until, max_insns, None)
    }

    /// Run as in [`Self::run`], polling the stop byte at native block boundaries
    /// and on resident back-edges. Timeout-controlled runs additionally return
    /// to the host after at most 4096 native instructions to re-check the deadline.
    pub fn run_controlled(
        &mut self,
        state: &mut CpuState,
        mem: &dyn MemoryCallbacks,
        arch: GuestArch,
        until: u64,
        max_insns: usize,
        control: &RunControl<'_>,
    ) -> (RunExit, usize) {
        self.run_inner(state, mem, arch, until, max_insns, Some(control))
    }

    fn run_inner(
        &mut self,
        state: &mut CpuState,
        mem: &dyn MemoryCallbacks,
        arch: GuestArch,
        until: u64,
        max_insns: usize,
        control: Option<&RunControl<'_>>,
    ) -> (RunExit, usize) {
        // Bind translation caches to the address space identity; mapping and
        // hook epoch changes flush the SoftTLB while keeping valid code cached
        // (embedders report code-range unmaps/protects via `invalidate_range`).
        let epoch = mem.memory_epoch();
        let space = mem.address_space_id();
        if space.is_none() || space != self.address_space {
            self.clear_cache();
            self.address_space = space;
        }
        self.tlb.sync_epoch(epoch);
        self.jit.set_active_until(until, &self.cache);
        let mut executed = 0usize;

        let exit = loop {
            if state.halted {
                break RunExit::Halted;
            }
            if state.pc == until {
                break RunExit::ReachedUntil;
            }
            if max_insns > 0 && executed >= max_insns {
                break RunExit::BudgetExhausted;
            }
            if control.is_some_and(RunControl::interrupted) {
                break RunExit::Halted;
            }

            let key = BlockKey::from_state(state, arch);
            let block_id = match self.get_or_translate(key, mem) {
                Ok(id) => id,
                Err(error) => {
                    break RunExit::Fault {
                        pc: state.pc,
                        error,
                    };
                }
            };

            // Determine whether the block can execute as a whole or must step
            // instruction-by-instruction (when `until` falls inside the block or
            // remaining `max_insns` is smaller than the block length).
            let (block_insns, contains_mid_until, jit_entry) = {
                // Try once per translation. Unsupported regions remain cached
                // without re-running the compiler on every interpretation.
                #[cfg(feature = "jit")]
                if self.cache.get(block_id).hits == self.config.jit_threshold
                    && self.jit.is_enabled()
                {
                    let block = self.cache.get(block_id);
                    let entry = self.jit.compile_with_cache(block, Some(&self.cache));
                    let block = self.cache.get_mut(block_id);
                    block.jit_entry = entry;
                    if let Some(entry) = block.jit_entry {
                        self.dispatch.insert(block, entry);
                    }
                }
                let block = self.cache.get_mut(block_id);
                block.hits = block.hits.saturating_add(1);
                #[cfg(feature = "jit")]
                let entry = block.jit_entry;
                #[cfg(not(feature = "jit"))]
                let entry: Option<*const u8> = None;
                (block.insn_count(), block.contains_mid_address(until), entry)
            };

            let remaining = if max_insns > 0 {
                max_insns - executed
            } else {
                usize::MAX
            };

            let (exit, ran) = match jit_entry {
                _ if contains_mid_until || remaining < block_insns => {
                    self.step_bounded(state, mem, arch, until, remaining.min(block_insns))
                }
                #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
                Some(entry) => {
                    self.dispatch.refresh(self.cache.get(block_id), entry);
                    // Limit just this native entry. The caller's budget spans polls.
                    const POLL_INSNS: usize = 4096;
                    let budget = if control.is_some_and(RunControl::has_timeout) {
                        remaining.min(POLL_INSNS)
                    } else {
                        remaining
                    };
                    let stop_flag = control.map_or(&NEVER_STOP as *const u8, RunControl::stop_ptr);
                    self.run_jit(state, mem, entry, until, budget, stop_flag)
                }
                #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
                Some(_) => unreachable!("native JIT unavailable on this host"),
                None => self.run_cached_block(state, mem, block_id),
            };
            executed += ran;
            if let Some(exit) = exit {
                break exit;
            }
        };
        self.executed_instructions += executed as u64;
        (exit, executed)
    }

    fn get_or_translate(
        &mut self,
        key: BlockKey,
        mem: &dyn MemoryCallbacks,
    ) -> crate::error::Result<u32> {
        // Only retire a generation here, with no guest code or helper on
        // the host stack. Every link and borrowed op belongs to that generation.
        let code_full = self.jit.cache_full();
        if !code_full && let Some(id) = self.cache.lookup_id(key) {
            return Ok(id);
        }
        if code_full || self.cache.stats().live_blocks >= BLOCK_CAPACITY {
            self.clear_cache();
            self.capacity_resets += 1;
        }
        let block = translate_block(key, mem)?;
        let page = block.page();
        let next_page = block.spans_next_page.then(|| block.next_page());
        let id = self.cache.insert(block);
        // Write-protect newly translated code pages in the SoftTLB so any guest
        // store to them traps to the slow path and triggers SMC invalidation.
        self.tlb.protect_code_page(page);
        if let Some(p2) = next_page {
            self.tlb.protect_code_page(p2);
        }
        Ok(id)
    }

    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    fn run_jit(
        &mut self,
        state: &mut CpuState,
        mem: &dyn MemoryCallbacks,
        entry: *const u8,
        until: u64,
        remaining_budget: usize,
        stop_flag: *const u8,
    ) -> (Option<RunExit>, usize) {
        self.jit_entries += 1;
        self.tlb.sync_epoch(mem.memory_epoch());

        let helpers = self.jit.helpers_ptr();
        let enter_fn = self.jit.enter_fn();

        let mut env = HostEnv {
            mem,
            tlb: &mut self.tlb as *mut SoftTlb,
            cache: &mut self.cache as *mut BlockCache,
            dispatch: &mut self.dispatch as *mut JitDispatchTable,
            jit: &mut self.jit as *mut JitCompiler,
            last_error: None,
            helper_instructions: 0,
        };

        let mut ctx = JitRuntimeCtx {
            state: state as *mut CpuState,
            tlb: self.tlb.as_mut_ptr(),
            dispatch: self.dispatch.as_mut_ptr(),
            helpers,
            host_env: (&mut env as *mut HostEnv<'_>).cast::<()>(),
            until_pc: until,
            budget: remaining_budget as u64,
            executed_insns: 0,
            exit_kind: EXIT_CONTINUE,
            exit_imm: 0,
            scratch_val: 0,
            stop_flag,
        };

        unsafe {
            enter_fn(&mut ctx as *mut JitRuntimeCtx, entry);
        }

        let ran = ctx.executed_insns as usize;
        self.native_instructions += ctx.executed_insns - env.helper_instructions;
        self.helper_instructions += env.helper_instructions;
        let exit = match ctx.exit_kind {
            EXIT_CONTINUE | EXIT_SMC => None,
            EXIT_SVC => Some(RunExit::Svc {
                pc: state.pc,
                imm: ctx.exit_imm,
            }),
            EXIT_BRK => Some(RunExit::Brk {
                pc: state.pc,
                imm: ctx.exit_imm as u16,
            }),
            EXIT_FAULT => Some(RunExit::Fault {
                pc: state.pc,
                error: env
                    .last_error
                    .expect("faulting helper must report its guest error"),
            }),
            kind => unreachable!("unexpected native exit kind {kind}"),
        };
        (exit, ran)
    }

    fn run_cached_block(
        &mut self,
        state: &mut CpuState,
        mem: &dyn MemoryCallbacks,
        block_id: u32,
    ) -> (Option<RunExit>, usize) {
        self.cached_block_runs += 1;
        self.tlb.sync_epoch(mem.memory_epoch());

        let (start_pc, ops) = {
            let block = self.cache.get(block_id);
            (block.key.pc, block.ops.clone())
        };

        #[cfg(feature = "jit")]
        let adapter = FastMemAdapter::new(
            mem,
            &mut self.tlb,
            &mut self.cache,
            &mut self.dispatch,
            &mut self.jit,
        );
        #[cfg(not(feature = "jit"))]
        let adapter = SafeMemAdapter::new(mem, &mut self.cache);
        let mut ran = 0usize;

        match ops {
            BlockOps::A64(ops) => {
                for op in ops.iter() {
                    let pc = start_pc.wrapping_add(op.offset as u64);
                    state.pc = pc;
                    match exec_a64::execute_grouped(state, &op.inst, op.group, &adapter) {
                        Ok(ExecResult::Continue) => {
                            ran += 1;
                            if state.pc == pc {
                                state.pc = pc.wrapping_add(4);
                            }
                            if adapter.smc_triggered.get() {
                                return (None, ran);
                            }
                        }
                        Ok(ExecResult::BranchTaken) => {
                            ran += 1;
                            return (None, ran);
                        }
                        Ok(ExecResult::Svc(imm)) => {
                            ran += 1;
                            return (Some(RunExit::Svc { pc, imm }), ran);
                        }
                        Ok(ExecResult::Brk(imm)) => {
                            ran += 1;
                            return (Some(RunExit::Brk { pc, imm }), ran);
                        }
                        Ok(ExecResult::Fault(msg)) => {
                            return (
                                Some(RunExit::Fault {
                                    pc,
                                    error: CpuError::Generic(msg),
                                }),
                                ran,
                            );
                        }
                        Err(error) => {
                            return (Some(RunExit::Fault { pc, error }), ran);
                        }
                    }
                }
            }
            BlockOps::A32(ops) => {
                for op in ops.iter() {
                    let pc = start_pc.wrapping_add(op.offset as u64);
                    state.pc = pc;
                    let execute = !op.in_it || state.eval_cond(state.current_it_condition());
                    let step_res = if execute {
                        exec_a32::execute_normalized_a32(
                            state, op.cond, &op.inst, op.group, &adapter, pc,
                        )
                    } else {
                        Ok(ExecResult::Continue)
                    };
                    if op.in_it && step_res.is_ok() {
                        state.advance_it_state();
                    }
                    match step_res {
                        Ok(ExecResult::Continue) => {
                            ran += 1;
                            if state.pc == pc {
                                state.pc = pc.wrapping_add(op.size as u64);
                            }
                            if adapter.smc_triggered.get() {
                                return (None, ran);
                            }
                        }
                        Ok(ExecResult::BranchTaken) => {
                            ran += 1;
                            return (None, ran);
                        }
                        Ok(ExecResult::Svc(imm)) => {
                            ran += 1;
                            return (Some(RunExit::Svc { pc, imm }), ran);
                        }
                        Ok(ExecResult::Brk(imm)) => {
                            ran += 1;
                            return (Some(RunExit::Brk { pc, imm }), ran);
                        }
                        Ok(ExecResult::Fault(msg)) => {
                            return (
                                Some(RunExit::Fault {
                                    pc,
                                    error: CpuError::Generic(msg),
                                }),
                                ran,
                            );
                        }
                        Err(error) => {
                            return (Some(RunExit::Fault { pc, error }), ran);
                        }
                    }
                }
            }
        }

        (None, ran)
    }

    /// Execute up to `limit` instructions one-by-one when `until` or `max_insns`
    /// cuts across the middle of a block.
    fn step_bounded(
        &mut self,
        state: &mut CpuState,
        mem: &dyn MemoryCallbacks,
        arch: GuestArch,
        until: u64,
        limit: usize,
    ) -> (Option<RunExit>, usize) {
        #[cfg(feature = "jit")]
        let adapter = FastMemAdapter::new(
            mem,
            &mut self.tlb,
            &mut self.cache,
            &mut self.dispatch,
            &mut self.jit,
        );
        #[cfg(not(feature = "jit"))]
        let adapter = SafeMemAdapter::new(mem, &mut self.cache);
        let mut ran = 0usize;

        while ran < limit {
            if state.halted {
                return (Some(RunExit::Halted), ran);
            }
            if state.pc == until {
                return (Some(RunExit::ReachedUntil), ran);
            }
            let pc = state.pc;
            match step(state, &adapter, arch) {
                Ok(outcome) => {
                    ran += 1;
                    match outcome.result {
                        ExecResult::Continue | ExecResult::BranchTaken => {
                            if adapter.smc_triggered.get() {
                                return (None, ran);
                            }
                        }
                        ExecResult::Svc(imm) => {
                            return (
                                Some(RunExit::Svc {
                                    pc: outcome.pc,
                                    imm,
                                }),
                                ran,
                            );
                        }
                        ExecResult::Brk(imm) => {
                            return (
                                Some(RunExit::Brk {
                                    pc: outcome.pc,
                                    imm,
                                }),
                                ran,
                            );
                        }
                        ExecResult::Fault(msg) => {
                            return (
                                Some(RunExit::Fault {
                                    pc: outcome.pc,
                                    error: CpuError::Generic(msg),
                                }),
                                ran,
                            );
                        }
                    }
                }
                Err(error) => {
                    return (Some(RunExit::Fault { pc, error }), ran);
                }
            }
        }

        (None, ran)
    }
}

impl Default for ExecutionEngine {
    fn default() -> Self {
        Self::new(EngineConfig::default())
    }
}

#[cfg(test)]
mod tests {
    mod a32;
    mod arithmetic;
    mod carry;
    mod control;
    mod dispatch;
    mod dsp;
    mod fp;
    mod logical;
    mod regions;
    mod simd_a64;
    mod transfers;

    use super::*;
    #[cfg(feature = "jit")]
    use crate::callback::FAST_PERM_EXEC;
    use crate::callback::{FAST_PERM_READ, FAST_PERM_WRITE, PAGE_SIZE};
    use crate::interp;
    use std::cell::RefCell;

    /// Multi-page contiguous test memory supporting `translate_fast_page` so
    /// tests exercise the real inline SoftTLB + JIT fast path.
    struct FastTestMemory {
        base: u64,
        data: RefCell<Vec<u8>>,
        #[cfg(feature = "jit")]
        fast_pages: bool,
        space: Option<AddressSpaceId>,
        epoch: std::cell::Cell<u64>,
    }

    impl FastTestMemory {
        fn new(base: u64, pages: usize, fast_pages: bool) -> Self {
            #[cfg(not(feature = "jit"))]
            let _ = fast_pages;
            Self {
                base,
                data: RefCell::new(vec![0u8; pages * PAGE_SIZE as usize]),
                #[cfg(feature = "jit")]
                fast_pages,
                space: None,
                epoch: std::cell::Cell::new(1),
            }
        }

        fn write_words(&self, addr: u64, words: &[u32]) {
            let offset = (addr - self.base) as usize;
            let mut data = self.data.borrow_mut();
            for (i, w) in words.iter().enumerate() {
                data[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }

        fn write_raw(&self, addr: u64, bytes: &[u8]) {
            let offset = (addr - self.base) as usize;
            self.data.borrow_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
        }

        fn snapshot(&self) -> Vec<u8> {
            self.data.borrow().clone()
        }

        fn checked_offset(&self, addr: u64, len: usize) -> crate::error::Result<usize> {
            let offset = addr
                .checked_sub(self.base)
                .ok_or_else(|| CpuError::MemoryFault {
                    addr,
                    msg: "below test mapping".to_string(),
                })? as usize;
            if offset + len > self.data.borrow().len() {
                return Err(CpuError::MemoryFault {
                    addr,
                    msg: "outside test mapping".to_string(),
                });
            }
            Ok(offset)
        }
    }

    impl MemoryCallbacks for FastTestMemory {
        fn address_space_id(&self) -> Option<AddressSpaceId> {
            self.space
        }

        fn memory_epoch(&self) -> u64 {
            self.epoch.get()
        }

        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> crate::error::Result<()> {
            let off = self.checked_offset(addr, buf.len())?;
            buf.copy_from_slice(&self.data.borrow()[off..off + buf.len()]);
            Ok(())
        }

        fn write_bytes(&self, addr: u64, buf: &[u8]) -> crate::error::Result<()> {
            let off = self.checked_offset(addr, buf.len())?;
            self.data.borrow_mut()[off..off + buf.len()].copy_from_slice(buf);
            Ok(())
        }

        fn translate_fast_page(&self, page_addr: u64) -> Option<(*mut u8, u8)> {
            #[cfg(feature = "jit")]
            {
                if !self.fast_pages {
                    return None;
                }
                let off = self.checked_offset(page_addr, PAGE_SIZE as usize).ok()?;
                let mut data = self.data.borrow_mut();
                let ptr = unsafe { data.as_mut_ptr().add(off) };
                Some((ptr, FAST_PERM_READ | FAST_PERM_WRITE | FAST_PERM_EXEC))
            }
            #[cfg(not(feature = "jit"))]
            {
                let _ = page_addr;
                None
            }
        }
    }

    #[test]
    fn memory_replacement_at_same_address_discards_code_and_fast_pages() {
        let base = 0x1_0000;
        let data = base + PAGE_SIZE;
        for enable_jit in [false, true] {
            let mut engine = ExecutionEngine::new(EngineConfig {
                enable_jit,
                jit_threshold: 0,
            });
            let mut mem = FastTestMemory::new(base, 2, true);
            let mut run = |mem: &FastTestMemory| {
                let mut state = CpuState {
                    pc: base,
                    ..Default::default()
                };
                state.regs[1] = data;
                let (exit, ran) = engine.run(&mut state, mem, GuestArch::AArch64, u64::MAX, 3);
                assert!(matches!(exit, RunExit::Svc { .. }), "{exit:?}");
                assert_eq!(ran, 3);
                (state.regs[0], state.regs[2])
            };

            // mov x0, #1; ldr x2, [x1]; svc #0
            mem.write_words(base, &[0xD280_0020, 0xF940_0022, 0xD400_0001]);
            mem.write_u64(data, 11).unwrap();
            assert_eq!(run(&mem), (1, 11));

            // Keep the old backing allocation live so a stale TLB hit is deterministic.
            let old = std::mem::replace(&mut mem, FastTestMemory::new(base, 2, true));
            mem.write_words(base, &[0xD280_0040, 0xF940_0022, 0xD400_0001]);
            mem.write_u64(data, 22).unwrap();
            assert_eq!(run(&mem), (2, 22));
            drop(old);
        }
    }

    #[test]
    fn cross_page_invalidation_unlinks_both_pages_before_block_id_reuse() {
        let base = 0x1_0000;
        let mem = FastTestMemory::new(base, 3, false);
        let pc = base + PAGE_SIZE - 2;
        mem.write_raw(pc, &[0xdf, 0xe8, 0x00, 0xf0]); // tbb [pc, r0]
        let key = BlockKey {
            pc,
            arch: GuestArch::AArch32,
            thumb_mode: true,
            itstate: 0,
        };
        let other = BlockKey {
            pc: base + 2 * PAGE_SIZE,
            ..key
        };
        mem.write_raw(other.pc, &[0x00, 0xbe]); // bkpt #0
        for (first, second) in [(base, base + PAGE_SIZE), (base + PAGE_SIZE, base)] {
            let mut cache = BlockCache::new();
            let id = cache.insert(translate_block(key, &mem).unwrap());
            assert_eq!(cache.stats().tracked_code_pages, 2);
            assert_eq!(cache.invalidate_page(first), [pc]);
            assert_eq!(cache.insert(translate_block(other, &mem).unwrap()), id);
            assert!(cache.invalidate_page(second).is_empty());
            assert_eq!(cache.lookup_id(other), Some(id));
            assert_eq!(cache.stats().tracked_code_pages, 1);
            assert_eq!(cache.invalidate_range(other.pc, usize::MAX), [other.pc]);
            assert_eq!(cache.stats().tracked_code_pages, 0);
        }
    }

    fn assert_cpu_eq(lhs: &CpuState, rhs: &CpuState, label: &str) {
        assert_eq!(lhs.regs, rhs.regs, "{label}: GPR mismatch");
        assert_eq!(lhs.sp, rhs.sp, "{label}: SP mismatch");
        assert_eq!(lhs.pc, rhs.pc, "{label}: PC mismatch");
        assert_eq!(lhs.nzcv, rhs.nzcv, "{label}: NZCV mismatch");
        assert_eq!(lhs.tpidr_el0, rhs.tpidr_el0, "{label}: TPIDR_EL0 mismatch");
    }

    fn run_differential(
        code: &[u32],
        init_state: &CpuState,
        init_data: &[(u64, &[u8])],
        until: u64,
    ) -> (CpuState, EngineStats) {
        let base = 0x1_0000;
        let setup_mem = |fast: bool| {
            let mem = FastTestMemory::new(base, 4, fast);
            mem.write_words(base, code);
            for (addr, bytes) in init_data {
                mem.write_raw(*addr, bytes);
            }
            mem
        };

        // Reference Tier-0 interpreter
        let mem_ref = setup_mem(false);
        let mut st_ref = init_state.clone();
        let ref_res = interp::run(&mut st_ref, &mem_ref, GuestArch::AArch64, base, until);
        assert_eq!(ref_res, ExecResult::Continue, "reference interp failed");

        // Tier-1 cached block interpreter (JIT disabled)
        let mem_t1 = setup_mem(true);
        let mut st_t1 = init_state.clone();
        st_t1.pc = base;
        let mut eng_t1 = ExecutionEngine::new(EngineConfig {
            enable_jit: false,
            jit_threshold: 0,
        });
        let (exit_t1, _) = eng_t1.run(&mut st_t1, &mem_t1, GuestArch::AArch64, until, 0);
        assert!(
            matches!(exit_t1, RunExit::ReachedUntil),
            "t1 exit: {exit_t1:?}"
        );
        assert_cpu_eq(&st_t1, &st_ref, "tier1 vs ref");
        assert_eq!(mem_t1.snapshot(), mem_ref.snapshot(), "tier1 mem vs ref");

        // Tier-2 native x86-64 JIT (compile immediately on first hit)
        let mem_t2 = setup_mem(true);
        let mut st_t2 = init_state.clone();
        st_t2.pc = base;
        let mut eng_t2 = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        let (exit_t2, _) = eng_t2.run(&mut st_t2, &mem_t2, GuestArch::AArch64, until, 0);
        assert!(
            matches!(exit_t2, RunExit::ReachedUntil),
            "t2 exit: {exit_t2:?}"
        );
        assert_cpu_eq(&st_t2, &st_ref, "tier2 JIT vs ref");
        assert_eq!(mem_t2.snapshot(), mem_ref.snapshot(), "tier2 mem vs ref");

        (st_t2, eng_t2.stats())
    }

    #[test]
    fn jit_matches_interpreter_on_alu_flags_shifts_bitfields_and_mul_div() {
        let base = 0x1_0000u64;
        let code: Vec<u32> = vec![
            0xD282_4680, // movz x0, #0x1234
            0xF2BA_BCF0, // movk x16, #0xD5E7, lsl #16 -> x16
            0xF2B5_79A0, // movk x0, #0xABCD, lsl #16 -> x0 = 0xABCD1234
            0x9280_0001, // movn x1, #0 -> x1 = !0
            0xB100_0422, // adds x2, x1, #1 -> x2 = 0, Z=1, C=1, N=0, V=0
            0x9A80_0023, // csel x3, x1, x0, eq -> x3 = x1 (!0)
            0x9A80_1424, // csinc x4, x1, x0, ne -> x4 = x0 + 1
            0x9A80_0025, // csel x5, x1, x0, eq
            0xEB04_0066, // subs x6, x3, x4 (sets flags)
            0x9B04_08C7, // madd x7, x6, x4, x2
            0x9B04_88C8, // msub x8, x6, x4, x2
            0x9B44_7CC9, // smulh x9, x6, x4
            0x9BC4_7CCA, // umulh x10, x6, x4
            0x9AC0_0C4B, // sdiv x11, x2, x0 (0 / x0 = 0)
            0x9AC2_080C, // udiv x12, x0, x2 (div by zero -> 0)
            0x9AC4_0C0D, // sdiv x13, x0, x4
            0xDAC0_0C0E, // rev x14, x0 (rev64)
            0x5AC0_100F, // clz w15, w0
            0xDAC0_1011, // clz x17, x0
            0x9AC0_2092, // lslv x18, x4, x0
            0x9AC0_2493, // lsrv x19, x4, x0
            0x9AC0_28D4, // asrv x20, x6, x0
            0x9AC0_2C15, // rorv x21, x0, x0
            0xD344_3C16, // ubfx x22, x0, #4, #12 (ubfm x22, x0, #4, #15)
            0x9344_3C17, // sbfx x23, x0, #4, #12 (sbfm x23, x0, #4, #15)
            0x93C0_20D8, // extr x24, x6, x0, #8
            0x1000_0099, // adr x25, +16
            0x9000_003A, // adrp x26, +0x1000
            0xD53B_D05B, // mrs x27, tpidr_el0
            0xFA40_0805, // ccmp x0, #0, #5, eq (cond depends on previous subs)
            0x8B20_C01C, // add x28, x0, w0, sxtw #0
            0xD503_201F, // nop
        ];
        let until = base + (code.len() as u64) * 4;
        let init = CpuState {
            sp: base + 0x2800,
            tpidr_el0: 0x7000_DEAD_BEEF,
            ..Default::default()
        };

        let (_final_state, stats) = run_differential(&code, &init, &[], until);
        if stats.jit.native_enabled {
            assert!(stats.jit.compiled_blocks >= 1);
            assert!(stats.jit_entries >= 1);
        }
    }

    #[test]
    fn jit_sdiv_handles_i64_min_div_minus_one_without_trapping() {
        let base = 0x1_0000u64;
        let code = [
            0x9AC1_0C02, // sdiv x2, x0, x1
            0xD503_201F, // nop
        ];
        let mut init = CpuState::default();
        init.regs[0] = i64::MIN as u64;
        init.regs[1] = (-1i64) as u64;

        let (state, _) = run_differential(&code, &init, &[], base + 8);
        assert_eq!(state.regs[2], i64::MIN as u64);
    }

    #[test]
    fn jit_load_store_parity_including_cross_page_and_pairs() {
        let base = 0x1_0000u64;
        // Data area straddles page boundary 0x1_2000 (0x1_1FFC .. 0x1_2004).
        let cross_addr = base + 0x1FFC;
        let stack_addr = base + 0x2800;

        let code = [
            0xF900_0020, // str x0, [x1]        (cross-page 8-byte store -> slow path)
            0xF940_0022, // ldr x2, [x1]        (cross-page 8-byte load -> slow path)
            0x3900_0420, // strb w0, [x1, #1]
            0x3980_0423, // ldrsb x3, [x1, #1]
            0x7900_0420, // strh w0, [x1, #2]
            0x7980_0424, // ldrsh x4, [x1, #2]
            0xB900_0420, // str w0, [x1, #4]    (on page 0x1_2000 -> fast TLB)
            0xB980_0425, // ldrsw x5, [x1, #4]
            0xA9BF_0BE0, // stp x0, x2, [sp, #-16]!
            0xA8C1_1FE6, // ldp x6, x7, [sp], #16
            0xF800_8540, // str x0, [x10], #8
            0xF85F_8D4B, // ldr x11, [x10, #-8]!
            0xF81F_03E0, // stur x0, [sp, #-16]
            0xF85F_03E9, // ldur x9, [sp, #-16]
            0xD503_201F, // nop
        ];

        let until = base + (code.len() as u64) * 4;
        let mut init = CpuState {
            sp: stack_addr,
            ..Default::default()
        };
        init.regs[0] = 0x89AB_CDEF_0123_80F5;
        init.regs[1] = cross_addr;
        init.regs[10] = stack_addr + 0x40;

        let (state, _) = run_differential(&code, &init, &[], until);
        assert_eq!(state.regs[2], init.regs[0]);
        assert_eq!(state.regs[6], init.regs[0]);
        assert_eq!(state.regs[7], init.regs[0]);
        assert_eq!(state.regs[9], init.regs[0]);
        assert_eq!(state.regs[11], init.regs[0]);
        assert_eq!(state.sp, stack_addr);
    }

    #[test]
    fn jit_invalidates_code_page_on_self_modifying_store() {
        let base = 0x1_0000u64;
        let mem = FastTestMemory::new(base, 2, true);
        // Function at `base`:
        //   0x00: movz x0, #1          (0xD280_0020)  <- overwritten to `movz x0, #99` (0xD280_0C60)
        //   0x04: cbz  x1, +16 (done)  (0xB400_0081)
        //   0x08: str  w2, [x3]        (0xB900_0062)  <- SMC store into `base + 0`!
        //   0x0C: sub  x1, x1, #1      (0xD100_0421)
        //   0x10: b    -16 (base)      (0x17FF_FFFC)
        //   0x14: nop                  (0xD503_201F)
        let code = [
            0xD280_0020u32,
            0xB400_0081,
            0xB900_0062,
            0xD100_0421,
            0x17FF_FFFC,
            0xD503_201F,
        ];
        mem.write_words(base, &code);

        let mut state = CpuState {
            pc: base,
            ..Default::default()
        };
        state.regs[1] = 2; // Run twice before patching, then patch, then loop back
        state.regs[2] = 0xD280_0C60; // movz x0, #99
        state.regs[3] = base;

        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        let (exit, _) = engine.run(&mut state, &mem, GuestArch::AArch64, base + 0x14, 0);
        assert!(matches!(exit, RunExit::ReachedUntil));
        assert_eq!(state.regs[0], 99);
        assert!(engine.stats().cache.invalidations >= 1);
    }

    #[test]
    fn jit_respects_mid_block_until_and_exact_budget() {
        let base = 0x1_0000u64;
        let mem = FastTestMemory::new(base, 2, true);
        let code = [
            0x9100_0400u32, // add x0, x0, #1
            0x9100_0400,    // add x0, x0, #1
            0x9100_0400,    // add x0, x0, #1
            0x9100_0400,    // add x0, x0, #1
            0x17FF_FFFC,    // b -16
        ];
        mem.write_words(base, &code);

        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });

        // Warm up & compile block via exact budget of 13 instructions (2 full loops + 3 adds).
        let mut st = CpuState {
            pc: base,
            ..Default::default()
        };
        let (exit, ran) = engine.run(&mut st, &mem, GuestArch::AArch64, u64::MAX, 13);
        assert!(matches!(exit, RunExit::BudgetExhausted));
        assert_eq!(ran, 13);
        assert_eq!(st.regs[0], 11); // 4 + 4 + 3
        assert_eq!(st.pc, base + 12);

        // Now run from `base` with `until` inside the already-compiled block (`base + 8`).
        st.pc = base;
        st.regs[0] = 0;
        let (exit, ran) = engine.run(&mut st, &mem, GuestArch::AArch64, base + 8, 0);
        assert!(matches!(exit, RunExit::ReachedUntil));
        assert_eq!(ran, 2);
        assert_eq!(st.regs[0], 2);
        assert_eq!(st.pc, base + 8);
    }

    #[test]
    fn capacity_reset_rebuilds_entries_before_revisiting_old_code() {
        let base = 0x1_0000;
        let mem = FastTestMemory::new(
            base,
            (BLOCK_CAPACITY * 4 + 4).div_ceil(PAGE_SIZE as usize),
            false,
        );
        // Each B +4 terminates one block. The first block in the next
        // generation branches back to the address of the original entry.
        mem.write_words(base, &vec![0x1400_0001; BLOCK_CAPACITY]);
        let back = 0x1400_0000 | ((-(BLOCK_CAPACITY as i32)) as u32 & 0x03ff_ffff);
        mem.write_words(base + BLOCK_CAPACITY as u64 * 4, &[back]);
        let mut state = CpuState {
            pc: base,
            ..Default::default()
        };
        let mut engine = ExecutionEngine::new(EngineConfig {
            enable_jit: true,
            jit_threshold: 0,
        });
        let (exit, ran) = engine.run(
            &mut state,
            &mem,
            GuestArch::AArch64,
            u64::MAX,
            BLOCK_CAPACITY + 2,
        );
        assert!(matches!(exit, RunExit::BudgetExhausted));
        assert_eq!((ran, state.pc), (BLOCK_CAPACITY + 2, base + 4));
        let stats = engine.stats();
        assert!(stats.capacity_resets >= 1);
        assert!(stats.cache.live_blocks < BLOCK_CAPACITY);
        assert!(stats.jit.reserved_bytes <= 32 * 1024 * 1024);
    }

    #[test]
    fn jit_hot_loop_compiles_and_chains_natively() {
        let base = 0x1_0000u64;
        let mem = FastTestMemory::new(base, 2, true);
        // Loop:
        //   0x00: add  x0, x0, x1       (0x8B01_0000)
        //   0x04: subs x1, x1, #1       (0xF100_0421)
        //   0x08: b.ne -8               (0x54FF_FFC1)
        //   0x0C: nop                   (0xD503_201F)
        let code = [0x8B01_0000u32, 0xF100_0421, 0x54FF_FFC1, 0xD503_201F];
        mem.write_words(base, &code);

        let n = 100_000u64;
        let mut state = CpuState {
            pc: base,
            ..Default::default()
        };
        state.regs[0] = 0;
        state.regs[1] = n;

        let mut engine = ExecutionEngine::new(EngineConfig::default());
        let (exit, ran) = engine.run(&mut state, &mem, GuestArch::AArch64, base + 0x0C, 0);
        assert!(matches!(exit, RunExit::ReachedUntil));
        assert_eq!(ran, (n * 3) as usize);
        assert_eq!(state.regs[0], n * (n + 1) / 2);
        assert_eq!(state.regs[1], 0);

        let stats = engine.stats();
        if stats.jit.native_enabled {
            assert_eq!(stats.jit.compiled_blocks, 1);
            // Inline native block chaining should complete all remaining iterations
            // in a single JIT entry!
            assert_eq!(stats.jit_entries, 1);
        }
    }

    #[test]
    fn engine_executes_a32_tbb_table_branch_and_cached_loop() {
        let base = 0x2_0000u64;
        let mem = FastTestMemory::new(base, 2, true);
        // Thumb-2 TBB [pc, r0] at base:
        //   0x00: e8 df f0 00 -> hw1=0xE8DF, hw2=0xF000 (TBB [pc, r0])
        //   0x04: table bytes: [2, 3, 4, 5] -> index 1 => offset = 3*2 = 6 => target = 0x04 + 6 = 0x0A
        //   0x0A: movs r1, #77 (0x214D)
        //   0x0C: nop          (0xBF00)
        let mut bytes = vec![0u8; 16];
        bytes[0..2].copy_from_slice(&0xE8DFu16.to_le_bytes());
        bytes[2..4].copy_from_slice(&0xF000u16.to_le_bytes());
        bytes[4..8].copy_from_slice(&[2, 3, 4, 5]);
        bytes[10..12].copy_from_slice(&0x214Du16.to_le_bytes());
        bytes[12..14].copy_from_slice(&0xBF00u16.to_le_bytes());
        mem.write_raw(base, &bytes);

        let mut state = CpuState {
            thumb_mode: true,
            pc: base,
            ..Default::default()
        };
        state.regs[0] = 1;

        let mut engine = ExecutionEngine::default();
        let (exit, _) = engine.run(&mut state, &mem, GuestArch::AArch32, base + 12, 0);
        assert!(matches!(exit, RunExit::ReachedUntil));
        assert_eq!(state.regs[1], 77);
    }
}
