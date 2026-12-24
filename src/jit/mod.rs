//! Native x86-64 JIT compiler for DroidEmuCpu (with clean portable fallback on non-x86_64).

#[cfg(feature = "jit")]
pub mod abi;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod arm32;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
pub mod code_buffer;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod dispatch;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod flags;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod linear;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod link;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod lower_a32;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
pub mod lower_a64;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod memory;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
mod tlb;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
pub mod x64_asm;

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
use crate::block::BlockOps;
use crate::block::{BlockCache, DecodedBlock};

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
use abi::{JitHelpers, JitRuntimeCtx, offsets};
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
use code_buffer::CodeBuffer;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
use link::LinkTable;
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
use x64_asm::{Assembler, Reg};

/// Diagnostics for native JIT compilation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitStats {
    pub compiled_blocks: u64,
    pub emitted_bytes: usize,
    /// Backing storage counted once even when mapped through two aliases.
    pub reserved_bytes: usize,
    pub native_enabled: bool,
}

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
type EnterJitFn = unsafe extern "sysv64" fn(*mut JitRuntimeCtx, *const u8);

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
struct SharedTrampolines {
    enter: EnterJitFn,
    exit: *const u8,
    dispatch_a64: *const u8,
    dispatch_a64_committed: *const u8,
    dispatch_a32: *const u8,
}

/// Owns the executable code arena, shared entry/exit trampolines, and helper table.
pub struct JitCompiler {
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    buffer: CodeBuffer,
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    enter_trampoline: Option<EnterJitFn>,
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    helpers: Box<JitHelpers>,
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    links: LinkTable,
    compiled_blocks: u64,
    enabled: bool,
}

#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
unsafe impl Send for JitCompiler {}
#[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
unsafe impl Sync for JitCompiler {}

impl JitCompiler {
    pub fn new(enabled: bool) -> Self {
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        {
            let mut buffer = CodeBuffer::new();
            let trampolines = enabled
                .then(|| Self::emit_trampolines(&mut buffer))
                .flatten();
            let (enter_trampoline, helpers) = match trampolines {
                Some(t) => (
                    Some(t.enter),
                    JitHelpers::new(
                        t.exit,
                        t.dispatch_a64,
                        t.dispatch_a64_committed,
                        t.dispatch_a32,
                    ),
                ),
                None => (
                    None,
                    JitHelpers::new(
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                    ),
                ),
            };
            let native_ready = enter_trampoline.is_some();
            Self {
                buffer,
                enter_trampoline,
                helpers: Box::new(helpers),
                links: LinkTable::new(),
                compiled_blocks: 0,
                enabled: enabled && native_ready,
            }
        }
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        {
            let _ = enabled;
            Self {
                compiled_blocks: 0,
                enabled: false,
            }
        }
    }

    #[inline(always)]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn cache_full(&self) -> bool {
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        {
            self.buffer.is_full()
        }
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        {
            false
        }
    }

    pub fn stats(&self) -> JitStats {
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        let (emitted_bytes, reserved_bytes) =
            (self.buffer.emitted_bytes(), self.buffer.reserved_bytes());
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        let (emitted_bytes, reserved_bytes) = (0, 0);

        JitStats {
            compiled_blocks: self.compiled_blocks,
            emitted_bytes,
            reserved_bytes,
            native_enabled: self.enabled,
        }
    }

    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    #[inline(always)]
    pub fn helpers_ptr(&self) -> *const JitHelpers {
        &*self.helpers as *const JitHelpers
    }

    /// Compile `block` into executable host machine code if supported.
    pub fn compile_block(&mut self, block: &DecodedBlock) -> Option<*const u8> {
        self.compile_with_cache(block, None)
    }

    pub(crate) fn compile_with_cache(
        &mut self,
        block: &DecodedBlock,
        cache: Option<&BlockCache>,
    ) -> Option<*const u8> {
        if !self.enabled {
            return None;
        }
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        {
            if let Some((mut code, needs_precise_entry)) = linear::compile(block, cache) {
                if needs_precise_entry {
                    code.extend(Self::lower_precise(block)?);
                }
                let entry = self.buffer.emit(&code)?;
                self.compiled_blocks += 1;
                return Some(entry);
            }
            match &block.ops {
                BlockOps::A64(ops) => {
                    let compiled = lower_a64::compile_a64_block_linked(block, ops);
                    let alloc = self.buffer.emit_patchable(&compiled.code)?;
                    self.links
                        .register_a64(block.key.pc, block.byte_len, alloc, &compiled);
                    self.compiled_blocks += 1;
                    Some(unsafe { alloc.rx.add(compiled.entry_offset) })
                }
                BlockOps::A32(ops) => {
                    let code = lower_a32::compile(block, ops)?;
                    let entry = self.buffer.emit(&code)?;
                    self.compiled_blocks += 1;
                    Some(entry)
                }
            }
        }
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        {
            let _ = (block, cache);
            None
        }
    }

    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    fn lower_precise(block: &DecodedBlock) -> Option<Vec<u8>> {
        match &block.ops {
            BlockOps::A64(ops) => Some(lower_a64::compile_a64_block(block, ops)),
            BlockOps::A32(ops) => lower_a32::compile(block, ops),
        }
    }

    /// Guard direct links against `until` before entering JIT code.
    pub(crate) fn set_active_until(&mut self, until: u64, cache: &BlockCache) {
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        {
            self.links.set_active_until(until, cache);
        }
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        {
            let _ = (until, cache);
        }
    }

    /// Unlink direct block links referencing invalidated guest PCs.
    pub(crate) fn invalidate_pcs(&mut self, pcs: &[u64]) {
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        {
            self.links.invalidate_pcs(pcs);
        }
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        {
            let _ = pcs;
        }
    }

    /// Return the shared entry trampoline function pointer without holding a borrow on `self`.
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    #[inline(always)]
    pub(crate) fn enter_fn(&self) -> EnterJitFn {
        self.enter_trampoline
            .expect("JitCompiler::enter_fn called while JIT is disabled")
    }

    /// Enter compiled JIT code at `entry` with `ctx`.
    ///
    /// # Safety
    ///
    /// `ctx` must point to a valid, exclusively borrowed `JitRuntimeCtx` whose
    /// `state` and `host_env` pointers remain live for the duration of the
    /// native execution, and `entry` must be a live code pointer emitted by
    /// this compiler's `CodeBuffer`.
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    #[inline(always)]
    pub unsafe fn enter(&self, ctx: *mut JitRuntimeCtx, entry: *const u8) {
        let enter_fn = self.enter_fn();
        unsafe { enter_fn(ctx, entry) };
    }

    /// Reset all compiled blocks while re-emitting the shared trampolines.
    pub fn reset(&mut self) {
        #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
        {
            self.links.clear();
            self.buffer.reset();
            self.compiled_blocks = 0;
            if self.enabled {
                if let Some(t) = Self::emit_trampolines(&mut self.buffer) {
                    self.enter_trampoline = Some(t.enter);
                    self.helpers.exit_trampoline = t.exit;
                    self.helpers.dispatch_a64 = t.dispatch_a64;
                    self.helpers.dispatch_a64_committed = t.dispatch_a64_committed;
                    self.helpers.dispatch_a32 = t.dispatch_a32;
                } else {
                    self.enter_trampoline = None;
                    self.helpers.exit_trampoline = std::ptr::null();
                    self.helpers.dispatch_a64 = std::ptr::null();
                    self.helpers.dispatch_a64_committed = std::ptr::null();
                    self.helpers.dispatch_a32 = std::ptr::null();
                    self.enabled = false;
                }
            }
        }
        #[cfg(not(all(feature = "jit", target_arch = "x86_64", any(unix, windows))))]
        {
            self.compiled_blocks = 0;
        }
    }

    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    fn emit_trampolines(buffer: &mut CodeBuffer) -> Option<SharedTrampolines> {
        // Shared entry trampoline: extern "sysv64" fn(ctx: RDI, entry: RSI)
        // Pushes 6 callee-saved registers (48 bytes) + return addr (8 bytes) = 56 bytes.
        // Subtracts 24 bytes so RSP is 16-byte aligned and provides two 64-bit spill slots
        // at [RSP + 0] and [RSP + 8].
        let mut enter = Assembler::with_capacity(64);
        enter.push(Reg::Rbx);
        enter.push(Reg::Rbp);
        enter.push(Reg::R12);
        enter.push(Reg::R13);
        enter.push(Reg::R14);
        enter.push(Reg::R15);
        enter.sub_ri32(Reg::Rsp, 24);
        enter.mov_rr(Reg::R12, Reg::Rdi); // ctx
        enter.mov_rm(Reg::Rbx, Reg::R12, offsets::CTX_STATE);
        enter.mov_rm(Reg::R13, Reg::R12, offsets::CTX_TLB);
        enter.mov_rm(Reg::R14, Reg::R12, offsets::CTX_HELPERS);
        enter.jmp_r(Reg::Rsi);
        let enter_ptr = buffer.emit(&enter.finish())?;

        // Shared exit trampoline: restores stack and callee-saved registers and returns.
        let mut exit = Assembler::with_capacity(32);
        exit.add_ri32(Reg::Rsp, 24);
        exit.pop(Reg::R15);
        exit.pop(Reg::R14);
        exit.pop(Reg::R13);
        exit.pop(Reg::R12);
        exit.pop(Reg::Rbp);
        exit.pop(Reg::Rbx);
        exit.ret();
        let exit_ptr = buffer.emit(&exit.finish())?;

        let mut disp_a64 = Assembler::with_capacity(160);
        disp_a64.emit_dispatch_trampoline(crate::interp::GuestArch::AArch64, true);
        let dispatch_a64 = buffer.emit(&disp_a64.finish())?;

        let mut disp_a64_committed = Assembler::with_capacity(160);
        disp_a64_committed.emit_dispatch_trampoline(crate::interp::GuestArch::AArch64, false);
        let dispatch_a64_committed = buffer.emit(&disp_a64_committed.finish())?;

        let mut disp_a32 = Assembler::with_capacity(160);
        disp_a32.emit_dispatch_trampoline(crate::interp::GuestArch::AArch32, false);
        let dispatch_a32 = buffer.emit(&disp_a32.finish())?;

        let enter_fn: EnterJitFn = unsafe { std::mem::transmute(enter_ptr) };
        Some(SharedTrampolines {
            enter: enter_fn,
            exit: exit_ptr,
            dispatch_a64,
            dispatch_a64_committed,
            dispatch_a32,
        })
    }
}
