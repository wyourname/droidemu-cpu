# droidemu-cpu

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A pure-Rust, zero-FFI **AArch64 / ARM32 / Thumb** CPU execution engine and **x86-64 JIT compiler** built for high-throughput Android native emulation, binary analysis, and dynamic instrumentation.

## Highlights

- **Pure Rust, Zero C/C++ FFI**: Only depends on `libc`, `log`, and `thiserror` — no CMake, no Unicorn/QEMU C builds, no Dynarmic C++ toolchain.
- **3-Tier Hybrid Execution Engine**:
  - **Tier 0**: Precise single-instruction interpreter (`interp::step`) for single-stepping, hooks, and exact fault/SMC semantics.
  - **Tier 1**: Cached basic-block interpreter with pre-decoded/classified ops and `SoftTlb`.
  - **Tier 2**: Native x86-64 JIT compiler with inline `SoftTlb`, zero-dependency typed x86-64 assembler, and direct block chaining.
- **JIT Optimizations**:
  - **Cross-Platform W^X `CodeBuffer`**: Linux dual-mapped `memfd_create` RW/RX slabs (zero per-block `mprotect`), macOS/Unix `mmap`/`mprotect` W^X slabs, and Windows `VirtualAlloc`/`VirtualProtect` + `FlushInstructionCache` slabs, bounded at 32 MiB.
  - **65K Folded `JitDispatchTable`**: Mode-aware direct-mapped native tail dispatch.
  - **Direct A64 Block Linking (`LinkTable`)**: Patchable 5-byte `jmp rel32` direct chaining across static successors on Linux, macOS, and Windows with precise `until` / SMC unlinking.
  - **Write-Back Register Cache (`RegCache`)**: 5-slot host register cache (`R15`, `R8..R11`) eliminating redundant `CpuState` spills inside basic blocks.
  - **Live-EFLAGS `B.cond` Fusion**: Fuses flag-setting ALU ops directly into x86 conditional jumps without materializing `NZCV`.
  - **Register-Resident Linear Loop Compiler**: Compiles hot A64/A32/Thumb scalar & memory loops (including A32 `BlockTransfer`) with hoisted TLB checks.
  - **Native Scalar FP, NEON SIMD, Bitops & Atomics**: Baseline-SSE2 x86-64 lowering for A64 scalar bitops (`RBIT`/`REV16`/`CLS`), scalar FP arithmetic/conversions/comparisons/FMA (`FCMP`/`FCSEL`/`FMADD`/`FCVT`/`SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU`), core NEON SIMD ops (bitwise, `MOVI`/`FMOVI`, vector ALU/FP/cmp, lane insert/extract/dup, `EXT`/`ZIP`/`UZP`/`REV`, shifts/widening shifts), `LDAR`/`STLR`, `LDXR`/`STXR`/`CLREX`, and LSE atomics, plus full interpreter parity for extended NEON and AES/SHA1/SHA256.
  - **Memory Epoch & SMC Coherence**: Epoch-tracked `SoftTlb` flushes without evicting the code cache; write-protected translated code pages trap self-modifying stores cleanly.

## Architecture Overview

```text
src/
├── lib.rs              # Public API: ExecutionEngine, EngineConfig, EngineStats, RunExit
├── callback.rs         # MemoryCallbacks trait, SoftTlb, fast-page & memory epoch protocol
├── error.rs            # CpuError and Result
├── state/              # #[repr(C)] CpuState, CpuContext, NZCV flags, EL0 sysregs
├── decoder/            # AArch64, ARM32, Thumb-16, and Thumb-32 instruction decoders
├── block/              # Basic-block translation, classification, L1/L2 BlockCache
├── interp/             # Tier-0/Tier-1 A64 & A32/Thumb interpreters + AES/SHA1/SHA256
├── ir/                 # Linear integer region & typed transfer analysis
├── jit/                # x86-64 assembler, W^X CodeBuffer, SoftTLB, RegCache, LinkTable, A64/A32/linear lowerers
└── engine/             # 3-tier ExecutionEngine orchestration & parity test suite
```

## Quick Start

Add `droidemu-cpu` to your `Cargo.toml`:

```toml
[dependencies]
droidemu-cpu = "0.2"
```

Run an AArch64 loop with `ExecutionEngine` and a flat fast-page memory provider (see [`examples/a64_sum.rs`](examples/a64_sum.rs)):

```rust
use std::cell::UnsafeCell;

use droidemu_cpu::callback::{
    AddressSpaceId, FAST_PERM_EXEC, FAST_PERM_READ, FAST_PERM_WRITE, MemoryCallbacks, PAGE_MASK,
    PAGE_SIZE,
};
use droidemu_cpu::interp::GuestArch;
use droidemu_cpu::state::CpuState;
use droidemu_cpu::{CpuError, EngineConfig, ExecutionEngine, Result, RunExit};

struct FlatMemory {
    id: AddressSpaceId,
    base: u64,
    data: UnsafeCell<Vec<u8>>,
}

impl FlatMemory {
    fn new(base: u64, size: usize) -> Self {
        Self {
            id: AddressSpaceId::fresh(),
            base,
            data: UnsafeCell::new(vec![0u8; size]),
        }
    }

    fn write_words(&self, addr: u64, words: &[u32]) {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.write_bytes(addr, &bytes).unwrap();
    }
}

impl MemoryCallbacks for FlatMemory {
    fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> Result<()> {
        let data = unsafe { &*self.data.get() };
        let fault = || CpuError::MemoryFault {
            addr,
            msg: "out of bounds".into(),
        };
        let off = addr
            .checked_sub(self.base)
            .and_then(|o| usize::try_from(o).ok())
            .ok_or_else(fault)?;
        let end = off.checked_add(buf.len()).ok_or_else(fault)?;
        if end > data.len() {
            return Err(fault());
        }
        buf.copy_from_slice(&data[off..end]);
        Ok(())
    }

    fn write_bytes(&self, addr: u64, buf: &[u8]) -> Result<()> {
        let data = unsafe { &mut *self.data.get() };
        let fault = || CpuError::MemoryFault {
            addr,
            msg: "out of bounds".into(),
        };
        let off = addr
            .checked_sub(self.base)
            .and_then(|o| usize::try_from(o).ok())
            .ok_or_else(fault)?;
        let end = off.checked_add(buf.len()).ok_or_else(fault)?;
        if end > data.len() {
            return Err(fault());
        }
        data[off..end].copy_from_slice(buf);
        Ok(())
    }

    fn address_space_id(&self) -> Option<AddressSpaceId> {
        Some(self.id)
    }

    fn translate_fast_page(&self, page_addr: u64) -> Option<(*mut u8, u8)> {
        let page = page_addr & PAGE_MASK;
        let off = usize::try_from(page.checked_sub(self.base)?).ok()?;
        let data = unsafe { &mut *self.data.get() };
        if off + PAGE_SIZE as usize > data.len() {
            return None;
        }
        Some((
            unsafe { data.as_mut_ptr().add(off) },
            FAST_PERM_READ | FAST_PERM_WRITE | FAST_PERM_EXEC,
        ))
    }
}

fn main() {
    const CODE_BASE: u64 = 0x1000;
    let mem = FlatMemory::new(CODE_BASE, 0x4000);

    // Sum 1..=100 into X0:
    //   add  x0, x0, x1
    //   subs x1, x1, #1
    //   b.ne -8
    //   svc  #0
    mem.write_words(
        CODE_BASE,
        &[
            0x8b01_0000, // add x0, x0, x1
            0xf100_0421, // subs x1, x1, #1
            0x54ff_ffc1, // b.ne -8
            0xd400_0001, // svc #0
        ],
    );

    let mut engine = ExecutionEngine::new(EngineConfig::default());
    let mut state = CpuState {
        pc: CODE_BASE,
        ..Default::default()
    };
    state.regs[1] = 100;

    let (exit, executed) = engine.run(&mut state, &mem, GuestArch::AArch64, u64::MAX, 0);
    assert!(matches!(exit, RunExit::Svc { imm: 0, .. }));
    assert_eq!(state.regs[0], 5050);
    println!("sum(1..=100) = {} in {} instructions", state.regs[0], executed);
}
```

Run the example:

```bash
cargo run --release --example a64_sum
```

## Benchmarks

Measured on Linux x86-64 (`--release`) against **Dynarmic** and **Unicorn**:

- **Microbenchmarks** (15 A64 / ARM32 / Thumb arithmetic, memory, control-flow, and FP workloads): **1.33x–5.02x** higher throughput than Dynarmic with `0.0000%` warm fallback rate.
- **Real-world Android ARM64 native signing & runtime workloads** (7 production Android `.so` suites inside DroidEmu):
  - **3.7%–84.0% faster** than Dynarmic across all 7 workloads (up to **6.2x** faster on short native entrypoints).
  - **13.9%–63.6% faster** than Unicorn across all 7 workloads.

## Platform Support & Cargo Features

- **Native JIT (Tier 2, `jit` feature — enabled by default)**: `x86_64` on **Linux** (dual-mapped `memfd_create` W^X slabs + direct block linking), **macOS / Unix** (`mmap`/`mprotect` W^X slabs), and **Windows** (`VirtualAlloc`/`VirtualProtect` W^X slabs with `extern "sysv64"` ABI).
- **Pure-Safe Interpreter (`default-features = false`)**: Enables `#![forbid(unsafe_code)]` and drops `libc` completely; runs Tier 0 / Tier 1 cached block interpretation on every Rust target (including ARM64 macOS/Linux and WASM).

## License

Licensed under the [**MIT + NO CLAUDE License (`MITNC-1.0`)**](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

Permissive MIT-style terms for everyone except Anthropic, PBC and its affiliates, personnel acting on its behalf, crawlers, and training/evaluation systems. See [`LICENSE`](LICENSE) for full terms.
