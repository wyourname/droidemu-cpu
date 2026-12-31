# droidemu-cpu

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A pure-Rust, zero-FFI **AArch64 / ARM32 / Thumb** CPU execution engine and **x86-64 JIT compiler** built for high-throughput Android native emulation, binary analysis, and dynamic instrumentation.

## Version 0.3.1

Version 0.3.1 fixes ARM32 VFP register selection, scalar and register-list
transfers, core-pair moves, immediate expansion and comparison flags, together
with immediate `LDRD/STRD` decoding. Two public `A32Inst` variants were added;
downstream exhaustive matches must handle them. See the
[release notes](CHANGELOG.md#031---2026-12-31) and the
[migration guide from 0.2](CHANGELOG.md#migration-from-02).
It does not claim complete Arm ISA or full-system emulation.

## Highlights

- **Pure Rust, Lightweight Dependencies**: Only depends on `libc`, `log`, and `thiserror`. The CPU engine builds with the Rust toolchain, without a C/C++ build pipeline; interpreter-only builds also omit `libc` and forbid unsafe code.
- **Embedding-Friendly Execution**: Typed memory callbacks, explicit execution control, context snapshots and inspectable engine statistics make the interpreter and JIT practical building blocks for native emulation and instrumentation.
- **Reproducible Architecture Validation**: Fixed instruction encodings, independent result expectations and cold/hot execution tests validate the covered register, memory and status semantics.
- **3-Tier Hybrid Execution Engine**:
  - **Tier 0**: Precise single-instruction interpreter (`interp::step`) for single-stepping, hooks, and exact fault/SMC semantics.
  - **Tier 1**: Cached basic-block interpreter with pre-decoded/classified ops and `SoftTlb`.
  - **Tier 2**: Native x86-64 JIT compiler with inline `SoftTlb`, zero-dependency typed x86-64 assembler, and direct block chaining.
- **JIT Optimizations**:
  - **Cross-Platform W^X `CodeBuffer`**: Linux dual-mapped `memfd_create` RW/RX slabs (zero per-block `mprotect`), macOS/Unix `mmap`/`mprotect` W^X slabs, and Windows `VirtualAlloc`/`VirtualProtect` + `FlushInstructionCache` slabs, bounded at 32 MiB.
  - **65K Folded `JitDispatchTable`**: Mode-aware direct-mapped native tail dispatch.
  - **Direct A64 Block Linking (`LinkTable`)**: Patchable 5-byte `jmp rel32` direct chaining across static successors on Linux, macOS, and Windows with precise `until` / SMC unlinking. Conditional branches outside register-resident loops use the linkable lowerer so both static successors can bypass shared dispatch.
  - **Write-Back Register Cache (`RegCache`)**: 5-slot host register cache (`R15`, `R8..R11`) eliminating redundant `CpuState` spills inside basic blocks.
  - **Live-EFLAGS `B.cond` Fusion**: Fuses flag-setting ALU ops directly into x86 conditional jumps without materializing `NZCV`.
  - **Register-Resident Linear Loop Compiler**: Compiles hot A64/A32/Thumb scalar & memory loops (including A32 `BlockTransfer`) with hoisted TLB checks.
  - **Native Scalar FP, NEON SIMD, Bitops & Atomics**: Baseline-SSE2 x86-64 lowering for A64 scalar bitops (`RBIT`/`REV16`/`CLS`), scalar FP arithmetic/comparisons/selections, core NEON SIMD operations, `LDAR`/`STLR`, `LDXR`/`STXR`/`CLREX`, and LSE atomics. Fused scalar operations use a single-rounding helper; FP conversions and integral rounding share the precise interpreter semantics, with a native exact W32-to-D64 conversion path.
  - **Memory Epoch & SMC Coherence**: Epoch-tracked `SoftTlb` flushes without evicting the code cache; write-protected translated code pages trap self-modifying stores cleanly.

## Architecture Overview

```text
src/
├── lib.rs              # Public API: ExecutionEngine, EngineConfig, EngineStats, RunExit
├── callback.rs         # MemoryCallbacks trait, SoftTlb, fast-page & memory epoch protocol
├── error.rs            # CpuError and Result
├── state/              # #[repr(C)] CpuState, CpuContext, NZCV flags, EL0 sysregs
├── decoder/            # AArch64, ARM32, Thumb-16, and Thumb-32 instruction decoders
├── fp.rs               # Host-independent S/D conversion and integral-rounding semantics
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
droidemu-cpu = "0.3.1"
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

## Selected instruction coverage

- A64 scalar `FCVT{NS,NU,AS,AU,PS,PU,MS,MU,ZS,ZU}` supports S/D sources and signed/unsigned W/X destinations. `SCVTF`/`UCVTF`, S/D precision conversion, and `FRINT{N,P,M,Z,A,I,X}` share bit-level rounding, special-value and cumulative-status handling.
- This conversion model covers baseline `FPCR.RMode`, `FZ` and `DN`, with `AH=0`, `FIZ=0` and effective exception enables zero. It does not implement exception traps, AFP alternate handling, FP16 or SVE. General floating-point arithmetic and comparison instructions are not covered by a claim of complete FPCR/FPSR conformance.
- A32 and Thumb-32 structure transfers include Multiple, Duplicate and SingleLane forms. Single-lane `VLD1..4`/`VST1..4` handles 8/16/32-bit elements, retained neighboring lanes and post-index writeback. Alignment hints retain the existing execution policy; decoding a hint is not a claim of alignment-fault emulation.
- A64 `SADDLV`/`UADDLV` supports the five legal widening-sum arrangements and clears the unused destination lanes. A32 CPSR snapshots preserve Q, GE and control bits alongside the live NZCV, Thumb and IT state; this does not add banked-register or privileged-mode emulation.
- A32 and Thumb-2 implement all 36 packed `ADD8`/`SUB8`/`ADD16`/`SUB16`/`ASX`/`SAX` combinations. Ordinary forms produce GE bits for `SEL`; halving and packed saturating forms preserve GE and Q. Scalar `QADD`/`QSUB`/`QDADD`/`QDSUB`, `SSAT`/`USAT` and their halfword forms accumulate Q on saturation.
- Both encodings support `BFI`/`BFC`/`SBFX`/`UBFX` including 32-bit fields, `PKHBT`/`PKHTB`, `SMMUL`/`SMUAD`/`SMUSD`, `SDIV`/`UDIV` and `USAD8`/`USADA8`. The register media operations use the interpreter when native lowering is unavailable. This is user-mode coverage, not a complete Arm ISA implementation.
- ARM and Thumb data processing distinguish immediate shifts from register-count shifts, including low-byte counts, RRX input Carry and shift Carry-out. Logical operations preserve V, multiply flag updates preserve C/V, and ADC/SBC/RSC use the incoming Carry independently of the shifter. Thumb modified-immediate expansion retains its own Carry metadata; ORN and IT-controlled register shifts use the same execution semantics. A32 register-offset addressing wraps at 32 bits in both interpreted and native paths.
- A32/Thumb DSP includes signed halfword and word-halfword multiply/accumulate, dual multiply with exchange, long accumulation, and high-word multiply/add/subtract with rounding. Each instruction preserves or accumulates Q as specified; long accumulators wrap at 64 bits and read their input words as 32-bit values. ARMv7 DSP encodings with invalid PC/SP operands and overlapping long destinations are rejected at decode.
- A64 integer SIMD includes full-register `TBL`/`TBX` tables (one to four registers, including register-number wrap), `EXT`/`ZIP`/`UZP`/`TRN`, integer across-lane reductions, vector/scalar `ADDP`, pairwise integer min/max and `S/UADDLP`/`S/UADALP`. Tests check full destination-lane clearing, aliases, overflow truncation and reserved encodings; this does not imply full floating-point SIMD or optional-extension coverage.

## Measuring performance

Report cold execution separately from warmed execution, and distinguish plain execution, runtime event observers, and low-level code/memory hooks. Use identical inputs, guest time/entropy controls and build profiles, validate the result, then collect repeated samples rather than treating one successful run as a throughput claim.

`EngineStats` provides retired, native and JIT-helper instruction counts, native entries, cached-block runs and capacity resets. For two snapshots from the same engine, the remaining tiered-interpreter count is `executed - native - helper`; a helper count is not the number of JNI, SVC or memory slow-path calls. Compilation/arena snapshots can reset and should not be blindly subtracted as cumulative counters.

Embedding backends may run hook-only stepping outside `ExecutionEngine`; those instructions are not counted here. Consequently zero engine-counter deltas in an instrumented run do not prove zero guest execution or a zero fallback rate. Historical throughput figures from older lowering implementations are not guarantees for this working tree.

## Platform Support & Cargo Features

- **Native JIT (Tier 2, `jit` feature — enabled by default)**: `x86_64` on **Linux** (dual-mapped `memfd_create` W^X slabs + direct block linking), **macOS / Unix** (`mmap`/`mprotect` W^X slabs), and **Windows** (`VirtualAlloc`/`VirtualProtect` W^X slabs with `extern "sysv64"` ABI).
- **Pure-Safe Interpreter (`default-features = false`)**: Enables `#![forbid(unsafe_code)]` and drops `libc` completely; runs Tier 0 / Tier 1 cached block interpretation on every Rust target (including ARM64 macOS/Linux and WASM).

## License

Licensed under the [**MIT + NO CLAUDE License (`MITNC-1.0`)**](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

Permissive MIT-style terms for everyone except Anthropic, PBC and its affiliates, personnel acting on its behalf, crawlers, and training/evaluation systems. See [`LICENSE`](LICENSE) for full terms.
