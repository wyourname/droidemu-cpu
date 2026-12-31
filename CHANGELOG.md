# Changelog

## 0.3.1 - 2026-12-31

Targeted ARM32/VFP correctness fixes, with no additional dependencies.

### Fixed

- Decode scalar `VLDR/VSTR` S-register numbers with the same `Vd:D` mapping
  as VFP data processing. Odd and high-numbered S registers no longer use
  the D-register numbering rule; double-precision register decoding is retained.
- Distinguish D-register `VLDM/VSTM` and `VPUSH/VPOP` lists from scalar memory
  transfers, move every listed register and apply the encoded base writeback.
  Unsupported or reserved list encodings are rejected instead of aliasing a
  scalar load/store.
- Decode both directions of core-pair `VMOV` and preserve their raw 64-bit
  payload through the two 32-bit core registers.
- Use architectural ARM32 SP and PC values for VFP scalar memory addressing,
  with 32-bit wrapping rather than unused general-register slots.
- Decode `VMOV` immediates and `VCMP/VCMPE` register/zero forms independently,
  including single-precision register selection and high D registers. Expand
  immediate floating-point values to their exact S/D bit patterns.
- Write VFP comparison flags to FPSCR, preserving cumulative status, and copy
  them to APSR only through `VMRS`. Quiet/signaling NaNs set the corresponding
  invalid-operation status for the covered comparison forms.
- Match the architectural immediate `LDRD/STRD` opcode fields.

### Compatibility

- `A32Inst` adds `VfpLoadStoreMultiple` and `VfpMovCorePair`. Downstream code
  using exhaustive matches on this public enum must add the corresponding
  arms; this is a source-compatibility change even though the release number
  is 0.3.1. Existing variants and their fields are retained.
- These fixes do not claim complete VFP arithmetic, exception trapping or
  complete AArch32 S/D/Q register-view aliasing semantics. New VFP operations
  use the shared interpreter/helper execution paths, not new native lowering.

### Regression coverage

- LLVM-confirmed scalar register-boundary encodings, complete D-register
  lists, core-pair round trips, SP/PC addressing and comparison flags.
- Exact scalar memory bits, preservation of unrelated registers and lanes,
  and cold/hot `VMOV -> VSTR -> VLDR` execution with JIT enabled and disabled.

## 0.3.0 - 2026-12-30

This is a source-breaking release relative to 0.2.0. The crate remains a
pure-Rust user-mode ARM execution engine, with no additional dependencies.

### Added

- A64 scalar `FCVTNS/FCVTNU`, `FCVTPS/FCVTPU` and `FCVTMS/FCVTMU`, completing
  the selected S/D-to-W/X floating-point conversion family.
- A32 and Thumb single-lane `VLD1..4` and `VST1..4` for 8/16/32-bit elements.
- A64 `SADDLV/UADDLV`, scalar and vector `ADDP`, integer pairwise min/max,
  and `S/UADDLP` and `S/UADALP`.
- All 36 selected A32/Thumb packed add/subtract, exchange, saturating and
  halving combinations, with GE propagation into `SEL`.
- ARM/Thumb register-controlled shifts, Thumb `ORN`, and explicit operand
  Carry metadata for Thumb modified-immediate instructions.
- A32/Thumb signed halfword, word-halfword, dual and long multiply/accumulate
  families, including exchange and high-word rounding forms.
- Architecture-result tests for Carry, DSP, SIMD, state preservation,
  instruction aliases, reserved encodings and precise execution boundaries.

### Fixed

- Host-independent S/D conversion and `FRINT` rounding, NaN payloads, signed
  zero, saturation, FZ/DN behavior and cumulative FPSR exception flags.
- A64 scalar destination-lane clearing, fused multiply/add signs and single
  rounding, and scalar saturating shifts affecting unrelated lanes.
- A32 media and Thumb data-processing encodings being decoded as unrelated
  arithmetic or memory operations.
- Shifter Carry for immediate and low-byte register counts, RRX input Carry,
  ADC/SBC/RSC carry/borrow handling, and logical/multiply partial flag updates.
- ARM32 register-offset addresses and writeback wrapping at 32 bits in both
  interpreted and existing native memory paths.
- CPSR preservation of Q, GE and control bits through flag updates and context
  save/restore.
- Full-width bitfields, shifted and halfword saturation, sticky Q,
  signed high-word products, and 32-bit input truncation in long accumulators.
- A64 `TBL/TBX` opcode fields, one-to-four full 128-bit tables even for a
  64-bit result, register-number wrapping and destination aliases.
- Integer SIMD reduction dispatch, result truncation, scalar lane clearing,
  pairwise source selection and reserved permutation encodings.

### JIT

- Non-resident A64 conditional blocks use the existing linkable lowerer so
  both static successors can bypass shared dispatch. Register-resident loop
  compilation remains enabled.
- Fused scalar operations and non-exact conversions share the precise
  interpreter/helper semantics. Exact signed/unsigned W32-to-D64 conversion
  remains native. Enabling `jit` does not mean every supported guest
  instruction has native lowering.

### Migration from 0.2

1. Change the dependency requirement to `droidemu-cpu = "0.3"`.
2. Update exhaustive matches on `A32Inst`, `A64Inst` and `NeonStructureMode`
   for their new variants. Existing variants retain their names unless noted
   below; existing instruction behavior now follows the corrected semantics.
3. Constructors and field patterns for `A64Inst::SimdSqshl`, `SimdUqshl` and
   `SimdSqshlu` must account for the new `scalar` field. Use `scalar: false`
   for vector forms and `scalar: true` for scalar forms.
4. `CpuState` has a new public `cpsr_extra: u32` field. Full struct literals
   must initialize it, or use `..CpuState::default()`. Set ARM32 status through
   `write_cpsr` and read it through `read_cpsr` rather than reconstructing
   CPSR from `nzcv` alone. This field does not implement privileged modes or
   banked registers.
5. Hand-constructed register-count instructions can use `DataProcessing`,
   `DataProcessingOp`, `DataOperand` and `ShiftAmount`. The public decoder
   already supplies the required shift/Carry metadata for real instructions.

### Verification and scope

- Default-JIT and interpreter-only library tests, strict Clippy, examples,
  formatting and documentation were verified locally before release.
- Fixed encodings and independent architecture expectations cover the selected
  instruction families. Reference-emulator disagreements are not used to
  change the architecture expectations or mask status-register bits.
- Floating-point conformance in this release is scoped to the selected
  conversion and integral-rounding paths with AH=0, FIZ=0 and effective
  exception enables zero. General FP arithmetic, exception traps, FP16, SVE,
  complete Arm ISA coverage and full-system Android emulation are not claimed.
