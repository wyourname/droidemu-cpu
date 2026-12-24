//! Intra-block 5-slot write-back guest GP register cache for A64 lowering.
//!
//! Maps up to 5 hot guest registers (`X0..X30` and `SP`) into host registers
//! `R15` (callee-saved) and `R8..R11` (caller-saved) with exact LRU eviction.
//! Hot SoftTLB memory paths never touch `R15` or `R8..R11`, so cached registers
//! remain live across loads and stores. Cold stubs snapshot the cache before
//! and after an operation to flush dirty state before helper calls and reload
//! valid slots before rejoining the hot path.
use crate::jit::abi::offsets;
use crate::jit::x64_asm::{Assembler, Reg};

const CACHE_SLOTS: usize = 5;
const CACHE_REGS: [Reg; CACHE_SLOTS] = [Reg::R15, Reg::R8, Reg::R9, Reg::R10, Reg::R11];
const EMPTY: u8 = u8::MAX;

#[inline(always)]
pub(super) fn guest_offset(guest: u8) -> i32 {
    debug_assert!(guest <= 31);
    if guest == 31 {
        offsets::STATE_SP
    } else {
        offsets::STATE_REGS + i32::from(guest) * 8
    }
}

#[derive(Clone, Copy)]
struct RegSlot {
    /// `0..=30` = `X0..X30`, `31` = `SP`, `EMPTY` = unused.
    guest: u8,
    dirty: bool,
    last_used: u32,
}

impl RegSlot {
    const FREE: Self = Self {
        guest: EMPTY,
        dirty: false,
        last_used: 0,
    };
}

/// Immutable cache state captured around an out-of-line cold stub.
#[derive(Clone, Copy)]
pub(super) struct RegSnapshot {
    slots: [RegSlot; CACHE_SLOTS],
}

impl RegSnapshot {
    /// Write every dirty slot back to `CpuState` without touching `RAX..RDI`,
    /// `RBP`, or x86 EFLAGS.
    pub fn emit_flush_dirty(&self, a: &mut Assembler) {
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.guest != EMPTY && slot.dirty {
                a.mov_mr(Reg::Rbx, guest_offset(slot.guest), CACHE_REGS[i]);
            }
        }
    }

    /// Reload valid caller-saved slots (`R8..R11`) after a pure memory helper
    /// that preserved callee-saved `R15` and did not modify `CpuState.regs`.
    pub fn emit_reload_caller_saved(&self, a: &mut Assembler) {
        for (i, slot) in self.slots.iter().enumerate().skip(1) {
            if slot.guest != EMPTY {
                a.mov_rm(CACHE_REGS[i], Reg::Rbx, guest_offset(slot.guest));
            }
        }
    }

    /// Reload every valid slot (`R15` and `R8..R11`) from `CpuState` after a
    /// cold path that updated `CpuState` directly (writeback / pair / fallback).
    pub fn emit_reload_all(&self, a: &mut Assembler) {
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.guest != EMPTY {
                a.mov_rm(CACHE_REGS[i], Reg::Rbx, guest_offset(slot.guest));
            }
        }
    }
}

pub(super) struct RegCache {
    slots: [RegSlot; CACHE_SLOTS],
    tick: u32,
    #[cfg(debug_assertions)]
    frozen: bool,
}

impl RegCache {
    pub fn new() -> Self {
        Self {
            slots: [RegSlot::FREE; CACHE_SLOTS],
            tick: 0,
            #[cfg(debug_assertions)]
            frozen: false,
        }
    }

    #[inline(always)]
    pub fn set_frozen(&mut self, frozen: bool) {
        #[cfg(debug_assertions)]
        {
            self.frozen = frozen;
        }
        #[cfg(not(debug_assertions))]
        {
            let _ = frozen;
        }
    }

    #[inline(always)]
    fn next_tick(&mut self) -> u32 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn find_slot(&self, guest: u8) -> Option<usize> {
        self.slots.iter().position(|s| s.guest == guest)
    }

    fn allocate_slot(&mut self, a: &mut Assembler, guest: u8, load_from_mem: bool) -> usize {
        if let Some(idx) = self.find_slot(guest) {
            self.slots[idx].last_used = self.next_tick();
            return idx;
        }
        #[cfg(debug_assertions)]
        debug_assert!(
            !self.frozen,
            "RegCache miss inside internal branch diamond for guest reg {guest}"
        );

        let idx = self
            .slots
            .iter()
            .position(|s| s.guest == EMPTY)
            .unwrap_or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(i, _)| i)
                    .unwrap()
            });

        let evicted = self.slots[idx];
        if evicted.guest != EMPTY && evicted.dirty {
            a.mov_mr(Reg::Rbx, guest_offset(evicted.guest), CACHE_REGS[idx]);
        }

        self.slots[idx] = RegSlot {
            guest,
            dirty: false,
            last_used: self.next_tick(),
        };
        if load_from_mem {
            a.mov_rm(CACHE_REGS[idx], Reg::Rbx, guest_offset(guest));
        }
        idx
    }

    /// Ensure `guest` resides in a cache slot without mutating any scratch reg.
    pub fn preload(&mut self, a: &mut Assembler, guest: u8) {
        let _ = self.allocate_slot(a, guest, true);
    }

    /// Return the host register holding `guest` if currently cached (touching LRU).
    pub fn lookup(&mut self, guest: u8) -> Option<Reg> {
        let idx = self.find_slot(guest)?;
        self.slots[idx].last_used = self.next_tick();
        Some(CACHE_REGS[idx])
    }

    pub fn load64(&mut self, a: &mut Assembler, dst: Reg, guest: u8) {
        let idx = self.allocate_slot(a, guest, true);
        a.mov_rr(dst, CACHE_REGS[idx]);
    }

    pub fn load32(&mut self, a: &mut Assembler, dst: Reg, guest: u8) {
        let idx = self.allocate_slot(a, guest, true);
        a.mov32_rr(dst, CACHE_REGS[idx]);
    }

    pub fn store64(&mut self, a: &mut Assembler, guest: u8, src: Reg) {
        #[cfg(debug_assertions)]
        debug_assert!(
            !self.frozen,
            "RegCache store inside internal branch diamond for guest reg {guest}"
        );
        let idx = self.allocate_slot(a, guest, false);
        a.mov_rr(CACHE_REGS[idx], src);
        self.slots[idx].dirty = true;
    }

    pub fn store32(&mut self, a: &mut Assembler, guest: u8, src: Reg) {
        #[cfg(debug_assertions)]
        debug_assert!(
            !self.frozen,
            "RegCache store32 inside internal branch diamond for guest reg {guest}"
        );
        let idx = self.allocate_slot(a, guest, false);
        a.mov32_rr(CACHE_REGS[idx], src);
        self.slots[idx].dirty = true;
    }

    /// Write all dirty cached registers back to `CpuState` without modifying
    /// scratch registers or x86 EFLAGS. Clean slots remain cached.
    pub fn flush_dirty(&mut self, a: &mut Assembler) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.guest != EMPTY && slot.dirty {
                a.mov_mr(Reg::Rbx, guest_offset(slot.guest), CACHE_REGS[i]);
                slot.dirty = false;
            }
        }
    }

    /// Flush all dirty registers and drop all cached mappings (used before C helper calls).
    pub fn flush_and_clear(&mut self, a: &mut Assembler) {
        self.flush_dirty(a);
        self.slots.fill(RegSlot::FREE);
    }

    #[inline(always)]
    pub fn snapshot(&self) -> RegSnapshot {
        RegSnapshot { slots: self.slots }
    }
}
