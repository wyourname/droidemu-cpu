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
        self.write_bytes(addr, &bytes).expect("write_words");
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
    assert!(matches!(exit, RunExit::Svc { imm: 0, .. }), "{exit:?}");
    assert_eq!(state.regs[0], 5050);

    let stats = engine.stats();
    println!(
        "sum(1..=100) = {} | executed = {} | native = {} | jit_entries = {}",
        state.regs[0], executed, stats.native_instructions, stats.jit_entries
    );
}
