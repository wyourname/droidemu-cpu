//! Assign one host register per guest value for a helper-free region.
//! Values stay resident across a back edge. Register pressure beyond the
//! available set leaves the block to the normal lowering path.
use crate::ir::arithmetic::Plan;
use crate::jit::abi::offsets;
use crate::jit::x64_asm::{Assembler, Reg};

const AVAILABLE: [Reg; 7] = [
    Reg::Rdi,
    Reg::Rsi,
    Reg::Rcx,
    Reg::Rdx,
    Reg::Rbp,
    Reg::R8,
    Reg::R9,
];

pub(super) struct Allocation {
    hosts: [Option<Reg>; 31],
    live_in: u32,
    dirty: u32,
}

impl Allocation {
    pub fn plan(plan: &Plan) -> Option<Self> {
        let live_in = plan.live_in;
        let dirty = plan.dirty;
        let mut hosts = [None; 31];
        let mut available = AVAILABLE
            .into_iter()
            .filter(|&reg| plan.memory.is_none() || reg != Reg::Rbp);
        for (index, slot) in hosts.iter_mut().enumerate() {
            if (live_in | dirty) & (1 << index) != 0 {
                *slot = Some(available.next()?);
            }
        }
        Some(Self {
            hosts,
            live_in,
            dirty,
        })
    }

    pub fn host(&self, reg: u8) -> Reg {
        self.hosts[reg as usize].expect("all region operands have a host register")
    }

    pub fn load(&self, a: &mut Assembler) {
        for reg in 0..31 {
            if self.live_in & (1 << reg) != 0 {
                a.mov_rm(
                    self.host(reg),
                    Reg::Rbx,
                    offsets::STATE_REGS + i32::from(reg) * 8,
                );
            }
        }
    }

    pub fn spill(&self, a: &mut Assembler) {
        for reg in 0..31 {
            if self.dirty & (1 << reg) != 0 {
                a.mov_mr(
                    Reg::Rbx,
                    offsets::STATE_REGS + i32::from(reg) * 8,
                    self.host(reg),
                );
            }
        }
    }
}
