use super::*;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const BASE: u64 = 0x1_0000;
const ARCH: GuestArch = GuestArch::AArch64;

fn engines() -> impl Iterator<Item = ExecutionEngine> {
    [false, true].into_iter().map(|enable_jit| {
        let engine = ExecutionEngine::new(EngineConfig {
            enable_jit,
            jit_threshold: 0,
        });
        if cfg!(all(
            feature = "jit",
            target_arch = "x86_64",
            any(unix, windows)
        )) {
            assert_eq!(engine.stats().jit.native_enabled, enable_jit);
        }
        engine
    })
}

#[test]
fn external_stop_interrupts_a_running_chain_and_resumes_at_the_next_block() {
    struct LoopMemory<'a> {
        backing: FastTestMemory,
        gate: &'a Barrier,
    }

    impl MemoryCallbacks for LoopMemory<'_> {
        fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> crate::Result<()> {
            self.backing.read_bytes(addr, buf)
        }

        fn write_bytes(&self, addr: u64, buf: &[u8]) -> crate::Result<()> {
            self.backing.write_bytes(addr, buf)?;
            if buf == 2049u64.to_le_bytes() {
                // Synchronize with the stopping thread inside a hot native chain.
                self.gate.wait();
                self.gate.wait();
            }
            Ok(())
        }
    }

    for mut engine in engines() {
        let gate = Barrier::new(2);
        let mem = LoopMemory {
            backing: FastTestMemory::new(BASE, 2, false),
            gate: &gate,
        };
        // add x0,x0,#1; b +4; str x0,[x1]; b -12
        mem.backing
            .write_words(BASE, &[0x9100_0400, 0x1400_0001, 0xf900_0020, 0x17ff_fffd]);
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = BASE + PAGE_SIZE;
        let stop = AtomicBool::new(false);
        let control = RunControl::new(&stop, 0);
        let (exit, ran) = thread::scope(|scope| {
            scope.spawn(|| {
                gate.wait();
                stop.store(true, Ordering::Release);
                gate.wait();
            });
            engine.run_controlled(&mut state, &mem, ARCH, u64::MAX, 0, &control)
        });
        assert!(matches!(exit, RunExit::Halted), "{exit:?}");
        assert!(control.interrupted());
        assert!(!state.halted);
        let stats = engine.stats();
        assert_eq!(stats.executed_instructions, ran as u64);
        assert_eq!(ran, 8196);
        if stats.jit.native_enabled {
            assert_eq!(stats.jit_entries, 2);
        } else {
            assert_eq!(stats.cached_block_runs, 4098);
        }
        assert_eq!(ran % 2, 0);
        assert_eq!(state.pc, BASE + (ran % 4) as u64 * 4);
        assert_eq!(state.regs[0], ran.div_ceil(4) as u64);
        assert_eq!(mem.read_u64(state.regs[1]).unwrap(), (ran / 4) as u64);

        stop.store(false, Ordering::Release);
        let (exit, resumed) = engine.run_controlled(&mut state, &mem, ARCH, BASE + 12, 0, &control);
        assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
        assert_eq!((resumed, state.pc), (3 - ran % 4, BASE + 12));
        assert_eq!(mem.read_u64(state.regs[1]).unwrap(), (ran / 4 + 1) as u64);
        assert_eq!(engine.stats().executed_instructions, (ran + resumed) as u64);
    }
}

#[test]
fn timeout_spills_an_infinite_arithmetic_back_edge_and_allows_resume() {
    let mem = FastTestMemory::new(BASE, 1, false);
    // add x0,x0,#1; subs x1,x1,#0; b.ne -8
    mem.write_words(BASE, &[0x9100_0400, 0xf100_0021, 0x54ff_ffc1]);
    for mut engine in engines() {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        state.regs[1] = 1;
        let stop = AtomicBool::new(false);
        let start = Instant::now();
        let control = RunControl::new(&stop, 50_000);
        let (exit, ran) = engine.run_controlled(&mut state, &mem, ARCH, u64::MAX, 0, &control);
        assert!(start.elapsed() >= Duration::from_millis(50));
        assert!(matches!(exit, RunExit::Halted), "{exit:?}");
        assert!(control.interrupted());
        assert!(!stop.load(Ordering::Acquire));
        assert!(!state.halted);
        assert!(ran > 0);
        assert_eq!((ran % 3, state.pc, state.nzcv), (0, BASE, 0x2000_0000));
        assert_eq!(state.regs[0], (ran / 3) as u64);
        let stats = engine.stats();
        if stats.jit.native_enabled {
            assert!(stats.jit_entries > 0);
            assert!(ran as u64 <= stats.jit_entries * 4096);
        } else {
            assert_eq!(stats.cached_block_runs, (ran / 3) as u64);
        }

        let (exit, resumed) = engine.run(&mut state, &mem, ARCH, BASE + 4, 0);
        assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
        assert_eq!((resumed, state.regs[0]), (1, (ran / 3 + 1) as u64));
        assert_eq!(engine.stats().executed_instructions, (ran + 1) as u64);
    }
}

#[test]
fn control_preserves_exact_budgets_and_mid_block_until() {
    let mem = FastTestMemory::new(BASE, 1, false);
    // add x0,x0,#1; add x0,x0,#1; b -8
    mem.write_words(BASE, &[0x9100_0400, 0x9100_0400, 0x17ff_fffe]);
    for mut engine in engines() {
        let mut state = CpuState {
            pc: BASE,
            ..Default::default()
        };
        let stop = AtomicBool::new(true);
        let control = RunControl::new(&stop, 0);
        let (exit, ran) = engine.run_controlled(&mut state, &mem, ARCH, u64::MAX, 0, &control);
        assert!(matches!(exit, RunExit::Halted));
        assert_eq!((ran, state.pc, state.regs[0]), (0, BASE, 0));
        stop.store(false, Ordering::Release);

        let mut total = 0;
        for budget in [4095, 4096, 4097, 8193] {
            state.pc = BASE;
            state.regs[0] = 0;
            let (exit, ran) =
                engine.run_controlled(&mut state, &mem, ARCH, u64::MAX, budget, &control);
            assert!(matches!(exit, RunExit::BudgetExhausted), "{exit:?}");
            assert_eq!(ran, budget);
            assert_eq!(state.pc, BASE + (budget % 3) as u64 * 4);
            assert_eq!(state.regs[0], (budget - budget / 3) as u64);
            total += ran;
        }

        state.pc = BASE;
        let (exit, ran) = engine.run_controlled(&mut state, &mem, ARCH, BASE + 8, 2, &control);
        assert!(matches!(exit, RunExit::ReachedUntil), "{exit:?}");
        assert_eq!((ran, state.pc), (2, BASE + 8));
        assert_eq!(engine.stats().executed_instructions, (total + ran) as u64);
    }
}
