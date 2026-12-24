use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Cooperative interruption shared across one or more engine calls.
pub struct RunControl<'a> {
    stop: &'a AtomicBool,
    timeout: Option<(Instant, Duration)>,
}

const _: () = assert!(size_of::<AtomicBool>() == 1 && align_of::<AtomicBool>() == 1);

impl<'a> RunControl<'a> {
    /// Start the timeout now. A zero timeout leaves only the stop flag active.
    pub fn new(stop: &'a AtomicBool, timeout_us: u64) -> Self {
        Self {
            stop,
            timeout: (timeout_us != 0).then(|| (Instant::now(), Duration::from_micros(timeout_us))),
        }
    }

    /// Address of the shared stop byte consumed by native code.
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    #[inline]
    pub(crate) fn stop_ptr(&self) -> *const u8 {
        self.stop.as_ptr().cast::<u8>().cast_const()
    }

    /// Whether this run must return periodically to observe a deadline.
    #[cfg(all(feature = "jit", target_arch = "x86_64", any(unix, windows)))]
    #[inline]
    pub(crate) fn has_timeout(&self) -> bool {
        self.timeout.is_some()
    }

    /// Check for a stop request or an expired timeout without clearing either.
    pub fn interrupted(&self) -> bool {
        self.stop.load(Ordering::Acquire)
            || self
                .timeout
                .is_some_and(|(start, timeout)| start.elapsed() >= timeout)
    }
}
