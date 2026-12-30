#![cfg_attr(not(feature = "jit"), forbid(unsafe_code))]

pub mod block;
pub mod callback;
pub mod decoder;
pub mod engine;
pub mod error;
mod fp;
pub mod interp;
pub mod ir;
pub mod jit;
pub mod state;

pub use engine::{EngineConfig, EngineStats, ExecutionEngine, RunExit};
pub use error::{CpuError, Result};
