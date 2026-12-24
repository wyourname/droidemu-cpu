use thiserror::Error;

#[derive(Error, Debug)]
pub enum CpuError {
    #[error("Decode error: {0}")]
    DecodeError(String),

    #[error("Unimplemented instruction: {0}")]
    Unimplemented(String),

    #[error("Memory fault at 0x{addr:X}: {msg}")]
    MemoryFault { addr: u64, msg: String },

    #[error("Invalid register: {0}")]
    InvalidRegister(u32),

    #[error("Execution halted")]
    Halted,

    #[error("{0}")]
    Generic(String),
}

pub type Result<T> = std::result::Result<T, CpuError>;
