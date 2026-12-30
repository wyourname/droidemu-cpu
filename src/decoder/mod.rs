pub mod a32;
pub mod a32_inst;
pub mod a64;
pub mod a64_inst;

pub use a32::{decode_a32, decode_thumb16, decode_thumb16_in_it, decode_thumb32};
pub use a32_inst::{
    A32Inst, DataOperand, DataProcessingOp, NeonAesOp, NeonNarrowMode, NeonNarrowOp, NeonPostIndex,
    NeonSha1ThreeOp, NeonSha1TwoOp, NeonSha256ThreeOp, NeonStructureMode, NeonThreeSameOp,
    ParallelMode, ParallelOp, ShiftAmount,
};
pub use a64::decode_a64;
pub use a64_inst::{A64Inst, A64NarrowMode, A64NarrowOp};
