mod dimensions;
mod distance_bias;
mod microkernel;
mod operand;
mod query_lookahead;
mod staging_count;
mod visible_steps;
mod work_item;

pub use dimensions::{B, D, DV, G, KV, Q, S};
pub use microkernel::DualContractMicrokernel;
pub use operand::{CacheLines, CacheOrder, DualContractOperand, DualContractOperands};
pub use staging_count::DualContractStagingCount;
pub use visible_steps::{
    InterleavedStepTurn, StepBias, StepRange, StepSpan, StepSplit, VisibleSteps,
};
#[cfg(feature = "testing")]
pub use work_item::DualContractRead;
#[cfg(not(feature = "testing"))]
pub(crate) use work_item::DualContractRead;
pub use work_item::{DualContractCacheKind, DualContractReading, DualContractWorkItem};
