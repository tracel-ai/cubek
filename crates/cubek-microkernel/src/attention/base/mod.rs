mod dimensions;
mod distance_bias;
mod microkernel;
mod operand;
mod staging_count;
mod visibility;
mod visible_keys;
mod work_item;

pub use dimensions::{B, D, DV, G, KV, Q, S};
pub use microkernel::AttentionMicrokernel;
pub use operand::{AttentionOperand, AttentionOperands, CacheLines, CacheOrder};
pub use staging_count::AttentionStagingCount;
pub use visibility::{AttentionVisibility, QueryPlacement};
pub use visible_keys::{InterleavedStepTurn, KeySpan, StepBias, StepRange, StepSplit, VisibleKeys};
#[cfg(feature = "testing")]
pub use work_item::AttentionRead;
#[cfg(not(feature = "testing"))]
pub(crate) use work_item::AttentionRead;
pub use work_item::{AttentionCacheKind, AttentionReading, AttentionWorkItem, PackedCodes};
