mod fragment;
mod shuffle;

#[cfg(feature = "testing")]
pub use fragment::BLOCK_ROW_BYTES;
pub use fragment::{
    PlaneFragmentAttentionMicrokernel, PlaneFragmentAttentionMicrokernelSettings, QueryHolder,
    ROW_STATE_HELD_BY_UNIT, ScoreHolder,
};
pub(crate) use shuffle::dealt_line;
pub use shuffle::{
    HeldRows, LineDeal, PackedStepReads, PlaneShuffleAttentionMicrokernel,
    PlaneShuffleAttentionMicrokernelSettings, StepReads, StepReadsExpand, StepWalk, TileStepReads,
};
