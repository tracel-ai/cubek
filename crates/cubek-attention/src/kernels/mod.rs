//! Attention: `out = softmax(query · keyᵀ · scale) · value` over a float or a packed cache, at
//! any number of query positions.
//!
//! The executor runs a call under a strategy; the routines in `routines`, one folder per scope,
//! are what runs, each one kernel. A routine writes the output `[b, q, h, dv]` at the caller's
//! strides. A partial routine writes only the partials of each run of the keys
//! ([`PartialAttentionRoutine`]), and the split-keys merge after it the output.
//!
//! cubek measures nothing. A caller that does races every candidate it lists
//! ([`AttentionCandidate`]) on a call's tensors, keyed by [`AttentionKey`], and runs the measured
//! choice as a configured strategy.

mod blueprint;
mod candidate;
mod estimate;
mod executor;
mod kernel;
mod key;
mod kv_source;
mod packed;
mod partial_routine;
mod partitioning;
mod prepared;
mod preparer;
mod problem;
mod race;
mod routine;
mod routines;
mod score_tables;
mod scoring;
mod settings;
mod tensors;
mod workspace;

pub use candidate::*;
pub use estimate::*;
pub use executor::PACKED_PIN_UNREAD;
pub use kernel::*;
pub use key::*;
pub use kv_source::*;
pub use packed::*;
pub use partitioning::QueryOrder;
pub use prepared::AttentionPrepared;
pub use problem::*;
pub use race::*;
pub use routines::{
    CubeShuffleAttentionRoutineSettings, CubeStagedAttentionRoutineSettings,
    CubeStagedIntegerAttentionRoutineSettings, CubeStagedRegistersAttentionRoutineSettings,
    HYPERCUBE_CUBES_UNMET, HypercubeFragmentPartialAttentionRoutineSettings,
    HypercubeLastArrivalFragmentAttentionRoutineSettings,
    HypercubeLastArrivalShuffleAttentionRoutineSettings, HypercubeShuffleAttentionRoutineSettings,
    HypercubeShufflePartialAttentionRoutineSettings,
    HypercubeStreamFragmentAttentionRoutineSettings, STAGED_FIXUP_UNREAD, STAGED_PACKED_TRANSPOSED,
    UnitAttentionRoutineSettings,
};
pub use scoring::*;
pub use settings::*;
pub use tensors::*;
pub use workspace::{
    ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_PAST_DEVICE, ATTENTION_WORKSPACE_SHORT,
    AttentionWorkspace, AttentionWorkspaceBytes,
};

pub(crate) use blueprint::*;
pub(crate) use executor::AttentionExecutor;
pub(crate) use partial_routine::PartialAttentionRoutine;
pub(crate) use partitioning::*;
pub(crate) use prepared::{AttentionPreparedBlueprint, PreparedQueryRead, PreparedSplitKeys};
pub(crate) use preparer::*;
pub(crate) use routine::*;
pub(crate) use routines::*;
pub(crate) use score_tables::*;
pub(crate) use workspace::AttentionSlotsShape;

pub use cubek_microkernel::attention::{AttentionVisibility, QueryPlacement};

#[cfg(test)]
mod test_support;
