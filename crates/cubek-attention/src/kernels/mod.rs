//! Attention: `out = softmax(query · keyᵀ · scale) · value` over a float or a packed cache, at
//! any number of query positions.
//!
//! Every forward attention and helper stage is described through [`cubek_compose::Composable`] and
//! prepared and executed via [`cubek_compose::PreparedLaunch`].
//!
//! cubek measures nothing. A caller that does races every candidate it lists
//! ([`AttentionCandidate`]) on a call's tensors, keyed by [`AttentionKey`], and runs the measured
//! choice as a configured strategy.

mod candidate;
mod estimate;
mod executor;
mod key;
mod kv_source;
mod packed;
mod prepared;
mod problem;
mod race;
mod schedule_mapper;
mod scoring;
mod setting_launcher;
mod settings;
mod tensors;
mod workspace;

pub use crate::strategy::AttentionKernel;
pub use candidate::*;
pub use estimate::*;
pub use executor::PACKED_PIN_UNREAD;
pub use key::*;
pub use kv_source::*;
pub use packed::*;
pub use prepared::AttentionPrepared;
pub use problem::*;
pub use race::*;
pub use scoring::*;
pub use settings::*;
pub use tensors::*;
pub use workspace::{
    ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_PAST_DEVICE, ATTENTION_WORKSPACE_SHORT,
    AttentionWorkspace, AttentionWorkspaceBytes,
};

pub(crate) use executor::AttentionExecutor;
pub(crate) use workspace::AttentionSlotsShape;

pub use cubek_std::band::{BandAnchor as QueryPlacement, BandVisibility as AttentionVisibility};

#[cfg(test)]
mod test_support;
