//! Attention, `out = softmax(query · keyᵀ · scale) · value`, over a float or a packed cache, at
//! any number of query positions.
//!
//! With the `tiled` feature, on by default, [`Attention`] runs one call's [`AttentionTensors`]
//! under an [`AttentionStrategy`], writing the caller's output. A caller that measures the kernels
//! races the [`AttentionCandidate`]s of a call's race, keyed by [`AttentionKey`], each preparing
//! an [`AttentionPrepared`], and runs the measured setting as a configured strategy. Without the
//! feature the crate holds no kernel.
//!
//! # Examples
//!
//! ```no_run
//! use cubecl::client::Client;
//! use cubecl::tile::launch::Decline;
//! use cubek_attention::{
//!     Attention, AttentionScoring, AttentionStrategy, AttentionTensors, AttentionWorkspace,
//! };
//! use cubek_std::tensor::PlainTensor;
//!
//! fn attend(
//!     client: &Client,
//!     [query, key, value, lengths, out]: [PlainTensor; 5],
//!     scoring: AttentionScoring,
//! ) -> Result<(), Decline> {
//!     let tensors = AttentionTensors::new(client, query, key, value, lengths, scoring, out)?;
//!     let attention = Attention::new(AttentionStrategy::Heuristic);
//!     let workspace = AttentionWorkspace::allocate(client, attention.workspace_bytes(&tensors));
//!     attention.execute(&tensors.with_workspace(workspace))
//! }
//! ```

#[cfg(feature = "benchmarks")]
pub mod eval;
#[cfg(feature = "tiled")]
mod kernels;
#[cfg(feature = "tiled")]
mod operation;
#[cfg(feature = "tiled")]
mod strategy;

#[cfg(feature = "tiled")]
pub use kernels::*;
#[cfg(feature = "tiled")]
pub use operation::*;
#[cfg(feature = "tiled")]
pub use strategy::{AttentionKernel, AttentionStrategy};
