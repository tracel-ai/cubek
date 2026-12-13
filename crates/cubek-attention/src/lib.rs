#![allow(clippy::explicit_counter_loop, clippy::type_complexity)]

//! Attention, `out = softmax(query · keyᵀ · scale) · value`, over a float or a packed cache, at
//! any number of query positions.
//!
//! [`Attention`] runs one call's [`AttentionTensors`] under an [`AttentionStrategy`]. A caller
//! that measures the kernels races the [`AttentionCandidate`]s of a call's race, keyed by
//! [`AttentionKey`], each preparing an [`AttentionPrepared`], and runs the measured setting as a
//! configured strategy.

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
pub use strategy::*;
