//! The strategies of attention's backward pass, in `strategies`, their per-stage composable
//! problem descriptions, the tensors and gradients, and what a caller that measures the strategies
//! races: each at each of its settings ([`AttentionBackwardCandidate`]), keyed by
//! [`AttentionBackwardKey`].

mod binder;
mod candidate;
mod estimate;
mod gradients;
mod key;
mod problem;
mod schedule_mapper;
mod strategies;
mod tensors;

pub use candidate::*;
pub use gradients::*;
pub use key::*;
pub use problem::*;
pub use strategies::*;
pub use tensors::*;
