//! Declarative FlashAttention backward pass (`dQ`, `dK`, `dV`) built on `cubek-compose`.
//!
//! Contains zero custom GPU kernels, Routines, Blueprints, or Partitionings:
//! [`AttentionBackwardProblem`] expresses the backward equations as a
//! [`ProblemComposition`](cubek_compose::ProblemComposition) DAG over one shared `Space`.

pub mod launch;
pub mod problem;

pub use cubek_compose::Strategy;
pub use launch::{
    ATTENTION_BACKWARD_SHAPE_MISMATCH, AttentionBackward, AttentionBackwardGradients,
    AttentionBackwardTensors,
};
pub use problem::{AttentionBackwardProblem, B, D, DV, H, KV, Q};
