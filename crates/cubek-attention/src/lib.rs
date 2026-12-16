//! Declarative FlashAttention (`MHA`, `GQA`, `MQA`, causal, sliding-window, softcap) built on
//! `cubek-compose`.
//!
//! Contains zero custom GPU kernels, Routines, Blueprints, or Partitionings: [`AttentionProblem`]
//! expresses scaled dot-product attention as a [`ProblemComposition`](cubek_compose::ProblemComposition)
//! DAG whose softmax-contraction chain is coupled into a single-pass `OnlineSoftmaxProduct` by
//! `cubek-compose`'s exact algebraic rewrite.

pub mod launch;
pub mod problem;
pub mod scoring;

pub use cubek_compose::{ComposedCandidate, Strategy};
pub use launch::{ATTENTION_SHAPE_MISMATCH, Attention, AttentionTensors};
pub use problem::{AttentionProblem, B, D, DV, G, H_KV, KV, Q};
pub use scoring::{AttentionMask, AttentionScoring};
