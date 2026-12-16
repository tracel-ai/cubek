//! Declarative SwiGLU and fused SwiGLU FFN operations built on `cubek-compose`.
//!
//! Contains zero custom GPU kernels, Routines, Blueprints, or Partitionings: [`SwigluProblem`] and
//! [`SwigluFfnProblem`] state their mathematics as [`ProblemComposition`](cubek_compose::ProblemComposition)
//! DAGs, and [`Swiglu`] / [`SwigluFfn`] delegate planning, fusion, and execution to
//! [`ComposedOp`](cubek_compose::ComposedOp).

pub mod ffn;
pub mod launch;
pub mod problem;

pub use cubek_compose::{ComposedCandidate, Strategy};
pub use ffn::{K, M, N, O, S, SwigluFfnProblem};
pub use launch::{
    SWIGLU_NON_FLOAT, SWIGLU_ODD_WIDTH, SWIGLU_OUTPUT_MISMATCH, Swiglu, SwigluFfn,
};
pub use problem::{D, H, R, SwigluProblem};
