//! Declarative RMSNorm and fused Add+RMSNorm operations built on `cubek-compose`.
//!
//! Contains zero custom GPU kernels, Routines, Blueprints, or Partitionings: [`RmsNormProblem`]
//! states its mathematics as a [`ProblemComposition`](cubek_compose::ProblemComposition) DAG, and
//! [`RmsNorm`] delegates planning, algebraic fusion, and launch to
//! [`ComposedOp`](cubek_compose::ComposedOp).

pub mod launch;
pub mod problem;

pub use cubek_compose::{ComposedCandidate, Strategy};
pub use launch::{
    AddRmsNormTensors, RMS_NORM_NON_FLOAT, RMS_NORM_OUTPUT_LAYOUT_UNSUPPORTED,
    RMS_NORM_SHAPE_MISMATCH, RmsNorm,
};
pub use problem::{D, R, RmsNormProblem, WeightRows};
