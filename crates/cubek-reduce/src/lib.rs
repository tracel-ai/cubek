//! Reduction operations expressed declaratively as [`ProblemComposition`](cubek_compose::ProblemComposition)s
//! over `cubek-compose`.

mod launch;
mod problem;

pub use cubek_compose::Strategy;
pub use launch::{REDUCE_SHAPE_MISMATCH, Reduce};
pub use problem::{ReduceOp, ReduceProblem};
