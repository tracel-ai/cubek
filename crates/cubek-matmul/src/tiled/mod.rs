//! Compositional tiled matrix multiplication built directly on `cubek-compose`.

mod launch;
mod problem;

pub use cubek_compose::{ComposedOp, ComposedSink, PlanSettings, Relayout, Strategy as ComposeStrategy};
pub use launch::{MATMUL_SHAPE_MISMATCH, execute_tiled, execute_tiled_with_bias};
pub use problem::{K, M, MatmulProblem, N};
