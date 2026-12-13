//! The float product's seam: the one problem every matmul routine reads, how a launch reads it,
//! the tensors, blueprint and routine trait, and the routines by scope in `routines`. A packed
//! input no routine reads is decoded ahead of one by [`PlaneDequantizeMatmulRoutine`].

mod binding;
mod blueprint;
mod cube_order;
mod inputs;
mod launch;
mod output;
mod partitioning;
mod problem;
mod routines;
mod tensors;
mod view;
mod workspace;

pub use binding::*;
pub use blueprint::*;
pub use cube_order::*;
pub use inputs::*;
pub use launch::*;
pub use output::*;
pub use partitioning::*;
pub use problem::*;
pub use routines::*;
pub use tensors::*;
pub use view::*;
pub use workspace::*;

#[cfg(test)]
pub(crate) use routines::{Format, Preparer, ROWS, every_routine, machines, pairings, product};
