//! The sort routines on the tile stack: each places a sort microkernel
//! (`cubek_microkernel::sort`) over the rows of a tensor and launches it. The problem, its tensors
//! and their binding, the selector, and the routines, one folder per scope.

mod launch;
mod problem;
mod routines;
mod select;
mod strategy;

pub use launch::*;
pub use problem::*;
pub use routines::*;
pub use select::select;
pub use strategy::*;
