//! Microkernels launched on their own, for tests: the problem exactly the microkernel's, so a test
//! checks what a microkernel computes with no routine around it.
//!
//! What a launch needs that a microkernel does not state (the partitioning, the stages, the cubes)
//! is set here to the least that runs it. The operands' widths are the microkernel's to state
//! ([`Lines`]) or its case's: a launch binds them one element a line, and again as wide as the
//! microkernel's accesses admit. A routine's choices are its own tests'.

#[cfg(feature = "dual-contract")]
pub mod dual_contract;
#[cfg(feature = "dual-contract-grad")]
pub mod dual_contract_grad;
#[cfg(any(feature = "matmul", feature = "map", feature = "row-reduce"))]
mod lines;
#[cfg(feature = "map")]
pub mod map;
#[cfg(feature = "map")]
pub mod map_generate;
#[cfg(feature = "map")]
pub mod map_region;
#[cfg(feature = "matmul")]
pub mod matmul;
#[cfg(feature = "online-softmax-merge")]
pub mod online_softmax_merge;
#[cfg(any(feature = "map", feature = "row-reduce"))]
mod row_batch;
#[cfg(feature = "row-reduce")]
pub mod row_dot;
#[cfg(feature = "row-reduce")]
pub mod row_reduce;
#[cfg(feature = "window-reduce")]
mod window;
#[cfg(feature = "window-reduce")]
pub mod window_reduce;

#[cfg(any(feature = "matmul", feature = "map", feature = "row-reduce"))]
pub use lines::Lines;
#[cfg(any(feature = "map", feature = "row-reduce"))]
pub use row_batch::RowBatch;
#[cfg(feature = "window-reduce")]
pub use window::{Channels, WindowDimension};
