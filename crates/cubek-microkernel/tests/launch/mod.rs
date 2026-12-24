//! Microkernels launched on their own, for tests: the problem exactly the microkernel's, so a test
//! checks what a microkernel computes with no routine around it.
//!
//! What a launch needs that a microkernel does not state (the partitioning, the stages, the cubes)
//! is set here to the least that runs it. The operands' widths are the microkernel's to state
//! ([`Lines`]) or its case's: a launch binds them one element a line, and again as wide as the
//! microkernel's accesses admit. A routine's choices are its own tests'.

#[cfg(feature = "attention")]
pub mod attention;
#[cfg(feature = "attention-backward")]
pub mod attention_backward;
#[cfg(feature = "interpolate")]
pub mod interpolate;
#[cfg(any(
    feature = "matmul",
    feature = "map",
    feature = "row-reduce",
    feature = "swiglu"
))]
mod lines;
#[cfg(feature = "map")]
pub mod map;
#[cfg(feature = "matmul")]
pub mod matmul;
#[cfg(feature = "random")]
pub mod random;
#[cfg(any(feature = "map", feature = "row-reduce", feature = "swiglu"))]
mod row_batch;
#[cfg(feature = "row-reduce")]
pub mod row_reduce;
#[cfg(feature = "split-keys-merge")]
pub mod split_keys_merge;
#[cfg(feature = "swiglu")]
pub mod swiglu;
#[cfg(any(feature = "window-reduce", feature = "interpolate"))]
mod window;
#[cfg(feature = "window-reduce")]
pub mod window_reduce;

#[cfg(any(
    feature = "matmul",
    feature = "map",
    feature = "row-reduce",
    feature = "swiglu"
))]
pub use lines::Lines;
#[cfg(any(feature = "map", feature = "row-reduce", feature = "swiglu"))]
pub use row_batch::RowBatch;
#[cfg(any(feature = "window-reduce", feature = "interpolate"))]
pub use window::{Channels, WindowDimension};
