//! Sort along one axis of a tensor: every row, one per index of the other dims, sorted by a
//! bitonic network, its values and optionally the positions they came from written out.

mod base;
pub mod kernels;

pub use base::*;

#[cfg(feature = "benchmarks")]
pub mod eval;
