//! The causal per-channel convolution over packed sequences: each sequence's rows are a span of
//! the input, the positions before it read from a ring of its own that the same launch advances.

mod base;
mod problem;
mod statement;
mod tensors;

pub use base::*;
pub use problem::*;
pub use statement::*;
pub use tensors::*;
