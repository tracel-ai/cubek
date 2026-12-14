//! The gradients of a block of keys of one key head and of their values, walking the queries of
//! every head of its group that see them, one folder per scope.

pub mod cube;
pub mod hypercube;
pub mod plane;
mod share;
mod sums;
pub mod unit;
