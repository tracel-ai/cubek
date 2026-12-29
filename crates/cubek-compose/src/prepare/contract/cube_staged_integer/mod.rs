//! Cube-scope staged contraction of two inputs in 8-bit integers by packed dot products.

mod base;
mod widths;

pub use base::{CubeStagedIntegerContractPreparer, MATMUL_SLAB_ROW_SCALES_UNFACTORED};
