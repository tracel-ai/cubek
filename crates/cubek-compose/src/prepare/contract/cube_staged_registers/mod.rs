//! Cube-scope staged contraction whose units contract in their registers.

mod base;
mod widths;

pub use base::CubeStagedRegistersContractPreparer;
pub use widths::{MATMUL_RUNS_WITHIN_A_STEP, MATMUL_WORDS_SPLIT};
