//! Cube-scope staged matmul settings for two inputs in 8-bit integers.

mod base;
#[cfg(test)]
mod tests;

pub use base::CubeStagedIntegerMatmulRoutineSettings;
