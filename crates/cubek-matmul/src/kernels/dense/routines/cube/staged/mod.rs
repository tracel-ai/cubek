//! Cube-scope staged matmul settings and block-scaled helpers.

pub mod block_scaled;
mod filler;
mod region;
mod tma_stored;
mod units;
mod wgmma;

#[cfg(test)]
mod tests;

pub use cubek_compose::MATMUL_BLOCK_SCALED_STEP_UNWHOLE;
pub use filler::CubeStagedFillerMatmulRoutineSettings;
pub use region::{CubeStagedRegionMatmulRoutineSettings, MatmulRegionSpec};
pub use tma_stored::CubeStagedTmaStoredMatmulRoutineSettings;
pub use units::CubeStagedMatmulRoutineSettings;
pub use wgmma::CubeStagedWgmmaMatmulRoutineSettings;
