//! Cube-scope staged matmul settings and block-scaled helpers.

mod block_scaled;
mod filler;
mod region;
mod tma_stored;
mod units;
mod wgmma;

#[cfg(test)]
mod tests;

pub use block_scaled::{MATMUL_BLOCK_SCALED_STEP_UNWHOLE, block_scaled_inputs, block_scaled_step};
pub(crate) use block_scaled::{
    StagedShape, block_scaled_hypercube_settings, first_served_block_scaled_hypercube_settings,
};
pub use filler::CubeStagedFillerMatmulRoutineSettings;
pub use region::{CubeStagedRegionMatmulRoutineSettings, MatmulRegionSpec};
pub use tma_stored::CubeStagedTmaStoredMatmulRoutineSettings;
pub use units::CubeStagedMatmulRoutineSettings;
pub(crate) use units::supports_multi_stage;
pub use wgmma::CubeStagedWgmmaMatmulRoutineSettings;
