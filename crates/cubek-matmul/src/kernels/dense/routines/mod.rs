//! Matmul settings by scope (`unit`, `plane`, `cube`, `hypercube`) and packed tile dequantizer.

mod cube;
mod hypercube;
mod plane;
mod unit;

#[cfg(test)]
mod estimates;
#[cfg(test)]
mod tests;

pub use cube::{
    CubeShuffleMatmulRoutineSettings, CubeShuffleRegionMatmulRoutineSettings,
    CubeStagedFillerMatmulRoutineSettings, CubeStagedIntegerMatmulRoutineSettings,
    CubeStagedMatmulRoutineSettings, CubeStagedRegionMatmulRoutineSettings,
    CubeStagedRegistersMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutineSettings,
    CubeStagedWgmmaMatmulRoutineSettings, LoadingSchedule, MATMUL_BLOCK_SCALED_STEP_UNWHOLE,
    MatmulRegionSpec,
};
pub use hypercube::*;
pub use plane::*;
pub use unit::*;
