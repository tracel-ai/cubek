//! Cube-scope matmul settings.

mod shuffle;
pub mod staged;
mod staged_registers;

pub use shuffle::*;
pub use staged::{
    CubeStagedFillerMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    CubeStagedRegionMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutineSettings,
    CubeStagedWgmmaMatmulRoutineSettings, MATMUL_BLOCK_SCALED_STEP_UNWHOLE, MatmulRegionSpec,
};
pub use staged_registers::CubeStagedRegistersMatmulRoutineSettings;
