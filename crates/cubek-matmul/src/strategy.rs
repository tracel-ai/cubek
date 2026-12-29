//! Unified matmul strategy ([`MatmulStrategy`]) and kernel selector ([`MatmulKernel`]).

use core::fmt::{Display, Formatter};
#[cfg(feature = "tiled")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "tiled")]
use crate::kernels::MatmulRoutineSettings;
#[cfg(feature = "multi-level")]
use crate::multi_level;

/// Compatibility alias for [`MatmulStrategy`].
pub type Strategy = MatmulStrategy;

/// Specific tiled kernel family that can be pinned via [`MatmulStrategy::Specific`].
#[cfg(feature = "tiled")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatmulKernel {
    /// Unit-level register-blocked matmul (floor routine serving any float shape on any device).
    UnitRegisters,
    /// Unit-level whole-`K` matmul for devices without fixed subgroup width.
    UnitWholeK,
    /// Plane-level shuffle matmul for few-rows float or packed products.
    #[serde(alias = "PlaneFold")]
    PlaneShuffle,
    /// Cube-level shuffle matmul splitting `K` across planes for few-rows products.
    CubeShuffle,
    /// Cube-level staged matmul over shared memory.
    CubeStaged,
    /// Cube-level staged matmul with dedicated TMA filling planes.
    CubeStagedFiller,
    /// Cube-level staged matmul storing each output box via TMA.
    CubeStagedTmaStored,
    /// Cube-level staged matmul using plane-group MMA (`wgmma`).
    CubeStagedWgmma,
    /// Cube-level staged matmul contracting in each unit's registers, for devices without a matrix
    /// instruction.
    CubeStagedRegisters,
    /// Cube-level staged matmul of two inputs packed in 8-bit integers, multiplied with the packed
    /// integer dot product, for devices without a matrix instruction.
    CubeStagedInteger,
    /// Hypercube last-arrival matmul sharing output boxes across cubes (requires `MatmulWorkspace`).
    HypercubeLastArrival,
    /// Few-rows packed hypercube shuffle last-arrival matmul sharing K across cubes (requires
    /// `MatmulWorkspace`).
    HypercubeShuffleLastArrival,
    /// Hardware block-scaled tensor cores (NVFP4/MXFP4/MXFP8) on two packed inputs.
    #[serde(alias = "Nvfp4TensorCores")]
    BlockScaledTensorCores,
}

#[cfg(feature = "tiled")]
impl Display for MatmulKernel {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnitRegisters => f.write_str("unit_registers"),
            Self::UnitWholeK => f.write_str("unit_whole_k"),
            Self::PlaneShuffle => f.write_str("plane_shuffle"),
            Self::CubeShuffle => f.write_str("cube_shuffle"),
            Self::CubeStaged => f.write_str("cube_staged"),
            Self::CubeStagedFiller => f.write_str("cube_staged_filler"),
            Self::CubeStagedTmaStored => f.write_str("cube_staged_tma_stored"),
            Self::CubeStagedWgmma => f.write_str("cube_staged_wgmma"),
            Self::CubeStagedRegisters => f.write_str("cube_staged_registers"),
            Self::CubeStagedInteger => f.write_str("cube_staged_integer"),
            Self::HypercubeLastArrival => f.write_str("hypercube_last_arrival"),
            Self::HypercubeShuffleLastArrival => f.write_str("hypercube_shuffle_last_arrival"),
            Self::BlockScaledTensorCores => f.write_str("block_scaled_tensor_cores"),
        }
    }
}

/// How [`Matmul`](crate::Matmul) selects and configures its kernel.
#[derive(Clone, Default)]
pub enum MatmulStrategy {
    /// Heuristic selection with automatic fallback to the universal floor routine.
    #[default]
    Heuristic,
    /// Pin a specific tiled kernel family (first serving configuration).
    #[cfg(feature = "tiled")]
    Specific(MatmulKernel),
    /// Run a specific tiled routine configuration (e.g., an autotune winner).
    #[cfg(feature = "tiled")]
    Configured(MatmulRoutineSettings),
    /// Run a multi-level (batch/global/stage/tile) matmul strategy.
    #[cfg(feature = "multi-level")]
    MultiLevel(multi_level::Strategy),
}

#[cfg(feature = "tiled")]
impl From<MatmulKernel> for MatmulStrategy {
    fn from(kernel: MatmulKernel) -> Self {
        Self::Specific(kernel)
    }
}

#[cfg(feature = "tiled")]
impl From<MatmulRoutineSettings> for MatmulStrategy {
    fn from(settings: MatmulRoutineSettings) -> Self {
        Self::Configured(settings)
    }
}

#[cfg(feature = "multi-level")]
impl From<multi_level::Strategy> for MatmulStrategy {
    fn from(strategy: multi_level::Strategy) -> Self {
        Self::MultiLevel(strategy)
    }
}

impl Display for MatmulStrategy {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Heuristic => f.write_str("matmul_heuristic"),
            #[cfg(feature = "tiled")]
            Self::Specific(kernel) => write!(f, "matmul_{kernel}"),
            #[cfg(feature = "tiled")]
            Self::Configured(settings) => Display::fmt(settings, f),
            #[cfg(feature = "multi-level")]
            Self::MultiLevel(strategy) => Display::fmt(strategy, f),
        }
    }
}
