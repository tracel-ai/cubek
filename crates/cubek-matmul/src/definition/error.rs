use cubecl::{
    CubeCount, CubeDim, VectorizationError, client::Client, features::Plane, ir::ElemType,
    server::LaunchError, tile::launch::Decline,
};
use cubek_std::{InvalidConfigError, storage::StorageError};
use std::fmt::{Debug, Display};

/// Errors that can occur during the setup phase of a matmul operation.
#[non_exhaustive]
pub enum MatmulSetupError {
    /// A required hardware or runtime feature is not available.
    Unavailable(MatmulAvailabilityError),

    /// The provided configuration is invalid or rejected by a component.
    InvalidConfig(InvalidConfigError),

    /// No compatible vector size could be found for the given constraints.
    Vectorization(VectorizationError),

    /// An error happened during launch.
    Launch(LaunchError),

    /// A launch found false what its routine prepared: a bug in the routine, never a feature the
    /// device lacks nor a problem the routine refuses.
    Broken(Decline),
}

impl From<LaunchError> for MatmulSetupError {
    fn from(value: LaunchError) -> Self {
        Self::Launch(value)
    }
}

/// Refuse a plane of several units on a device without plane operations.
pub fn require_plane_ops(client: &Client, plane_dim: usize) -> Result<(), MatmulSetupError> {
    if plane_dim > 1 && !client.properties().features.plane.contains(Plane::Ops) {
        return Err(MatmulSetupError::Unavailable(
            MatmulAvailabilityError::PlaneOpsUnavailable,
        ));
    }
    Ok(())
}

/// A specific feature required for matmul is not available in the current runtime or hardware.
pub enum MatmulAvailabilityError {
    /// The requested cube count exceeds what the runtime or hardware supports.
    CubeCountTooBig(CubeCount),

    /// The requested cube dimensions are too large for the current runtime or hardware.
    CubeDimTooBig(CubeDim),

    /// The requested plane dimension is not supported.
    PlaneDimUnsupported { plane_dim: u32 },

    /// The required data types for input or output are not supported.
    TypesUnavailable {
        lhs: ElemType,
        rhs: ElemType,
        output: ElemType,
    },

    /// The required CMMA instruction is not supported for the given element types and shape.
    CmmaInstructionUnavailable {
        lhs: ElemType,
        rhs: ElemType,
        output: ElemType,
        /// The instruction shape, as `(m, n, k)`.
        size: Option<(u32, u32, u32)>,
    },

    /// Impossible to find a supported tile size for the problem.
    TileSizeNotFound,

    /// TMA (Tensor Memory Access) is not available in the runtime.
    TmaUnavailable,

    /// Plane operations like plane_sum are unavailable.
    PlaneOpsUnavailable,

    /// The kernel's shared-memory footprint exceeds the device's per-cube limit.
    SharedMemoryTooBig { requested: usize, available: usize },
}
impl From<MatmulAvailabilityError> for MatmulSetupError {
    fn from(value: MatmulAvailabilityError) -> Self {
        Self::Unavailable(value)
    }
}

impl From<InvalidConfigError> for MatmulSetupError {
    fn from(value: InvalidConfigError) -> Self {
        Self::InvalidConfig(value)
    }
}

impl From<VectorizationError> for MatmulSetupError {
    fn from(value: VectorizationError) -> Self {
        Self::Vectorization(value)
    }
}

/// A launch the tile engine refused past what the device holds is a feature the device lacks, so
/// a caller falls back as it would without the feature; a [`Broken`](Decline::Broken) decline is
/// [`MatmulSetupError::Broken`], kept as it is; any other decline is a configuration the routine
/// cannot run.
impl From<Decline> for MatmulSetupError {
    fn from(decline: Decline) -> Self {
        match decline {
            Decline::CubePastDevice { units, .. } => {
                MatmulAvailabilityError::CubeDimTooBig(CubeDim::new_1d(units)).into()
            }
            Decline::CubeShapePastDevice {
                shape: (x, y, z), ..
            } => MatmulAvailabilityError::CubeDimTooBig(CubeDim::new_3d(x, y, z)).into(),
            Decline::GridPastDevice {
                count: (x, y, z), ..
            } => MatmulAvailabilityError::CubeCountTooBig(CubeCount::new_3d(x, y, z)).into(),
            Decline::SharedMemoryPastDevice { bytes, most } => {
                MatmulAvailabilityError::SharedMemoryTooBig {
                    requested: bytes,
                    available: most,
                }
                .into()
            }
            Decline::PlanesUnavailable => MatmulAvailabilityError::PlaneOpsUnavailable.into(),
            decline if decline.is_broken() => Self::Broken(decline),
            decline => Self::InvalidConfig(Box::new(decline)),
        }
    }
}

impl From<StorageError> for MatmulSetupError {
    fn from(error: StorageError) -> Self {
        match error {
            StorageError::Declined(decline) => Self::from(decline),
            other => Self::InvalidConfig(Box::new(other)),
        }
    }
}

impl Display for MatmulSetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for MatmulSetupError {}

impl Display for MatmulAvailabilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for MatmulAvailabilityError {}

impl Debug for MatmulSetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatmulSetupError::Unavailable(err) => {
                write!(
                    f,
                    "Unable to launch matmul because a required feature is unavailable: {err:?}"
                )
            }
            MatmulSetupError::InvalidConfig(err) => {
                write!(
                    f,
                    "Unable to launch matmul because the config is invalid: {:?}",
                    err.to_string()
                )
            }
            MatmulSetupError::Vectorization(err) => {
                write!(
                    f,
                    "Unable to launch matmul because could not find supported vector size: {err:?}"
                )
            }
            MatmulSetupError::Launch(err) => {
                write!(f, "Unable to launch matmul with err: {err:?}")
            }
            MatmulSetupError::Broken(decline) => {
                write!(f, "Unable to launch matmul because a routine is {decline}")
            }
        }
    }
}

impl Debug for MatmulAvailabilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatmulAvailabilityError::CubeCountTooBig(count) => {
                write!(f, "Cube count too big {count:?}")
            }
            MatmulAvailabilityError::CubeDimTooBig(dim) => {
                write!(f, "Cube dim too big {dim:?}")
            }
            MatmulAvailabilityError::PlaneDimUnsupported { plane_dim } => {
                write!(
                    f,
                    "Plane dimension unsupported: {plane_dim}. Only 32 & 64 are supported."
                )
            }
            MatmulAvailabilityError::TypesUnavailable { lhs, rhs, output } => {
                write!(
                    f,
                    "Types lhs={lhs:?}, rhs={rhs:?} and/or output={output:?} not supported.",
                )
            }
            MatmulAvailabilityError::CmmaInstructionUnavailable {
                lhs,
                rhs,
                output,
                size: Some((m, n, k)),
            } => write!(
                f,
                "Cmma on lhs {lhs:?} rhs {rhs:?} and output {output:?} with shape m={m:?}, n={n:?}, k={k:?} not supported.",
            ),
            MatmulAvailabilityError::CmmaInstructionUnavailable {
                lhs,
                rhs,
                output,
                size: None,
            } => write!(
                f,
                "Cmma on inputs lhs {lhs:?} rhs {rhs:?} and output {output:?} not supported.",
            ),
            MatmulAvailabilityError::TmaUnavailable => {
                write!(f, "TMA is not available.")
            }
            MatmulAvailabilityError::PlaneOpsUnavailable => {
                write!(f, "Plane-wide operations like plane_sum are not available.")
            }
            MatmulAvailabilityError::TileSizeNotFound => {
                write!(f, "No tile size is available for the problem.")
            }
            MatmulAvailabilityError::SharedMemoryTooBig {
                requested,
                available,
            } => write!(
                f,
                "Shared memory budget exceeded: kernel requests {requested} bytes, hardware allows {available} bytes per cube."
            ),
        }
    }
}
