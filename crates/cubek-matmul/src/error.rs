//! Unified error type for matrix multiplication operations.

use core::fmt::{Display, Formatter};
use cubecl::ir::ElemType;
#[cfg(feature = "tiled")]
use cubecl::tile::launch::Decline;

use crate::definition::MatmulSetupError;

/// Error returned by [`Matmul`](crate::Matmul) execution entry points.
#[derive(Debug)]
#[non_exhaustive]
pub enum MatmulError {
    /// Contraction extents along `k` did not match between `lhs` and `rhs`.
    ContractionMismatch { lhs_k: usize, rhs_k: usize },
    /// Batch dimensions of `lhs` and `rhs` could not be broadcast together.
    BatchBroadcastMismatch { lhs_rank: usize, rhs_rank: usize },
    /// Output tensor shape did not match the expected matmul output shape.
    OutputShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// Operand element type is not supported by the requested strategy or device.
    UnsupportedElement(ElemType),
    /// Operand memory layout or aliasing is not supported.
    UnsupportedLayout(&'static str),
    /// Index table shape, dtype, or batch compatibility is invalid.
    InvalidIndexTable(&'static str),
    /// Tile-DSL routine or kernel launch declined the problem.
    #[cfg(feature = "tiled")]
    Declined(Decline),
    /// Multi-level or legacy setup error.
    Setup(MatmulSetupError),
}

impl Display for MatmulError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ContractionMismatch { lhs_k, rhs_k } => {
                write!(
                    f,
                    "matmul contraction mismatch: lhs k={lhs_k}, rhs k={rhs_k}"
                )
            }
            Self::BatchBroadcastMismatch { lhs_rank, rhs_rank } => {
                write!(
                    f,
                    "matmul batch broadcast mismatch: lhs rank={lhs_rank}, rhs rank={rhs_rank}"
                )
            }
            Self::OutputShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "matmul output shape mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::UnsupportedElement(elem) => write!(f, "unsupported matmul element: {elem}"),
            Self::UnsupportedLayout(why) => write!(f, "unsupported matmul layout: {why}"),
            Self::InvalidIndexTable(why) => write!(f, "invalid matmul index table: {why}"),
            #[cfg(feature = "tiled")]
            Self::Declined(decline) => Display::fmt(decline, f),
            Self::Setup(err) => Display::fmt(err, f),
        }
    }
}

impl std::error::Error for MatmulError {}

#[cfg(feature = "tiled")]
impl From<Decline> for MatmulError {
    fn from(decline: Decline) -> Self {
        Self::Declined(decline)
    }
}

impl From<MatmulSetupError> for MatmulError {
    fn from(err: MatmulSetupError) -> Self {
        Self::Setup(err)
    }
}

impl MatmulError {
    /// Whether this error represents a broken internal invariant rather than a domain or hardware
    /// refusal.
    pub fn is_broken(&self) -> bool {
        match self {
            #[cfg(feature = "tiled")]
            Self::Declined(decline) => decline.is_broken(),
            Self::Setup(MatmulSetupError::Broken(_)) => true,
            _ => false,
        }
    }
}
