//! Unified error type for matrix multiplication operations.

use core::fmt::{Display, Formatter};
#[cfg(feature = "tiled")]
use cubecl::tile::launch::Decline;

#[cfg(feature = "multi-level")]
use crate::definition::MatmulSetupError;

/// Error returned by [`Matmul`](crate::Matmul) execution entry points.
#[derive(Debug)]
#[non_exhaustive]
pub enum MatmulError {
    /// Operand memory layout or aliasing is not supported.
    UnsupportedLayout(&'static str),
    /// Tile-DSL routine or kernel launch declined the problem.
    #[cfg(feature = "tiled")]
    Declined(Decline),
    /// Setup or configuration error returned by a matmul backend.
    #[cfg(feature = "multi-level")]
    Setup(MatmulSetupError),
}

impl Display for MatmulError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnsupportedLayout(why) => write!(f, "unsupported matmul layout: {why}"),
            #[cfg(feature = "tiled")]
            Self::Declined(decline) => Display::fmt(decline, f),
            #[cfg(feature = "multi-level")]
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

#[cfg(feature = "multi-level")]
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
            #[cfg(feature = "multi-level")]
            Self::Setup(MatmulSetupError::Broken(_)) => true,
            _ => false,
        }
    }
}
