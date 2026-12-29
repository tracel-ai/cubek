//! Irreducible domain transforms ([`DomainTransformKind`]) that cannot be expressed as a
//! composition of pointwise maps, reductions, contractions, scans, and scatters.

use cubecl::tile::Dimension;
use cubek_std::operand::{FftLayout, FftStageKind};

/// Irreducible transform whose cross-point dependence follows a domain-specific structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DomainTransformKind {
    /// Fast Fourier transform stage along a single dimension.
    Fft {
        /// Whether to compute the inverse transform.
        inverse: bool,
        /// Whether the time-domain input or output is real-valued.
        real: bool,
        /// Stage kind within a direct, four-step, or packed-real FFT decomposition.
        stage: FftStageKind,
        /// Memory layout of complex values read or written by the stage.
        layout: FftLayout,
        /// Dimension transformed by the FFT.
        dim: Dimension,
    },
}
