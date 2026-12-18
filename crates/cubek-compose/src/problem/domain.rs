//! Irreducible domain transforms ([`DomainTransformKind`]) that cannot be expressed as a
//! composition of pointwise maps, reductions, contractions, scans, and scatters.

use cubecl::tile::Dimension;

/// Irreducible transform whose cross-point dependence follows a domain-specific structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DomainTransformKind {
    /// Fast Fourier transform along a single dimension.
    Fft {
        /// Whether to compute the inverse transform.
        inverse: bool,
        /// Whether the time-domain input or output is real-valued.
        real: bool,
        /// Whether complex components are stored interleaved along adjacent elements.
        interleaved: bool,
        /// Dimension transformed by the FFT.
        dim: Dimension,
    },
}
