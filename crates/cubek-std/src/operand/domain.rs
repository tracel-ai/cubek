//! Domain-transform layout and stage descriptors ([`FftLayout`], [`FftStageKind`]).

/// Memory layout of complex values read or written by an FFT stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FftLayout {
    /// Real and imaginary parts reside in separate planar buffers.
    Planar,
    /// Real and imaginary parts alternate along adjacent elements of one buffer.
    Interleaved,
}

/// Specific stage within a single-stage, four-step, or packed-real FFT decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FftStageKind {
    /// Single-pass in-cube transform along the full signal axis.
    Direct,
    /// First radix pass of a four-step decomposition.
    FourStepRadix1,
    /// Second radix pass of a four-step decomposition (with twiddle multiplication).
    FourStepRadix2,
    /// Matrix transpose between four-step radix passes.
    FourStepTranspose,
    /// Packs real time-domain input into a half-length complex buffer.
    RealPack,
    /// Post-processes a half-length complex forward FFT into conjugate-symmetric real spectrum.
    RealPost,
    /// Pre-processes a conjugate-symmetric real spectrum before a half-length inverse FFT.
    RealPre,
    /// Unpacks a half-length complex inverse FFT back into real time-domain samples.
    RealUnpack,
}

#[cfg(test)]
mod tests {
    use super::{FftLayout, FftStageKind};

    #[test]
    fn fft_layouts_and_stages_are_distinct() {
        assert_ne!(FftLayout::Planar, FftLayout::Interleaved);
        assert_ne!(FftStageKind::Direct, FftStageKind::FourStepRadix1);
        assert_ne!(FftStageKind::RealPack, FftStageKind::RealUnpack);
    }
}
