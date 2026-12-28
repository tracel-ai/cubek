use crate::radix_top_k::cube::CubeRadixTopKMicrokernelSettings;

/// Tunable settings for [`HypercubeRadixTopKMicrokernel`](super::HypercubeRadixTopKMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeRadixTopKMicrokernelSettings {
    /// Per-cube radix top-`k` settings shared by slice selection and the last-arriving merge.
    pub cube: CubeRadixTopKMicrokernelSettings,
}

impl HypercubeRadixTopKMicrokernelSettings {
    /// Baseline hypercube radix top-`k` settings (`256` units per cube, `256` shared rank cap).
    pub const DEFAULT: Self = Self {
        cube: CubeRadixTopKMicrokernelSettings::DEFAULT,
    };
}

impl Default for HypercubeRadixTopKMicrokernelSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl core::fmt::Display for HypercubeRadixTopKMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "hypercube({})", self.cube)
    }
}
