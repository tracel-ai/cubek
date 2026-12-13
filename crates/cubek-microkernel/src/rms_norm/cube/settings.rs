use crate::rms_norm::plane::PlaneRmsNormMicrokernelSettings;
use core::num::NonZeroUsize;

/// How many planes a row is split between, and the settings of the plane microkernel each runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRmsNormMicrokernelSettings {
    pub plane: PlaneRmsNormMicrokernelSettings,
    /// Planes a row, a target, not a demand: snapped to a count that divides the row's lines at
    /// the width the operands bind at and leaves every lane a line.
    pub planes: NonZeroUsize,
}

impl CubeRmsNormMicrokernelSettings {
    pub const DEFAULT: Self = Self {
        plane: PlaneRmsNormMicrokernelSettings,
        planes: NonZeroUsize::new(4).unwrap(),
    };
}

impl core::fmt::Display for CubeRmsNormMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={} {}", self.planes, self.plane)
    }
}
