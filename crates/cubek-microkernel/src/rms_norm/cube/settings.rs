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
    /// Four planes a row.
    pub const DEFAULT: Self = Self::with_planes(4);

    /// The targets a round times: four planes a row, then two, eight and sixteen.
    pub const TARGETS: [Self; 4] = [
        Self::DEFAULT,
        Self::with_planes(2),
        Self::with_planes(8),
        Self::with_planes(16),
    ];

    /// `planes` planes a row.
    ///
    /// # Assumptions
    ///
    /// - `planes` is at least one.
    ///
    /// # Panics
    ///
    /// Where `planes` is zero, against its Assumption.
    const fn with_planes(planes: usize) -> Self {
        Self {
            plane: PlaneRmsNormMicrokernelSettings,
            planes: NonZeroUsize::new(planes).unwrap(),
        }
    }
}

/// Its planes: the plane microkernel has no knob.
impl core::fmt::Display for CubeRmsNormMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={}", self.planes)
    }
}
