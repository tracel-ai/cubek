use crate::row_reduce::plane::PlaneRowReduceMicrokernelSettings;
use core::num::NonZeroUsize;

/// How many planes a row is split between, and the settings of the plane microkernel each runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRowReduceMicrokernelSettings {
    /// Settings of the plane microkernel each plane executes.
    pub plane: PlaneRowReduceMicrokernelSettings,
    /// Target number of planes splitting a row; snapped to a divisor of the row's lines leaving
    /// every lane at least one line.
    pub planes: NonZeroUsize,
}

impl CubeRowReduceMicrokernelSettings {
    /// Four planes per row.
    pub const DEFAULT: Self = Self::with_planes(4);

    /// Target plane counts explored during tuning: four, two, eight, and sixteen.
    pub const TARGETS: [Self; 4] = [
        Self::DEFAULT,
        Self::with_planes(2),
        Self::with_planes(8),
        Self::with_planes(16),
    ];

    /// Builds settings targeting `planes` planes per row.
    ///
    /// # Assumptions
    ///
    /// - `planes` is at least one.
    ///
    /// # Panics
    ///
    /// Panics if `planes` is zero.
    const fn with_planes(planes: usize) -> Self {
        Self {
            plane: PlaneRowReduceMicrokernelSettings,
            planes: NonZeroUsize::new(planes).unwrap(),
        }
    }
}

impl core::fmt::Display for CubeRowReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "planes={}", self.planes)
    }
}
