use core::num::NonZeroUsize;

/// Target number of units sharing each row in a [`CubeGroupsRowReduceMicrokernel`](super::CubeGroupsRowReduceMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeGroupsRowReduceMicrokernelSettings {
    /// Target unit count per row group; snapped to a power of two, grown to stay within the
    /// unrolled register bound when cube units allow, and bounded by the row's lines and cube
    /// unit limit.
    pub unit_count: NonZeroUsize,
}

impl CubeGroupsRowReduceMicrokernelSettings {
    /// Groups of 256 units.
    pub const DEFAULT: Self = Self::with_unit_count(256);

    /// Target group sizes explored during tuning: 256, 64, 16, and 1.
    pub const TARGETS: [Self; 4] = [
        Self::DEFAULT,
        Self::with_unit_count(64),
        Self::with_unit_count(16),
        Self::with_unit_count(1),
    ];

    /// Builds settings targeting `unit_count` units per row group.
    ///
    /// # Assumptions
    ///
    /// - `unit_count` is at least one.
    ///
    /// # Panics
    ///
    /// Panics if `unit_count` is zero.
    pub const fn with_unit_count(unit_count: usize) -> Self {
        Self {
            unit_count: NonZeroUsize::new(unit_count).unwrap(),
        }
    }
}

impl core::fmt::Display for CubeGroupsRowReduceMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.unit_count)
    }
}
