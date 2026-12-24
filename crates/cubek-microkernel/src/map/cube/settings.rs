use core::num::NonZeroUsize;

/// Target unit-group size and per-unit line count for [`CubeMapMicrokernel`](super::CubeMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMapMicrokernelSettings {
    /// Target units sharing one run: snapped to a power of two, bounded by a cube's unit limit and
    /// the run's line count.
    pub unit_count: NonZeroUsize,
    /// Target lines walked per unit, capped at
    /// [`RunShare::MAX_UNROLLED_LINES`](crate::row_store::RunShare::MAX_UNROLLED_LINES).
    pub line_count: NonZeroUsize,
}

impl CubeMapMicrokernelSettings {
    /// Candidate targets timed during tuning.
    pub const TARGETS: [Self; 5] = [
        Self::DEFAULT,
        Self::ONE_LINE,
        Self::SPREAD,
        Self::SHORT_RUNS,
        Self::LONG_RUNS,
    ];

    /// 256 units, four lines each: few cubes per wide row with several loads in flight per unit.
    pub const DEFAULT: Self = Self::with_unit_and_line_counts(256, 4);

    /// 256 units, one line each: spreads the same row across four times as many cubes.
    pub const ONE_LINE: Self = Self::with_unit_and_line_counts(256, 1);

    /// 64 units, one line each: spreads a single row across the most cubes.
    pub const SPREAD: Self = Self::with_unit_and_line_counts(64, 1);

    /// 64 units, four lines each: multiple groups per cube across many rows.
    pub const SHORT_RUNS: Self = Self::with_unit_and_line_counts(64, 4);

    /// 64 units, sixteen lines each: multiple groups per cube with longer per-unit walks.
    pub const LONG_RUNS: Self = Self::with_unit_and_line_counts(64, 16);

    /// Builds settings targeting `unit_count` units per group and `line_count` lines per unit.
    ///
    /// # Assumptions
    ///
    /// - `unit_count` and `line_count` are at least one.
    ///
    /// # Panics
    ///
    /// Panics if either count is zero.
    pub const fn with_unit_and_line_counts(unit_count: usize, line_count: usize) -> Self {
        Self {
            unit_count: NonZeroUsize::new(unit_count).unwrap(),
            line_count: NonZeroUsize::new(line_count).unwrap(),
        }
    }
}

impl core::fmt::Display for CubeMapMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={} lines={}", self.unit_count, self.line_count)
    }
}
