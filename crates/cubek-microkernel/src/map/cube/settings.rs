use core::num::NonZeroUsize;

/// Target unit-group size and per-unit line count for [`CubeMapMicrokernel`](super::CubeMapMicrokernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMapMicrokernelSettings {
    /// Target units sharing one run: snapped to a power of two, bounded by a cube's unit limit and
    /// the run's line count.
    pub units: NonZeroUsize,
    /// Target lines walked per unit, capped at
    /// [`RunShare::MAX_UNROLLED_LINES`](crate::row_store::RunShare::MAX_UNROLLED_LINES).
    pub lines: NonZeroUsize,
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
    pub const DEFAULT: Self = Self {
        units: NonZeroUsize::new(256).unwrap(),
        lines: NonZeroUsize::new(4).unwrap(),
    };

    /// 256 units, one line each: spreads the same row across four times as many cubes.
    pub const ONE_LINE: Self = Self {
        units: NonZeroUsize::new(256).unwrap(),
        lines: NonZeroUsize::new(1).unwrap(),
    };

    /// 64 units, one line each: spreads a single row across the most cubes.
    pub const SPREAD: Self = Self {
        units: NonZeroUsize::new(64).unwrap(),
        lines: NonZeroUsize::new(1).unwrap(),
    };

    /// 64 units, four lines each: multiple groups per cube across many rows.
    pub const SHORT_RUNS: Self = Self {
        units: NonZeroUsize::new(64).unwrap(),
        lines: NonZeroUsize::new(4).unwrap(),
    };

    /// 64 units, sixteen lines each: multiple groups per cube with longer per-unit walks.
    pub const LONG_RUNS: Self = Self {
        units: NonZeroUsize::new(64).unwrap(),
        lines: NonZeroUsize::new(16).unwrap(),
    };
}

impl core::fmt::Display for CubeMapMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={} lines={}", self.units, self.lines)
    }
}
