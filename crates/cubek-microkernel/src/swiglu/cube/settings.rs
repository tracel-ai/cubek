use core::num::NonZeroUsize;

/// How many units share a run, and how many lines each of them takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeSwigluMicrokernelSettings {
    /// Units sharing a run, a target, not a demand: snapped to a power of two, no larger than a
    /// cube holds, nor than the run has lines.
    pub units: NonZeroUsize,
    /// A target, not a demand: the lines a unit takes where its run holds that many for each of
    /// its units, at most [`MAX_UNROLLED_LINES`](Self::MAX_UNROLLED_LINES).
    pub lines: NonZeroUsize,
}

impl CubeSwigluMicrokernelSettings {
    /// A run of 256 units, four lines each: a decode step's row of a model's `d_ff` in a few
    /// cubes, each unit with several loads in flight.
    pub const DEFAULT: Self = Self {
        units: NonZeroUsize::new(256).unwrap(),
        lines: NonZeroUsize::new(4).unwrap(),
    };
    /// 256 units, a line each: the same row over four times the cubes.
    pub const ONE_LINE: Self = Self {
        units: NonZeroUsize::new(256).unwrap(),
        lines: NonZeroUsize::new(1).unwrap(),
    };
    /// 64 units, a line each: a decode step's single row over the most cubes.
    pub const SPREAD: Self = Self {
        units: NonZeroUsize::new(64).unwrap(),
        lines: NonZeroUsize::new(1).unwrap(),
    };
    /// 64 units, four lines each: a prompt's rows, several groups a cube.
    pub const SHORT_RUNS: Self = Self {
        units: NonZeroUsize::new(64).unwrap(),
        lines: NonZeroUsize::new(4).unwrap(),
    };
    /// 64 units, sixteen lines each: a prompt's rows, a unit carrying more of its row.
    pub const LONG_RUNS: Self = Self {
        units: NonZeroUsize::new(64).unwrap(),
        lines: NonZeroUsize::new(16).unwrap(),
    };

    /// The most lines one unit unrolls: past it an unrolled walk takes longer to compile than the
    /// launch it serves takes to run, and a longer share is walked in a loop.
    pub const MAX_UNROLLED_LINES: usize = 16;
}

impl core::fmt::Display for CubeSwigluMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={} lines={}", self.units, self.lines)
    }
}
