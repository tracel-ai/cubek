use core::num::NonZeroUsize;

/// The queries a unit owns, and the keys one step of its walk scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitQueryGradientMicrokernelSettings {
    pub seq_q: NonZeroUsize,
    pub seq_kv: NonZeroUsize,
}

impl UnitQueryGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self::new(1, 8);

    /// The default, then two queries a unit against eight keys, and a query a unit against four
    /// and sixteen.
    pub const LISTED: [Self; 4] = [
        Self::DEFAULT,
        Self::new(2, 8),
        Self::new(1, 4),
        Self::new(1, 16),
    ];

    /// `queries` queries a unit against `keys` keys a step.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn new(queries: usize, keys: usize) -> Self {
        Self {
            seq_q: NonZeroUsize::new(queries).unwrap(),
            seq_kv: NonZeroUsize::new(keys).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitQueryGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "queries={} keys={}", self.seq_q, self.seq_kv)
    }
}
