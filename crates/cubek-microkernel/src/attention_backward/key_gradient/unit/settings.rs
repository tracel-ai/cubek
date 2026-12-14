use core::num::NonZeroUsize;

/// The keys a unit owns, and the queries one step of its walk scores them against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKeyGradientMicrokernelSettings {
    pub seq_kv: NonZeroUsize,
    pub seq_q: NonZeroUsize,
}

impl UnitKeyGradientMicrokernelSettings {
    pub const DEFAULT: Self = Self::new(1, 8);

    /// The default, then two keys a unit against eight queries, and a key a unit against four and
    /// sixteen.
    pub const LISTED: [Self; 4] = [
        Self::DEFAULT,
        Self::new(2, 8),
        Self::new(1, 4),
        Self::new(1, 16),
    ];

    /// `keys` keys a unit against `queries` queries a step.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn new(keys: usize, queries: usize) -> Self {
        Self {
            seq_kv: NonZeroUsize::new(keys).unwrap(),
            seq_q: NonZeroUsize::new(queries).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitKeyGradientMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "keys={} queries={}", self.seq_kv, self.seq_q)
    }
}
