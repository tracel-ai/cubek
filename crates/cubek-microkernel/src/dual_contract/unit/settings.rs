use core::num::NonZeroUsize;

/// The query rows a unit owns, and the keys one step of its walk scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitDualContractMicrokernelSettings {
    pub seq_q: NonZeroUsize,
    pub seq_kv: NonZeroUsize,
}

impl UnitDualContractMicrokernelSettings {
    /// The lead: one row a unit against eight keys a step.
    pub const DEFAULT: Self = Self::new(1, 8);

    /// `rows` rows a unit against `keys` keys a step.
    ///
    /// # Panics
    ///
    /// On a count of zero.
    pub const fn new(rows: usize, keys: usize) -> Self {
        Self {
            seq_q: NonZeroUsize::new(rows).unwrap(),
            seq_kv: NonZeroUsize::new(keys).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitDualContractMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "rows={} keys={}", self.seq_q, self.seq_kv)
    }
}
