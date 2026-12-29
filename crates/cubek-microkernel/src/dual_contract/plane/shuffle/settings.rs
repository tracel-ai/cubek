use core::num::NonZeroUsize;

/// The rows a plane holds, how many of its units share one key, and how many keys each team
/// reads at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneShuffleDualContractMicrokernelSettings {
    /// Query rows of one head, each held whole in the plane's registers.
    pub seq_q: NonZeroUsize,
    /// Units scoring one key together, each holding its share of the head and value dims: fewer
    /// put more teams beside each other, more hold fewer lines each.
    pub units_per_key: NonZeroUsize,
    /// Keys one team loads before it uses any, so their reads are in flight together.
    pub keys_in_flight: NonZeroUsize,
}

impl PlaneShuffleDualContractMicrokernelSettings {
    /// A decode step's group of four read as rows, two teams of a 32-wide plane, two keys each.
    pub const DEFAULT: Self = Self {
        seq_q: NonZeroUsize::new(4).unwrap(),
        units_per_key: NonZeroUsize::new(16).unwrap(),
        keys_in_flight: NonZeroUsize::new(2).unwrap(),
    };
}

impl core::fmt::Display for PlaneShuffleDualContractMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "shuffle rows={} units_per_key={} keys_in_flight={}",
            self.seq_q, self.units_per_key, self.keys_in_flight
        )
    }
}
