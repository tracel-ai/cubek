use core::num::NonZeroUsize;

/// How many units a row is shared by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeGroupsRmsNormMicrokernelSettings {
    /// Units sharing a row, a target, not a demand: snapped to a power of two, grown to keep each
    /// unit's share of the row within its registers, and bounded by the row's lines and a cube's
    /// units.
    pub units: NonZeroUsize,
}

impl CubeGroupsRmsNormMicrokernelSettings {
    /// Groups of 256 units.
    pub const DEFAULT: Self = Self::with_units(256);

    /// The targets a round times: the default, then groups of fewer units, down to a unit a row,
    /// what a prompt's many rows want, each short enough for few units to hold.
    pub const TARGETS: [Self; 4] = [
        Self::DEFAULT,
        Self::with_units(64),
        Self::with_units(16),
        Self::with_units(1),
    ];

    /// Groups of `units` units.
    ///
    /// # Assumptions
    ///
    /// - `units` is at least one.
    ///
    /// # Panics
    ///
    /// Where `units` is zero, against its Assumption.
    pub const fn with_units(units: usize) -> Self {
        Self {
            units: NonZeroUsize::new(units).unwrap(),
        }
    }
}

impl core::fmt::Display for CubeGroupsRmsNormMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.units)
    }
}
