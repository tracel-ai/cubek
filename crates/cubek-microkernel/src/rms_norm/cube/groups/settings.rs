use core::num::NonZeroUsize;

/// How many units a row is shared by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitGroupRmsNormMicrokernelSettings {
    /// Units sharing a row, a target, not a demand: snapped to a power of two, grown to keep each
    /// unit's share of the row within its registers, and bounded by the row's lines and a cube's
    /// units.
    pub units: NonZeroUsize,
}

impl UnitGroupRmsNormMicrokernelSettings {
    pub const DEFAULT: Self = Self::with_units(256);

    /// Groups of `units` units.
    ///
    /// # Panics
    ///
    /// On no units.
    pub const fn with_units(units: usize) -> Self {
        Self {
            units: NonZeroUsize::new(units).unwrap(),
        }
    }
}

impl core::fmt::Display for UnitGroupRmsNormMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.units)
    }
}
