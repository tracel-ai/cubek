use core::num::NonZeroUsize;

/// How the units of one plane are laid out over the plane's share of the box: `along_m` units along
/// `m` by `along_n` along `n`, the plane as wide as they are many.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatmulUnitLayout {
    pub along_m: NonZeroUsize,
    pub along_n: NonZeroUsize,
}

impl MatmulUnitLayout {
    /// `along_m × along_n` units.
    ///
    /// # Assumptions
    ///
    /// - `along_m` and `along_n` are each at least one.
    ///
    /// # Panics
    ///
    /// Where `along_m` or `along_n` is zero.
    pub const fn new(along_m: usize, along_n: usize) -> Self {
        Self {
            along_m: NonZeroUsize::new(along_m).expect("a layout holds at least one unit along m"),
            along_n: NonZeroUsize::new(along_n).expect("a layout holds at least one unit along n"),
        }
    }

    /// The units one plane holds.
    pub fn count(&self) -> usize {
        self.along_m.get() * self.along_n.get()
    }
}

impl core::fmt::Display for MatmulUnitLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}x{}", self.along_m, self.along_n)
    }
}
