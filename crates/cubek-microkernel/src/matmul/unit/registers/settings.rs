use core::num::NonZeroUsize;

/// The size of the block a unit owns, and how deep one step of its walk reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegistersMatmulMicrokernelSettings {
    /// The block's rows, where its work item tiles them.
    pub rows: NonZeroUsize,
    pub columns: NonZeroUsize,
    pub depth: NonZeroUsize,
}

impl UnitRegistersMatmulMicrokernelSettings {
    pub const DEFAULT: Self = Self {
        rows: NonZeroUsize::new(4).unwrap(),
        columns: NonZeroUsize::new(4).unwrap(),
        depth: NonZeroUsize::new(4).unwrap(),
    };
}

impl core::fmt::Display for UnitRegistersMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "block={}x{}x{}", self.rows, self.columns, self.depth)
    }
}
