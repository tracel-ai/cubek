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

    /// Half the default's rows and columns: fewer registers, each read reused less.
    pub const HALF: Self = Self {
        rows: NonZeroUsize::new(2).unwrap(),
        columns: NonZeroUsize::new(2).unwrap(),
        ..Self::DEFAULT
    };

    /// Twice the default's rows.
    pub const DOUBLE_ROWS: Self = Self {
        rows: NonZeroUsize::new(8).unwrap(),
        ..Self::DEFAULT
    };

    /// Twice the default's columns.
    pub const DOUBLE_COLUMNS: Self = Self {
        columns: NonZeroUsize::new(8).unwrap(),
        ..Self::DEFAULT
    };

    /// The default block, then a smaller one and the two that double it along one dimension: a
    /// larger block reuses each read more and holds more registers.
    pub const RACED: [Self; 4] = [
        Self::DEFAULT,
        Self::HALF,
        Self::DOUBLE_ROWS,
        Self::DOUBLE_COLUMNS,
    ];
}

impl core::fmt::Display for UnitRegistersMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "block={}x{}x{}", self.rows, self.columns, self.depth)
    }
}
