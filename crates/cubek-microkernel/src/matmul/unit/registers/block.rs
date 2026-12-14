use core::num::NonZeroUsize;

/// The block of the output one unit owns, and how deep one step of its walk through `K` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRegistersBlock {
    /// Rows of the output the block holds.
    pub rows: NonZeroUsize,
    /// Columns of the output the block holds.
    pub columns: NonZeroUsize,
    /// Elements of `K` one step reads.
    pub depth: NonZeroUsize,
}
