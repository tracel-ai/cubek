use cubecl::{self as cubecl, CubeType};

/// Origin and logical extents of one cube's output box inside a `[row_count, col_count]` matrix:
/// the box of `box_row_count` by `box_col_count` cells placed at `(row_origin, col_origin)`.
#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expand(derive(Clone))]
pub struct RegionBoxBounds {
    /// First logical row covered by this cube's box.
    pub row_origin: usize,
    /// First logical column covered by this cube's box.
    pub col_origin: usize,
    /// Logical row count of the full output matrix.
    pub row_count: usize,
    /// Logical column count of the full output matrix.
    pub col_count: usize,
    /// Number of rows spanned by this cube's box.
    #[cube(comptime)]
    pub box_row_count: usize,
    /// Number of columns spanned by this cube's box.
    #[cube(comptime)]
    pub box_col_count: usize,
}
