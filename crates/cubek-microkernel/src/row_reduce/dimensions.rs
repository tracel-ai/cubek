use crate::row_store::{ROWS, WIDTH};
use cubecl::tile::Dimension;
use cubek_std::matmul_dimensions::batch_dimension;

/// Row dimension along which reductions run independently.
pub const R: Dimension = ROWS;

/// Reduced innermost dimension spanned by each row.
///
/// Under a packed store, this dimension is split into blocks via
/// [`RowStore::width_dimensions`](crate::row_store::RowStore::width_dimensions).
pub const D: Dimension = WIDTH;

/// Batch dimension separating independent groups of rows.
pub const B: Dimension = batch_dimension(0);
