use crate::row_store::{ROWS, WIDTH};
use cubecl::tile::Dimension;
use cubek_std::matmul_dimensions::batch_dimension;

/// A row: the dimension the halves are paired along, one row of the gate beside one of the up, and
/// the rows of the product the output feeds.
pub const R: Dimension = ROWS;
/// The half of a fused row, two wide: the gate, then the up. The output does not run along it. The
/// label of the matmul dimensions' first batch, which nothing in this family's space batches over:
/// a label of cubek's, so no dimension it adds to the space a packed matrix binds over can take it.
pub const H: Dimension = batch_dimension(0);
/// The width of a half, which the output takes: the contraction of the product it feeds. A packed
/// store states it as its blocks
/// ([`RowStore::width_dimensions`](crate::row_store::RowStore::width_dimensions)).
pub const D: Dimension = WIDTH;
