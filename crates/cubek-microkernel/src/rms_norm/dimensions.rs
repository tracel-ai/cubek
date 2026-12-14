use crate::row_store::{ROWS, WIDTH};
use cubecl::tile::Dimension;
use cubek_std::matmul_dimensions::batch_dimension;

/// A row: the dimension the norm is taken independently along, the rows of the product it feeds.
pub const R: Dimension = ROWS;
/// The normalized dim, which every row spans and the weight runs along: the contraction of the
/// product it feeds. A packed store states it as its blocks
/// ([`RowStore::width_dimensions`](crate::row_store::RowStore::width_dimensions)).
pub const D: Dimension = WIDTH;
/// The batch the rows come in: each entry's rows lie at their own stride from the last entry's.
pub const B: Dimension = batch_dimension(0);
