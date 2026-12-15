//! The sort microkernels, one folder per scope ([`unit`](mod@unit)), and what every one of them
//! shares: the order a row is sorted in ([`sorts_before`]) and the work item they are handed.
//!
//! A row is every position along the sorted axis at one index of the other dims. Each scope sorts
//! its rows by a bitonic network; what tells the scopes apart is where a position lives while the
//! network runs.

use cubecl::tile::Dimension;

mod order;
pub mod unit;
mod work_item;

pub use order::sorts_before;
pub use work_item::SortWorkItem;

/// The rows: every dim of the tensor but the sorted one, projected onto one dimension.
pub const BATCH: Dimension = Dimension(0);
/// The positions of one row, along the sorted axis.
pub const ROW: Dimension = Dimension(1);
