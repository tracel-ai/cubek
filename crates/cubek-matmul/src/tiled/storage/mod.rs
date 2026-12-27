//! Storing a tensor in storage tiles, and laying it back out.
//!
//! Pure tile-DSL storage relayout lives in [`cubek_std::storage`]; this module re-exports the
//! storage partitioning types alongside the matmul-specific tile queries and relayout entry points.

mod query;

pub use cubek_std::storage::{Dimension, StorageLevels, StoragePartitioning, StoredValues};
pub use query::{
    StoredStatement, empty, matrix_storage, stored_tile, stored_tile_for_k, tile, tile_order_on,
    tile_words, untile, untile_into,
};
