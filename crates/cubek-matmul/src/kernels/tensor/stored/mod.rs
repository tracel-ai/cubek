//! A stored operand bound as one tile: float values, 8-bit floats under contraction-constant
//! scales, or packed words under block scales and an optional per-tensor scale.

mod base;
mod bind;
mod ingest;
mod tma;
mod view;

pub use base::{
    PACKED_BATCH_UNREAD, PACKED_NOT_ONE_MATRIX_IN_ROWS, PACKED_STACK_UNREAD,
    SCALES_NOT_ALONG_WORDS, STORED_TILES_UNREAD, StoredRead, StoredTensor, StoredTiles,
    max_block_scale_exp,
};
