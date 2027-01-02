//! Pure structural extraction and scope-indexed launch preparation for generic fused
//! `Map* -> Reduce(Monoid) -> Map*` row-reduction stages and trailing-dimension row dot products.

mod compiler;
mod dot;
mod preparer;
mod specs;

pub use dot::RowDotSpecs;
pub use preparer::{
    ENCODED_STORE_NEEDS_CUBE, ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED,
    ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE, RowReducePreparer,
};
pub use specs::RowReduceSpecs;
