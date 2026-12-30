//! Pure structural extraction, partitioning, ragged-grid compaction, and launch preparation for
//! forward streaming dual-contraction stages.

mod packed_grid;
mod partitioning;
mod preparer;
mod specs;

pub use packed_grid::PackedQueryGrid;
pub use preparer::DualContractPreparer;
pub use specs::{
    DUAL_CONTRACT_CUBES_UNMET, DUAL_CONTRACT_EXTENT_EMPTY, DUAL_CONTRACT_ONE_CUBE,
    DUAL_CONTRACT_PACKED_QUERIES_UNREAD, DUAL_CONTRACT_PACKED_UNREAD,
    DUAL_CONTRACT_STAGED_FIXUP_UNREAD, DUAL_CONTRACT_STAGED_PACKED_TRANSPOSED,
    DUAL_CONTRACT_STREAM_SCORE_RUNS, DUAL_CONTRACT_STREAM_UNSIZED,
    DUAL_CONTRACT_WORD_ALIGNMENT_UNMET, DUAL_CONTRACT_WORKSPACE_ABSENT,
    DUAL_CONTRACT_WORKSPACE_PAST_DEVICE, DUAL_CONTRACT_WORKSPACE_SHORT, DualContractSpecs,
};
