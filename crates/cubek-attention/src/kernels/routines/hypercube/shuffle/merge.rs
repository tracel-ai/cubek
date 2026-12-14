use crate::kernels::{AttentionSlotsShape, AttentionWorkspaceView, HypercubeMerge};

/// Where a hypercube shuffle's partials meet: what its two routines differ in, each owning the
/// kernel it launches.
///
/// # Assumptions
///
/// `Kept` matches the workspace regions read and written by the routine's kernel under `MERGE`.
///
/// # Guarantees
///
/// `MERGE` selects whether the routine merges on the last cube's arrival or leaves partials for a
/// second launch, and `Kept` carves the matching slots and counters.
pub trait HypercubeShuffleMerge: core::fmt::Debug + Copy + Eq + core::hash::Hash {
    const MERGE: HypercubeMerge;
    /// What a launch merging this way keeps in the workspace.
    type Kept: AttentionWorkspaceView<Shape = AttentionSlotsShape>;
}
