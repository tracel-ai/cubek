//! Partial attention routines: each writes per-split partials into the caller's workspace for
//! the split-keys merge launched after it.

use crate::kernels::{
    AttentionBlueprint, AttentionRoutine, AttentionRoutineProblem,
    PartialSlotsAttentionWorkspaceView, PlaneSplitKeysMergeAttentionProblem,
};
use cubek_microkernel::dual_contract::DualContractMicrokernel;

/// A routine that writes partial attention: the cubes sharing each box of queries walk their own
/// runs of the keys, each leaving its queries' output, unnormalized, and their softmax state in a
/// slot of its own. It writes no output: the split-keys merge launched after it does.
///
/// # Assumptions
///
/// `blueprint` is what the routine's `prepare` produced for `problem`.
///
/// # Guarantees
///
/// - [`merge_problem`](Self::merge_problem) describes the exact split slots written by a launch of
///   `blueprint` for `problem`.
/// - [`slot_width`](Self::slot_width) equals the vector width at which the split-keys merge reads
///   `slot_out`, dividing `value_dim_count`.
pub trait PartialAttentionRoutine<M: DualContractMicrokernel, SM = ()>:
    AttentionRoutine<M, SM, Kept = PartialSlotsAttentionWorkspaceView>
{
    /// The merge of the slots `blueprint` leaves for `problem`, as the split-keys merge reads
    /// them.
    fn merge_problem(
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> PlaneSplitKeysMergeAttentionProblem;

    /// The width of the lines the slots' outputs are stored at.
    fn slot_width(blueprint: &AttentionBlueprint<M, SM>) -> usize;
}
