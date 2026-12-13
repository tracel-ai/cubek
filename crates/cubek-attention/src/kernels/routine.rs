//! The routines of the attention: one that writes the attention ([`AttentionRoutine`]), and one
//! that leaves partials for the split-keys merge launched after it ([`PartialAttentionRoutine`]).

use crate::kernels::{
    AttentionBinder, AttentionBlueprint, AttentionPartialSlots, AttentionRoutineProblem,
    AttentionTensors, AttentionWorkspaceArgs, AttentionWorkspaceSlots,
    PlaneSplitKeysMergeAttentionProblem,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::AttentionMicrokernel;
use cubek_std::routine::{Grid, Routine};

/// A routine around microkernel `M`, laying out shared memory as `SM`: it prepares an
/// [`AttentionBlueprint`] and binds its launch on tensors.
///
/// # Assumptions
///
/// The blueprint and the grid a launch binds are what the routine's `prepare` gave for its
/// tensors' problem on their device.
///
/// # Guarantees
///
/// - Every `prepare` declines an empty problem
///   ([`AttentionRoutineProblem::admit_extents`]) and an element its device does not run
///   ([`AttentionRoutineProblem::admit_on`]).
/// - A `prepare` whose launch keeps anything in the workspace declines
///   [`ATTENTION_WORKSPACE_ABSENT`](crate::ATTENTION_WORKSPACE_ABSENT) and
///   [`ATTENTION_WORKSPACE_SHORT`](crate::ATTENTION_WORKSPACE_SHORT) itself, the capacity read off
///   its problem.
/// - [`bind`](Self::bind) launches nothing: it returns the launch, every operand bound, and
///   every decline met before it runs.
pub trait AttentionRoutine<M: AttentionMicrokernel, SM = ()>:
    Routine<Problem = AttentionRoutineProblem, Microkernel = M, Blueprint = AttentionBlueprint<M, SM>>
{
    /// The views of the workspace a launch reads and writes: `()` where it keeps nothing there.
    type Kept;

    /// What a launch of `blueprint` for `problem` keeps in the caller's workspace, counted in slots
    /// and counters rather than bytes, since its bytes and the views [`carve`](Self::carve) cuts
    /// both read the count: nothing unless the routine says otherwise.
    fn workspace_slots(
        _problem: &AttentionRoutineProblem,
        _blueprint: &AttentionBlueprint<M, SM>,
    ) -> AttentionWorkspaceSlots {
        AttentionWorkspaceSlots::Nothing
    }

    /// The views `binder` carves out of the workspace for a launch of `blueprint` for `problem`:
    /// what [`workspace_slots`](Self::workspace_slots) states.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold them.
    fn carve(
        binder: &AttentionBinder,
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> Result<Self::Kept, Decline>;

    /// The launch of the kernel `blueprint` compiles, on `grid`, over `tensors` bound as
    /// `blueprint` states them, keeping in `args` what [`carve`](Self::carve) carved.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    fn bind<'a>(
        tensors: &'a AttentionTensors,
        args: AttentionWorkspaceArgs<Self::Kept>,
        blueprint: AttentionBlueprint<M, SM>,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline>;
}

/// A routine that writes partial attention: the cubes sharing each box of queries walk their own
/// runs of the keys, each leaving its queries' output, unnormalized, and their softmax state in a
/// slot of its own. It writes no output: the split-keys merge launched after it does.
pub trait PartialAttentionRoutine<M: AttentionMicrokernel, SM = ()>:
    AttentionRoutine<M, SM, Kept = AttentionPartialSlots>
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
