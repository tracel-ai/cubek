//! The routines of the attention: one that writes the attention ([`AttentionRoutine`]), and one
//! that leaves partials for the split-keys merge launched after it ([`PartialAttentionRoutine`]).

use crate::kernels::{
    AttentionBlueprint, AttentionRoutineProblem, AttentionTensors, AttentionWorkspaceArgs,
    AttentionWorkspaceSlots,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::attention::AttentionMicrokernel;
use cubek_microkernel::split_keys_merge::hypercube::HypercubeMergeShape;
use cubek_std::routine::{Grid, Routine};

/// A routine around microkernel `M`, laying out shared memory as `SM`: it prepares an
/// [`AttentionBlueprint`] and launches it on tensors.
///
/// # Assumptions
///
/// The blueprint and the grid a dispatch launches are what the routine's `prepare` gave for its
/// tensors' problem on their device, and `args` were carved from the tensors' workspace for the
/// slots [`workspace_slots`](Self::workspace_slots) states for them.
///
/// # Guarantees
///
/// A dispatch that errs has launched nothing.
pub trait AttentionRoutine<M: AttentionMicrokernel, SM = ()>:
    Routine<Problem = AttentionRoutineProblem, Microkernel = M, Blueprint = AttentionBlueprint<M, SM>>
{
    /// What a launch of `blueprint` for `problem` keeps in the caller's workspace: nothing unless
    /// the routine says otherwise.
    fn workspace_slots(
        _problem: &AttentionRoutineProblem,
        _blueprint: &AttentionBlueprint<M, SM>,
    ) -> AttentionWorkspaceSlots {
        AttentionWorkspaceSlots::NONE
    }

    /// Launch the kernel `blueprint` compiles, on `grid`, over `tensors` bound as `blueprint`
    /// states them, keeping in `args` what [`workspace_slots`](Self::workspace_slots) states.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared, or where
    /// `args` lack what the routine keeps there.
    fn dispatch(
        tensors: &AttentionTensors,
        args: &AttentionWorkspaceArgs,
        blueprint: AttentionBlueprint<M, SM>,
        grid: Grid,
    ) -> Result<(), Decline>;
}

/// A routine that writes partial attention: the cubes sharing each box of queries walk their own
/// runs of the keys, each leaving its queries' output, unnormalized, and their softmax state in a
/// slot of its own. It writes no output: the split-keys merge launched after it does.
pub trait PartialAttentionRoutine<M: AttentionMicrokernel, SM = ()>:
    AttentionRoutine<M, SM>
{
    /// How the slots `blueprint` leaves for `problem` lie, as the merge reads them.
    fn merge_shape(
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> HypercubeMergeShape;

    /// The width of the lines the slots' outputs are stored at.
    fn slot_width(blueprint: &AttentionBlueprint<M, SM>) -> usize;
}
