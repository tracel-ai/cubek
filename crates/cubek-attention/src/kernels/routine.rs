//! The attention routine trait ([`AttentionRoutine`]).

use crate::kernels::{
    AttentionBinder, AttentionBlueprint, AttentionRoutineProblem, AttentionWorkspaceArgs,
    AttentionWorkspaceView,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::dual_contract::DualContractMicrokernel;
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
///   its problem, for the bytes its [`kept_shape`](Self::kept_shape) counts.
/// - [`bind`](Self::bind) launches nothing: it returns the launch, every operand bound, and
///   every decline met before it runs.
pub trait AttentionRoutine<M: DualContractMicrokernel, SM = ()>:
    Routine<Problem = AttentionRoutineProblem, Microkernel = M, Blueprint = AttentionBlueprint<M, SM>>
{
    /// The views of the workspace a launch reads and writes:
    /// [`EmptyAttentionWorkspaceView`](crate::kernels::EmptyAttentionWorkspaceView) where it keeps
    /// nothing there.
    type Kept: AttentionWorkspaceView;

    /// What the views a launch of `blueprint` for `problem` keeps are counted from: the bytes its
    /// preparation checks and the views carved for its bind both read it.
    fn kept_shape(
        problem: &AttentionRoutineProblem,
        blueprint: &AttentionBlueprint<M, SM>,
    ) -> <Self::Kept as AttentionWorkspaceView>::Shape;

    /// The launch of the kernel `blueprint` compiles, on `grid`, over the tensors `binder` binds
    /// as `blueprint` states them, keeping in `args` the views carved for its
    /// [`kept_shape`](Self::kept_shape).
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    fn bind<'a>(
        binder: &AttentionBinder<'a>,
        args: AttentionWorkspaceArgs<<Self::Kept as AttentionWorkspaceView>::Carved>,
        blueprint: AttentionBlueprint<M, SM>,
        grid: Grid,
    ) -> Result<impl FnOnce() + 'a, Decline>;
}
