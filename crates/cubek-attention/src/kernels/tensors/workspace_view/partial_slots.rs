use crate::kernels::{
    AttentionBinder, AttentionPartialSlots, AttentionRoutineProblem, AttentionSlotsShape,
    AttentionWorkspaceBytes, AttentionWorkspaceView,
};
use cubecl::tile::launch::Decline;

/// The partial-attention slots carved out of the workspace for a second launch to merge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PartialSlotsAttentionWorkspaceView;

impl AttentionWorkspaceView for PartialSlotsAttentionWorkspaceView {
    type Shape = AttentionSlotsShape;
    type Carved = AttentionPartialSlots;

    fn bytes(
        problem: &AttentionRoutineProblem,
        shape: AttentionSlotsShape,
    ) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            partials_bytes: shape.partial_starts(problem)[3],
            ..AttentionWorkspaceBytes::ZERO
        }
    }

    fn carve(
        binder: &AttentionBinder,
        shape: AttentionSlotsShape,
    ) -> Result<AttentionPartialSlots, Decline> {
        binder.carve_partial_slots(Self::bytes(binder.tensors().problem(), shape), shape)
    }
}
