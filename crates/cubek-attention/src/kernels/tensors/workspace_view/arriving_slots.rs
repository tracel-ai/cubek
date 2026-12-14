use crate::kernels::{
    AttentionArrivingSlots, AttentionBinder, AttentionRoutineProblem, AttentionSlotsShape,
    AttentionWorkspaceBytes, AttentionWorkspaceView, PartialSlotsAttentionWorkspaceView,
};
use cubecl::tile::launch::Decline;

/// The partial-attention slots and arrival counters carved out of the workspace for a launch whose
/// last cube to arrive at a box merges it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ArrivingSlotsAttentionWorkspaceView;

impl AttentionWorkspaceView for ArrivingSlotsAttentionWorkspaceView {
    type Shape = AttentionSlotsShape;
    type Carved = AttentionArrivingSlots;

    fn bytes(
        problem: &AttentionRoutineProblem,
        shape: AttentionSlotsShape,
    ) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            arrivals_bytes: (shape.arrival_count(problem) * size_of::<u32>()) as u64,
            ..PartialSlotsAttentionWorkspaceView::bytes(problem, shape)
        }
    }

    fn carve(
        binder: &AttentionBinder,
        shape: AttentionSlotsShape,
    ) -> Result<AttentionArrivingSlots, Decline> {
        let problem = binder.tensors().problem();
        let required = Self::bytes(problem, shape);
        Ok(AttentionArrivingSlots {
            partials: binder.carve_partial_slots(required, shape)?,
            arrivals: binder.carve_arrivals(required, shape.arrival_count(problem))?,
        })
    }
}
