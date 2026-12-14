use crate::kernels::{
    AttentionBinder, AttentionRoutineProblem, AttentionWorkspaceBytes, AttentionWorkspaceView,
};
use cubecl::tile::launch::Decline;

/// Nothing kept in the caller's workspace: a launch whose cube holds its box alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct EmptyAttentionWorkspaceView;

impl AttentionWorkspaceView for EmptyAttentionWorkspaceView {
    type Shape = ();
    type Carved = ();

    fn bytes(_problem: &AttentionRoutineProblem, _shape: ()) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes::ZERO
    }

    fn carve(_binder: &AttentionBinder, _shape: ()) -> Result<(), Decline> {
        Ok(())
    }
}
