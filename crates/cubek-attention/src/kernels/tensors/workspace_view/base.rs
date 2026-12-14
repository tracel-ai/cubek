use crate::kernels::{AttentionBinder, AttentionRoutineProblem, AttentionWorkspaceBytes};
use cubecl::tile::launch::Decline;

/// A launch's views of the caller's workspace, carved from the one shape its routine states: the
/// bytes its preparation checks and the views its bind carves both read that shape.
///
/// # Assumptions
///
/// `shape` is the shape produced by the routine's `kept_shape` for the same problem whose tensors
/// `binder` binds.
///
/// # Guarantees
///
/// - [`bytes`](Self::bytes) counts every byte in `partials` and `arrivals` that [`carve`](Self::carve)
///   reads or writes.
/// - [`carve`](Self::carve) returns [`Decline::Broken`] if the workspace attached to `binder`
///   holds fewer bytes than [`bytes`](Self::bytes).
pub trait AttentionWorkspaceView: Sized {
    /// What the views are counted from.
    type Shape: Copy;

    /// The carved handles passed into a routine's `bind`.
    type Carved;

    /// The bytes the views of `shape` take for `problem`, no query converted.
    fn bytes(problem: &AttentionRoutineProblem, shape: Self::Shape) -> AttentionWorkspaceBytes;

    /// The views of `shape` `binder` carves out of the attached workspace, each region where its
    /// offset starts.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the workspace does not hold them: its preparation read the
    /// capacity off the same tensors.
    fn carve(binder: &AttentionBinder, shape: Self::Shape) -> Result<Self::Carved, Decline>;
}
