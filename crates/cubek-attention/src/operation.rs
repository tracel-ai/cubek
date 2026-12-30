//! The attention operation ([`Attention`]).

use crate::kernels::{AttentionExecutor, AttentionTensors, AttentionWorkspaceBytes};
use crate::strategy::AttentionStrategy;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// Attention, `out = softmax(query · keyᵀ · scale) · value`, over the tensors of one call, its
/// kernel chosen as its [`AttentionStrategy`] says.
///
/// # Assumptions
///
/// - Every handle the tensors hold, the workspace's included, lives on their client.
/// - The output, the logsumexp, the workspace and the inputs do not alias.
/// - No other launch in flight writes the workspace.
///
/// # Guarantees
///
/// - [`execute`](Self::execute) writes the output, and the logsumexp where one is attached, at the
///   caller's strides, and allocates nothing.
/// - A workspace of [`workspace_bytes`](Self::workspace_bytes) lets every kernel the strategy
///   names prepare as it would on a workspace of any size.
/// - The workspace's counters are zero after an execution that returns `Ok`.
///
/// # Examples
///
/// ```no_run
/// # use cubecl::client::Client;
/// # use cubecl::tile::launch::Decline;
/// # use cubek_attention::{Attention, AttentionStrategy, AttentionTensors, AttentionWorkspace};
/// # fn run(client: &Client, tensors: AttentionTensors) -> Result<(), Decline> {
/// let attention = Attention::new(AttentionStrategy::Heuristic);
/// let workspace = AttentionWorkspace::allocate(client, attention.workspace_bytes(&tensors));
/// attention.execute(&tensors.with_workspace(workspace))
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attention {
    strategy: AttentionStrategy,
}

impl Attention {
    /// The attention choosing its kernel as `strategy` says.
    pub fn new(strategy: AttentionStrategy) -> Self {
        Self { strategy }
    }

    /// The workspace that covers every kernel the strategy can run on `tensors`: zero where none
    /// keeps anything there.
    pub fn workspace_bytes(&self, tensors: &AttentionTensors) -> AttentionWorkspaceBytes {
        let hw = Hardware::from_client(tensors.client());
        AttentionExecutor::workspace_bytes_for_problem(&hw, &self.strategy, tensors.problem())
    }

    /// Nothing, where a kernel the strategy names serves `tensors` once a workspace of
    /// [`workspace_bytes`](Self::workspace_bytes) is attached.
    ///
    /// # Guarantees
    ///
    /// Launches nothing and reads nothing off the device.
    ///
    /// # Errors
    ///
    /// What [`execute`](Self::execute) returns before launching anything.
    pub fn admit(&self, tensors: &AttentionTensors) -> Result<(), Decline> {
        let hw = Hardware::from_client(tensors.client());
        AttentionExecutor::admit(&hw, &self.strategy, tensors.problem())
    }

    /// The attention `tensors` state, written into their output.
    ///
    /// # Errors
    ///
    /// The decline of the last kernel tried, the first [`Decline::Broken`] met, or
    /// [`PACKED_PIN_UNREAD`](crate::PACKED_PIN_UNREAD) where the strategy names a kernel that
    /// reads no packed cache over one.
    pub fn execute(&self, tensors: &AttentionTensors) -> Result<(), Decline> {
        AttentionExecutor::execute(&self.strategy, tensors)
    }
}
