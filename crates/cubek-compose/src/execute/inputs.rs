//! Runtime tensor and scalar inputs bound to a [`ProblemComposition`](crate::problem::ProblemComposition).

use cubek_std::tensor::PlainTensor;
use cubek_std::workspace::Workspace;

/// Runtime buffers and scalars supplied when executing a [`ComposedOp`](crate::execute::ComposedOp)
/// or [`ComposedCandidate`](crate::execute::ComposedCandidate).
///
/// # Assumptions
///
/// - `inputs.len()` equals `problem.inputs().len()`, ordered by `ValueId`.
/// - `outputs.len()` equals `problem.outputs().len()`, ordered by `ValueId`.
/// - `scalars.len()` covers every [`ScalarId`](cubek_std::expr::ScalarId) referenced in `ExprTree`s.
#[derive(Debug, Clone)]
pub struct GraphInputs {
    /// External read-only input tensors matching the composition's input values.
    pub inputs: Vec<PlainTensor>,
    /// External writable output tensors matching the composition's output values.
    pub outputs: Vec<PlainTensor>,
    /// Runtime scalar parameters referenced by `ExprNode::Scalar(ScalarId)`.
    pub scalars: Vec<f32>,
    /// Optional reusable workspace scratch and arrival counters.
    pub workspace: Option<Workspace>,
}

impl GraphInputs {
    /// Create [`GraphInputs`] with `inputs` and `outputs` and no scalars or preallocated workspace.
    pub fn new(inputs: Vec<PlainTensor>, outputs: Vec<PlainTensor>) -> Self {
        Self {
            inputs,
            outputs,
            scalars: Vec::new(),
            workspace: None,
        }
    }

    /// Attach runtime scalar parameters.
    pub fn with_scalars(mut self, scalars: Vec<f32>) -> Self {
        self.scalars = scalars;
        self
    }

    /// Attach a caller-managed [`Workspace`].
    pub fn with_workspace(mut self, workspace: Workspace) -> Self {
        self.workspace = Some(workspace);
        self
    }
}
