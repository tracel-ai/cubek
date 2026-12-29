//! Pure, mechanism-free single-launch subgraph ([`StageProblem`]).

use cubecl::tile::{Dimension, Space};
use cubek_std::algebra::Algebra;
use cubek_std::operand::{OperandSpec, TensorId};

use crate::problem::{ElementaryProblem, MapOp};

use super::ProblemNode;

/// Single-launch subgraph extracted from a [`ProblemComposition`](crate::problem::ProblemComposition).
///
/// Holds no hardware capabilities, scratch allocations, bindings, or sink contracts.
///
/// # Guarantees
///
/// - Every stage input and output belongs to the stage's coordinate space and references an
///   operand produced or consumed by the single-launch subgraph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageProblem {
    /// Shared coordinate space of the stage.
    space: Space,
    /// Pure metadata for every operand referenced by this stage. Keyed Usage (by id) and Arrival
    /// Usage.
    operands: Vec<OperandSpec>,
    /// Nodes executed within this stage, in topological order. Arrival Usage.
    nodes: Vec<ProblemNode>,
    /// Operands read by this stage from outside the stage. Membership Usage and Arrival Usage.
    inputs: Vec<TensorId>,
    /// Operands produced by this stage and consumed outside it. Membership Usage and Arrival Usage.
    outputs: Vec<TensorId>,
    /// Dimensions whose extents vary at runtime. Membership Usage and Arrival Usage.
    dynamic_dims: Vec<Dimension>,
}

impl StageProblem {
    /// Shared coordinate space of the stage.
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// Operands read by this stage from outside the stage.
    pub fn inputs(&self) -> &[TensorId] {
        &self.inputs
    }

    /// Operands produced by this stage and consumed outside it.
    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    /// Returns `true` when the stage contains a quantization map node.
    pub fn has_quantize(&self) -> bool {
        any_node(&self.nodes, is_quantize)
    }

    /// Returns `true` when the stage is non-empty and consists solely of pointwise map nodes.
    pub fn is_pointwise(&self) -> bool {
        all_pointwise(&self.nodes)
    }

    /// Returns `true` when the stage contains a top-`k` selection reduction.
    pub fn has_selection(&self) -> bool {
        any_node(&self.nodes, is_selection)
    }

    /// Returns `true` when the stage contains a non-selection reduction node.
    pub fn has_reduction(&self) -> bool {
        any_node(&self.nodes, is_reduction)
    }

    /// Returns `true` when the stage contains at least one contraction node.
    pub fn has_contraction(&self) -> bool {
        any_node(&self.nodes, is_contraction)
    }

    /// Returns `true` when the stage contains two contractions connected with a streaming-bridge
    /// reduction.
    pub fn has_dual_contraction(&self) -> bool {
        nodes_have_dual_contraction(&self.nodes)
    }

    /// Returns `true` when the stage contains a recomputed-probability adjoint dual-contraction
    /// subgraph (three or more contractions linked through `MapOp::Exp2` without an online-softmax
    /// bridge).
    pub fn has_dual_contraction_grad(&self) -> bool {
        nodes_have_dual_contraction_grad(&self.nodes)
    }

    /// Returns `true` when the stage contains an online-softmax reduction node.
    pub fn has_online_softmax(&self) -> bool {
        any_node(&self.nodes, is_online_softmax)
    }

    /// Returns `true` when the stage contains an irreducible domain-transform node.
    pub fn has_domain_transform(&self) -> bool {
        any_node(&self.nodes, is_domain_transform)
    }
}

impl StageProblem {
    /// Constructs a stage problem from its coordinate space, operands, topologically ordered
    /// nodes, stage boundary tensor identifiers, and runtime-dynamic dimensions.
    pub(crate) fn new(
        space: Space,
        operands: Vec<OperandSpec>,
        nodes: Vec<ProblemNode>,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        dynamic_dims: Vec<Dimension>,
    ) -> Self {
        Self {
            space,
            operands,
            nodes,
            inputs,
            outputs,
            dynamic_dims,
        }
    }

    /// Dimensions whose extents vary at runtime.
    pub(crate) fn dynamic_dims(&self) -> &[Dimension] {
        &self.dynamic_dims
    }

    /// Pure metadata for every operand referenced by this stage.
    pub(crate) fn operands(&self) -> &[OperandSpec] {
        &self.operands
    }

    /// Nodes executed within this stage, in topological order.
    pub(crate) fn nodes(&self) -> &[ProblemNode] {
        &self.nodes
    }

    /// Returns the sole node of this stage when it contains exactly one node.
    pub(crate) fn sole_node(&self) -> Option<&ProblemNode> {
        match self.nodes.as_slice() {
            [node] => Some(node),
            _ => None,
        }
    }

    /// Returns the sole stage output identifier when this stage produces exactly one output.
    #[allow(dead_code, reason = "shared crate-internal helper")]
    pub(crate) fn sole_output(&self) -> Option<TensorId> {
        match self.outputs.as_slice() {
            [output] => Some(*output),
            _ => None,
        }
    }

    /// Returns `true` when `id` is this stage's only external output.
    #[allow(dead_code, reason = "shared crate-internal helper")]
    pub(crate) fn has_only_output(&self, id: TensorId) -> bool {
        self.sole_output() == Some(id)
    }
}

fn any_node(nodes: &[ProblemNode], predicate: fn(&ElementaryProblem) -> bool) -> bool {
    nodes.iter().any(|node| predicate(&node.problem))
}

fn is_quantize(problem: &ElementaryProblem) -> bool {
    problem.as_map().and_then(MapOp::quantize_target).is_some()
}

fn all_pointwise(nodes: &[ProblemNode]) -> bool {
    !nodes.is_empty() && nodes.iter().all(|node| node.problem.as_map().is_some())
}

fn is_selection(problem: &ElementaryProblem) -> bool {
    problem.is_selection()
}

fn is_reduction(problem: &ElementaryProblem) -> bool {
    problem.is_non_selection_reduce()
}

fn is_contraction(problem: &ElementaryProblem) -> bool {
    problem.as_contract().is_some()
}

fn is_domain_transform(problem: &ElementaryProblem) -> bool {
    problem.as_domain_transform().is_some()
}

fn is_online_softmax(problem: &ElementaryProblem) -> bool {
    problem
        .as_reduce()
        .is_some_and(|reduce| reduce.algebra == Algebra::OnlineSoftmax)
}

fn nodes_have_dual_contraction(nodes: &[ProblemNode]) -> bool {
    let mut contractions = 0usize;
    let mut has_bridge = false;
    for node in nodes {
        if node.problem.as_contract().is_some() {
            contractions += 1;
        }
        if node.problem.is_streaming_bridge() {
            has_bridge = true;
        }
    }
    contractions == 2 && has_bridge
}

fn nodes_have_dual_contraction_grad(nodes: &[ProblemNode]) -> bool {
    let mut contractions = 0usize;
    let mut has_exp2 = false;
    let mut has_bridge = false;
    for node in nodes {
        if node.problem.as_contract().is_some() {
            contractions += 1;
        }
        if node.problem.as_map() == Some(MapOp::Exp2) {
            has_exp2 = true;
        }
        if node.problem.is_streaming_bridge() {
            has_bridge = true;
        }
    }
    contractions >= 3 && has_exp2 && !has_bridge
}

#[cfg(test)]
mod tests {
    use cubecl::tile::Space;
    use cubek_std::operand::{NodeId, TensorId};

    use super::StageProblem;
    use crate::planning::ProblemNode;
    use crate::problem::{ElementaryProblem, MapOp};

    fn dummy_node(id: u16) -> ProblemNode {
        ProblemNode {
            id: NodeId::new(id),
            problem: ElementaryProblem::Map(MapOp::Identity),
            inputs: Vec::new(),
            outputs: Vec::new(),
            subspace_dims: Vec::new(),
        }
    }

    fn stage_with(nodes: Vec<ProblemNode>, outputs: Vec<TensorId>) -> StageProblem {
        StageProblem::new(
            Space::new(&[]),
            Vec::new(),
            nodes,
            Vec::new(),
            outputs,
            Vec::new(),
        )
    }

    #[test]
    fn sole_node_and_output_queries_handle_zero_one_and_two_elements() {
        let t0 = TensorId::new(0);
        let t1 = TensorId::new(1);

        let empty = stage_with(Vec::new(), Vec::new());
        assert_eq!(empty.sole_node(), None);
        assert_eq!(empty.sole_output(), None);
        assert!(!empty.has_only_output(t0));

        let single = stage_with(vec![dummy_node(0)], vec![t0]);
        assert_eq!(single.sole_node().map(|n| n.id), Some(NodeId::new(0)));
        assert_eq!(single.sole_output(), Some(t0));
        assert!(single.has_only_output(t0));
        assert!(!single.has_only_output(t1));

        let pair = stage_with(vec![dummy_node(0), dummy_node(1)], vec![t0, t1]);
        assert_eq!(pair.sole_node(), None);
        assert_eq!(pair.sole_output(), None);
        assert!(!pair.has_only_output(t0));
    }
}
