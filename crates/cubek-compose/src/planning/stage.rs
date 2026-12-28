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
}

fn any_node(nodes: &[ProblemNode], predicate: fn(&ElementaryProblem) -> bool) -> bool {
    nodes.iter().any(|node| predicate(&node.problem))
}

fn is_quantize(problem: &ElementaryProblem) -> bool {
    matches!(problem, ElementaryProblem::Map(MapOp::QuantizeTo { .. }))
}

fn all_pointwise(nodes: &[ProblemNode]) -> bool {
    !nodes.is_empty()
        && nodes
            .iter()
            .all(|node| matches!(node.problem, ElementaryProblem::Map(_)))
}

fn is_selection(problem: &ElementaryProblem) -> bool {
    matches!(
        problem,
        ElementaryProblem::Reduce {
            algebra: Algebra::TopK | Algebra::ArgTopK,
            ..
        }
    )
}

fn is_reduction(problem: &ElementaryProblem) -> bool {
    matches!(
        problem,
        ElementaryProblem::Reduce { algebra, .. }
            if !matches!(algebra, Algebra::TopK | Algebra::ArgTopK)
    )
}

fn is_contraction(problem: &ElementaryProblem) -> bool {
    matches!(problem, ElementaryProblem::Contract { .. })
}

fn is_domain_transform(problem: &ElementaryProblem) -> bool {
    matches!(problem, ElementaryProblem::DomainTransform(_))
}

fn is_online_softmax(problem: &ElementaryProblem) -> bool {
    matches!(
        problem,
        ElementaryProblem::Reduce {
            algebra: Algebra::OnlineSoftmax,
            ..
        }
    )
}

fn nodes_have_dual_contraction(nodes: &[ProblemNode]) -> bool {
    let mut contractions = 0usize;
    let mut has_bridge = false;
    for node in nodes {
        match node.problem {
            ElementaryProblem::Contract { .. } => contractions += 1,
            ElementaryProblem::Reduce { algebra, .. } if algebra.is_streaming_bridge() => {
                has_bridge = true;
            }
            _ => {}
        }
    }
    contractions == 2 && has_bridge
}

fn nodes_have_dual_contraction_grad(nodes: &[ProblemNode]) -> bool {
    let mut contractions = 0usize;
    let mut has_exp2 = false;
    let mut has_bridge = false;
    for node in nodes {
        match node.problem {
            ElementaryProblem::Contract { .. } => contractions += 1,
            ElementaryProblem::Map(MapOp::Exp2) => has_exp2 = true,
            ElementaryProblem::Reduce { algebra, .. } if algebra.is_streaming_bridge() => {
                has_bridge = true;
            }
            _ => {}
        }
    }
    contractions >= 3 && has_exp2 && !has_bridge
}
