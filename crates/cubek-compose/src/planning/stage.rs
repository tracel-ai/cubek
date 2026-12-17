//! Pure, mechanism-free single-launch subgraph ([`StageProblem`]).

use cubecl::tile::Space;
use cubek_std::algebra::Algebra;
use cubek_std::operand::{OperandSpec, TensorId};

use crate::problem::{ElementaryProblem, ProblemNode};

/// Single-launch subgraph extracted from a [`ProblemComposition`](crate::problem::ProblemComposition).
///
/// Holds no hardware capabilities, scratch allocations, bindings, or sink contracts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageProblem {
    /// Shared coordinate space of the stage.
    pub space: Space,
    /// Pure metadata for every operand referenced by this stage. Keyed Usage (by id) and Arrival
    /// Usage.
    pub operands: Vec<OperandSpec>,
    /// Nodes executed within this stage, in topological order. Arrival Usage.
    pub nodes: Vec<ProblemNode>,
    /// Operands read by this stage from outside the stage. Membership Usage and Arrival Usage.
    pub inputs: Vec<TensorId>,
    /// Operands produced by this stage and consumed outside it. Membership Usage and Arrival Usage.
    pub outputs: Vec<TensorId>,
}

impl StageProblem {
    /// Returns `true` when the stage is non-empty and consists solely of pointwise map nodes.
    pub fn is_pointwise(&self) -> bool {
        !self.nodes.is_empty()
            && self
                .nodes
                .iter()
                .all(|node| matches!(node.problem, ElementaryProblem::Map(_)))
    }

    /// Returns `true` when the stage contains a top-`k` selection reduction.
    pub fn has_selection(&self) -> bool {
        self.nodes.iter().any(|node| {
            matches!(
                node.problem,
                ElementaryProblem::Reduce {
                    algebra: Algebra::TopK | Algebra::ArgTopK,
                    ..
                }
            )
        })
    }

    /// Returns `true` when the stage contains a non-selection reduction node.
    pub fn has_reduction(&self) -> bool {
        self.nodes.iter().any(|node| {
            matches!(
                node.problem,
                ElementaryProblem::Reduce { algebra, .. }
                    if !matches!(algebra, Algebra::TopK | Algebra::ArgTopK)
            )
        })
    }

    /// Returns `true` when the stage contains at least one contraction node.
    pub fn has_contraction(&self) -> bool {
        self.nodes
            .iter()
            .any(|node| matches!(node.problem, ElementaryProblem::Contract { .. }))
    }

    /// Returns `true` when the stage contains two contractions connected with a streaming-bridge
    /// reduction.
    pub fn has_dual_contraction(&self) -> bool {
        let mut contractions = 0usize;
        let mut has_bridge = false;
        for node in &self.nodes {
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
}
