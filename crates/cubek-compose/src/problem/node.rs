//! One node ([`ProblemNode`]) inside a problem composition DAG.

use cubecl::tile::Dimension;
use cubek_std::operand::{NodeId, TensorId};

use super::ElementaryProblem;

/// One elementary problem invocation within a [`ProblemComposition`](super::ProblemComposition).
///
/// # Assumptions
///
/// - Every identifier in [`inputs`](Self::inputs) and [`outputs`](Self::outputs) is declared in the
///   enclosing composition's operand table.
/// - Every dimension in [`subspace_dims`](Self::subspace_dims) belongs to the enclosing
///   composition's space.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProblemNode {
    /// Unique identifier of this node within its composition.
    pub id: NodeId,
    /// Elementary mathematical problem executed by this node.
    pub problem: ElementaryProblem,
    /// Ordered input operand identifiers read by this node. Position Usage and Arrival Usage.
    pub inputs: Vec<TensorId>,
    /// Ordered output operand identifiers produced by this node. Position Usage and Arrival Usage.
    pub outputs: Vec<TensorId>,
    /// Subspace dimensions on which this node is defined. Arrival Usage and Membership Usage.
    pub subspace_dims: Vec<Dimension>,
}
