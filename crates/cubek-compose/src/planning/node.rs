//! Crate-internal DAG node ([`ProblemNode`]) and owned composition fields
//! ([`ProblemCompositionParts`]).

use cubecl::tile::{Dimension, Space};
use cubek_std::operand::{NodeId, OperandSpec, TensorId};

use crate::problem::ElementaryProblem;

/// One elementary problem invocation within a
/// [`ProblemComposition`](crate::problem::ProblemComposition).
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

/// Owned fields of a [`ProblemComposition`](crate::problem::ProblemComposition) for crate-internal
/// rewriting, fusion, and test assembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemCompositionParts {
    /// Shared coordinate space containing every operand and node subspace.
    pub space: Space,
    /// Table of operands participating in the composition. Keyed Usage (by id) and Arrival Usage.
    pub operands: Vec<OperandSpec>,
    /// Elementary problem nodes forming the DAG. Arrival Usage.
    pub nodes: Vec<ProblemNode>,
    /// External input operands supplied by the caller. Membership Usage and Arrival Usage.
    pub inputs: Vec<TensorId>,
    /// External output operands produced for the caller. Membership Usage and Arrival Usage.
    pub outputs: Vec<TensorId>,
    /// Dimensions whose extents vary at runtime. Membership Usage and Arrival Usage.
    pub dynamic_dims: Vec<Dimension>,
}
