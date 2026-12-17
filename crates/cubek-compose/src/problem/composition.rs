//! Pure, mechanism-free DAG of elementary problems ([`ProblemComposition`]).

use cubecl::tile::{Dimension, Space};
use cubek_std::operand::{OperandSpec, TensorId};

use super::ProblemNode;

/// Directed acyclic graph of [`ProblemNode`]s defined over subspaces of one shared [`Space`].
///
/// Holds no hardware capabilities, partitioning, scopes, or memory-placement choices.
///
/// # Assumptions
///
/// - Every [`TensorId`] referenced by [`inputs`](Self::inputs), [`outputs`](Self::outputs), node
///   operands, or projections is declared in [`operands`](Self::operands).
/// - Every [`Dimension`] referenced by [`operands`](Self::operands), [`nodes`](Self::nodes), or
///   [`dynamic_dims`](Self::dynamic_dims) is present in [`space`](Self::space).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemComposition {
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
