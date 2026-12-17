//! Pure, mechanism-free single-launch subgraph ([`StageProblem`]).

use cubecl::tile::Space;
use cubek_std::operand::{OperandSpec, TensorId};

use crate::problem::ProblemNode;

use super::Pattern;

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
    /// Structural pattern matched for this stage.
    pub pattern: Pattern,
}
