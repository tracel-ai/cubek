//! Crate-internal DAG node ([`ProblemNode`]), borrowed problem views ([`ReduceProblemRef`],
//! [`ContractProblemRef`]), and owned composition fields ([`ProblemCompositionParts`]).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_std::algebra::Algebra;
use cubek_std::operand::{NodeId, OperandSpec, TensorId};

use crate::problem::{ElementaryProblem, MapOp};

/// Borrowed view of an [`ElementaryProblem::Reduce`] payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReduceProblemRef<'a> {
    /// Associative combining algebra.
    pub algebra: Algebra,
    /// Dimensions eliminated by the reduction.
    pub dims: &'a [Dimension],
    /// Optional runtime scalar operand providing `k` for [`Algebra::TopK`].
    pub runtime_k_input: Option<TensorId>,
}

/// Borrowed view of an [`ElementaryProblem::Contract`] payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContractProblemRef<'a> {
    /// Semiring defining the pairing and accumulation operations.
    pub semiring: Semiring,
    /// Shared dimensions contracted away.
    pub dims: &'a [Dimension],
    /// Element type used to accumulate partial results.
    pub accum_elem: ElemType,
}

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

impl ProblemNode {
    /// Returns this node's single output identifier when it produces exactly one output.
    pub fn sole_output(&self) -> Option<TensorId> {
        match self.outputs.as_slice() {
            [output] => Some(*output),
            _ => None,
        }
    }

    /// Returns `(input, output)` when this node reads one input and produces one output.
    pub fn unary_io(&self) -> Option<(TensorId, TensorId)> {
        match (self.inputs.as_slice(), self.outputs.as_slice()) {
            ([input], [output]) => Some((*input, *output)),
            _ => None,
        }
    }

    /// Returns the zero-dimensional operand of `operands` this node multiplies `value` by, when the
    /// node is such a product.
    pub fn scalar_factor_of(&self, value: TensorId, operands: &[OperandSpec]) -> Option<TensorId> {
        let (lhs, rhs, _) = self
            .binary_io()
            .filter(|_| self.problem.as_map() == Some(MapOp::Mul))?;
        let factor = match value {
            v if v == lhs => Some(rhs),
            v if v == rhs => Some(lhs),
            _ => None,
        }?;
        operands
            .iter()
            .any(|spec| spec.id == factor && spec.dims.is_empty())
            .then_some(factor)
    }

    /// Returns `(lhs, rhs, output)` when this node reads two inputs and produces one output.
    pub fn binary_io(&self) -> Option<(TensorId, TensorId, TensorId)> {
        match (self.inputs.as_slice(), self.outputs.as_slice()) {
            ([lhs, rhs], [output]) => Some((*lhs, *rhs, *output)),
            _ => None,
        }
    }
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

#[cfg(test)]
mod tests {
    use cubek_std::operand::{NodeId, TensorId};

    use super::ProblemNode;
    use crate::problem::{ElementaryProblem, MapOp};

    fn node_with_io(inputs: &[u16], outputs: &[u16]) -> ProblemNode {
        ProblemNode {
            id: NodeId::new(0),
            problem: ElementaryProblem::Map(MapOp::Identity),
            inputs: inputs.iter().copied().map(TensorId::new).collect(),
            outputs: outputs.iter().copied().map(TensorId::new).collect(),
            subspace_dims: Vec::new(),
        }
    }

    #[test]
    fn problem_node_io_queries_match_exact_arities() {
        let t0 = TensorId::new(0);
        let t1 = TensorId::new(1);
        let t2 = TensorId::new(2);

        let nullary = node_with_io(&[], &[0]);
        assert_eq!(nullary.sole_output(), Some(t0));
        assert_eq!(nullary.unary_io(), None);
        assert_eq!(nullary.binary_io(), None);

        let unary = node_with_io(&[0], &[1]);
        assert_eq!(unary.sole_output(), Some(t1));
        assert_eq!(unary.unary_io(), Some((t0, t1)));
        assert_eq!(unary.binary_io(), None);

        let binary = node_with_io(&[0, 1], &[2]);
        assert_eq!(binary.sole_output(), Some(t2));
        assert_eq!(binary.unary_io(), None);
        assert_eq!(binary.binary_io(), Some((t0, t1, t2)));

        let multi_out = node_with_io(&[0], &[1, 2]);
        assert_eq!(multi_out.sole_output(), None);
        assert_eq!(multi_out.unary_io(), None);
        assert_eq!(multi_out.binary_io(), None);

        let empty_out = node_with_io(&[0, 1], &[]);
        assert_eq!(empty_out.sole_output(), None);
        assert_eq!(empty_out.binary_io(), None);

        let ternary = node_with_io(&[0, 1, 2], &[3]);
        assert_eq!(ternary.sole_output(), Some(TensorId::new(3)));
        assert_eq!(ternary.unary_io(), None);
        assert_eq!(ternary.binary_io(), None);
    }
}
