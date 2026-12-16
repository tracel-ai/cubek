//! Domain validation errors for [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::tile::Dimension;

use crate::problem::{NodeId, ValueId};

/// Reason a [`ProblemComposition`](crate::problem::ProblemComposition) fails domain validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainError {
    /// A value's subspace names a dimension absent from the composition's `Space`.
    DimensionOutsideSpace(ValueId, Dimension),
    /// A value lists the same dimension more than once.
    DuplicateDimension(ValueId, Dimension),
    /// A node references a value identifier outside `values`.
    UnknownValue(ValueId),
    /// A node writes to an external input value.
    WriteToInput(ValueId),
    /// A value is declared as both an external input and an output.
    ValueIsInputAndOutput(ValueId),
    /// Two nodes write to the same output value.
    DuplicateProducer(ValueId),
    /// A non-input value is consumed or marked as output without any producing node.
    UnproducedValue(ValueId),
    /// A node reads a value produced by itself or a later node (violating topological order).
    NonTopologicalOrder(NodeId),
    /// A `Map` or `Scatter` node contains a structurally invalid `ExprTree`.
    InvalidExpr(NodeId),
    /// An `ExprTree` references an out-of-bounds input, scalar, coordinate, or restriction.
    InvalidExprReference(NodeId),
    /// A `Reduce`, `Contract`, or `Scan` names a dimension missing from its operand or space.
    InvalidNodeDimension(NodeId, Dimension),
    /// An `OnlineSoftmaxProduct` reduction node is missing its auxiliary value operand.
    MissingAuxiliaryValue(NodeId),
    /// The composition declares no output values.
    NoOutputs,
    /// The composition lists the same output value more than once.
    DuplicateOutput(ValueId),
    /// A space dimension has extent zero.
    ZeroExtent(Dimension),
}
