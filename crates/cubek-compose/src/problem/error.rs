//! Domain validation errors ([`DomainError`]) for [`ProblemComposition`](crate::problem::ProblemComposition).

use cubecl::tile::Dimension;
use thiserror::Error;

use crate::problem::{NodeId, ValueId};

/// Structural error found while validating a [`ProblemComposition`](crate::problem::ProblemComposition).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DomainError {
    #[error("value {0:?} is not defined in the composition")]
    UnknownValue(ValueId),
    #[error("dimension {0:?} of value {1:?} is not in the composition's shared space")]
    DimensionOutsideSpace(Dimension, ValueId),
    #[error("node {0:?} writes to input value {1:?}")]
    WriteToInput(NodeId, ValueId),
    #[error("value {0:?} is produced by more than one node")]
    DuplicateProducer(ValueId),
    #[error("composition contains a dependency cycle involving node {0:?}")]
    Cycle(NodeId),
    #[error("node {0:?} contains an invalid expression tree")]
    InvalidExpr(NodeId),
    #[error("reduced dimension {0:?} of node {1:?} is not in the composition's shared space")]
    ReducedDimensionOutsideSpace(Dimension, NodeId),
    #[error("composition has no outputs")]
    NoOutputs,
}
