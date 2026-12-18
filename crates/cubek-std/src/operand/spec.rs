//! Pure, mechanism-free operand metadata ([`OperandSpec`]).

use cubecl::tile::Dimension;

use crate::layout::ColumnRoles;

use super::{ProjectionKind, TensorId};

/// Pure problem-level description of one operand in a composition.
///
/// Holds only subspace dimensions, projection, role semantics, and scalarity — never element
/// types, quantization schemes, codebooks, device placement, alignment, or tiling choices.
/// Physical storage format and layout live on [`OperandBindingSpec`](super::OperandBindingSpec).
///
/// # Assumptions
///
/// - Every dimension in [`dims`](Self::dims) belongs to the enclosing composition's space.
/// - Every auxiliary [`TensorId`] referenced by [`projection`](Self::projection) is declared in
///   the same composition.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OperandSpec {
    /// Identifier of this operand within its composition.
    pub id: TensorId,
    /// Ordered dimensions forming this operand's subspace. Position Usage and Arrival Usage.
    pub dims: Vec<Dimension>,
    /// Mapping from subspace coordinates to buffer cells.
    pub projection: ProjectionKind,
    /// Role grouping carried by the operand's column dimension.
    pub roles: ColumnRoles,
    /// Whether the operand is passed as a scalar leaf rather than a tensor buffer.
    pub is_scalar: bool,
}
