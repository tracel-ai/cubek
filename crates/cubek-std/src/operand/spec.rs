//! Pure, mechanism-free operand metadata ([`OperandSpec`]) and codebook descriptor
//! ([`CodebookSpec`]).

use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::Dimension;

use crate::layout::ColumnRoles;

use super::{ProjectionKind, TensorId};

/// Descriptor for an index-quantized operand's lookup codebook and optional QJL residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CodebookSpec {
    /// Width of each stored codebook index, in bits.
    pub value_bits: u8,
    /// Number of entries in the lookup codebook.
    pub codebook_entry_count: u32,
    /// Whether a companion quantized Johnson-Lindenstrauss residual tensor accompanies the codes.
    pub has_qjl_residual: bool,
    /// Coordinate dimension paired with the QJL residual, when present.
    pub qjl_coord_dim: Option<Dimension>,
}

/// Pure problem-level description of one operand in a composition.
///
/// Holds only mathematical format, subspace dimensions, projection, and role semantics — never
/// device placement, alignment, or tiling choices.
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
    /// Quantization scheme under which the operand is stored (zero levels when unquantized).
    pub scheme: QuantScheme,
    /// Storage element type held by the primary values buffer.
    pub storage_elem: ElemType,
    /// Ordered dimensions forming this operand's subspace. Position Usage and Arrival Usage.
    pub dims: Vec<Dimension>,
    /// Codebook descriptor for index-quantized operands, when applicable.
    pub codebook: Option<CodebookSpec>,
    /// Mapping from subspace coordinates to buffer cells.
    pub projection: ProjectionKind,
    /// Role grouping carried by the operand's column dimension.
    pub roles: ColumnRoles,
    /// Whether the operand is passed as a scalar leaf rather than a tensor buffer.
    pub is_scalar: bool,
}
