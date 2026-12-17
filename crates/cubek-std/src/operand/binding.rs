//! Kernel-selection binding metadata ([`OperandBindingSpec`]) paired with an operand by
//! [`TensorId`].

use cubecl::tile::Dimension;

use crate::layout::stored::OuterScaleSpread;
use crate::layout::tile_order::TileOrder;
use crate::tensor::Placement;

use super::TensorId;

/// Physical binding metadata supplied during kernel selection for one operand.
///
/// Kept separate from [`OperandSpec`](super::OperandSpec) so problem graphs remain free of
/// hardware-dependent alignment, placement, and layout choices.
///
/// # Assumptions
///
/// - [`id`](Self::id) refers to an operand declared in the paired composition.
/// - [`alignment_bytes`](Self::alignment_bytes) is a positive power of two when used for aligned
///   access checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperandBindingSpec {
    /// Identifier of the operand this binding metadata describes.
    pub id: TensorId,
    /// Guaranteed starting alignment of the bound buffer, in bytes.
    pub alignment_bytes: u32,
    /// Pre-arranged tile storage order of the operand, when laid out in tiles.
    pub tile_order: Option<TileOrder>,
    /// Line alignment and byte offset placement of the underlying buffer.
    pub placement: Placement,
    /// How outer scale factors vary across the operand when block-scaled.
    pub outer_scale_spread: OuterScaleSpread,
    /// Dimensions whose extents remain statically specialized for binding (for example,
    /// block-factored quantized dimensions). Membership Usage and Arrival Usage.
    pub static_dims: Vec<Dimension>,
}
