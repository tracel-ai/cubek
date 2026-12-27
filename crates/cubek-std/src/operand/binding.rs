//! Kernel-selection binding metadata ([`OperandBindingSpec`]) and codebook descriptor
//! ([`CodebookSpec`]) paired with an operand by [`TensorId`].

use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;

use crate::layout::stored::OuterScaleSpread;
use crate::layout::tile_order::TileOrder;
use crate::tensor::Placement;

use super::TensorId;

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

/// Byte offset of a buffer starting at its base address.
const UNOFFSET_START_BYTES: u64 = 0;
/// Element width in bytes used for unconstrained element alignment.
const UNIT_ELEM_SIZE_BYTES: usize = 1;

/// Returns the unquantized ([`QuantStore::Native`]) [`QuantScheme`] matching `elem`.
#[inline]
fn native_scheme(elem: ElemType) -> QuantScheme {
    let value = match elem {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        ElemType::Float(FloatKind::E4M3) => QuantValue::E4M3,
        ElemType::Float(FloatKind::E5M2) => QuantValue::E5M2,
        ElemType::Float(FloatKind::E2M1) => QuantValue::E2M1,
        _ => QuantValue::F32,
    };
    QuantScheme::new(value, QuantStore::Native)
}

/// Physical binding metadata supplied during kernel selection for one operand.
///
/// Kept separate from [`OperandSpec`](super::OperandSpec) so problem graphs remain free of
/// storage format, quantization scheme, alignment, placement, and layout choices.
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
    /// Storage element type held by the primary values buffer.
    pub storage_elem: ElemType,
    /// Quantization scheme under which the operand is stored (zero levels when unquantized).
    pub scheme: QuantScheme,
    /// Codebook descriptor for index-quantized operands, when applicable.
    pub codebook: Option<CodebookSpec>,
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
    /// Explicit accumulation element type overriding the default storage element when present
    /// (for example, accumulating an `f16` reduction in `f32`).
    pub accumulator_elem: Option<ElemType>,
    /// Whether the underlying buffer uses hardware storage tiling rather than a plain layout.
    pub is_tiled: bool,
    /// Innermost contiguous physical dimension of the bound operand, when specified.
    pub inner_dim: Option<Dimension>,
    /// Whether `f32` operands may be rounded to `tf32` on tensor-core instructions.
    pub rounded_tf32: bool,
}

impl OperandBindingSpec {
    /// Constructs a binding for an unquantized operand stored natively as `storage_elem` at its
    /// buffer start with unconstrained element alignment.
    #[inline]
    pub fn plain(id: TensorId, storage_elem: ElemType) -> Self {
        Self::stored(id, storage_elem, native_scheme(storage_elem))
    }

    /// Constructs a binding with explicit `storage_elem` and quantization `scheme` at its buffer
    /// start with unconstrained element alignment.
    #[inline]
    pub fn stored(id: TensorId, storage_elem: ElemType, scheme: QuantScheme) -> Self {
        Self {
            id,
            storage_elem,
            scheme,
            codebook: None,
            alignment_bytes: 0,
            tile_order: None,
            placement: Placement {
                elem_alignment: ElemAlignment::at_start(UNOFFSET_START_BYTES, UNIT_ELEM_SIZE_BYTES),
                start_bytes: UNOFFSET_START_BYTES,
            },
            outer_scale_spread: OuterScaleSpread::Absent,
            static_dims: Vec::new(),
            accumulator_elem: None,
            is_tiled: false,
            inner_dim: None,
            rounded_tf32: false,
        }
    }

    /// Sets the line alignment and byte-offset [`Placement`] of the bound buffer.
    #[inline]
    pub fn with_placement(self, placement: Placement) -> Self {
        Self { placement, ..self }
    }

    /// Sets the guaranteed starting alignment of the bound buffer, in bytes.
    #[inline]
    pub fn with_alignment_bytes(self, alignment_bytes: u32) -> Self {
        Self {
            alignment_bytes,
            ..self
        }
    }

    /// Sets the pre-arranged tile storage order of the bound buffer.
    #[inline]
    pub fn with_tile_order(self, tile_order: TileOrder) -> Self {
        Self {
            tile_order: Some(tile_order),
            ..self
        }
    }

    /// Sets how outer scale factors vary across the operand when block-scaled.
    #[inline]
    pub fn with_outer_scale_spread(self, spread: OuterScaleSpread) -> Self {
        Self {
            outer_scale_spread: spread,
            ..self
        }
    }

    /// Sets the dimensions whose extents remain statically specialized for binding.
    #[inline]
    pub fn with_static_dims(self, static_dims: Vec<Dimension>) -> Self {
        Self {
            static_dims,
            ..self
        }
    }

    /// Attaches an index-quantization [`CodebookSpec`] descriptor to this binding.
    #[inline]
    pub fn with_codebook(self, codebook: CodebookSpec) -> Self {
        Self {
            codebook: Some(codebook),
            ..self
        }
    }

    /// Sets the explicit accumulation element type overriding the storage element.
    #[inline]
    pub fn with_accumulator_elem(self, accumulator_elem: ElemType) -> Self {
        Self {
            accumulator_elem: Some(accumulator_elem),
            ..self
        }
    }

    /// Records whether the bound buffer uses hardware storage tiling.
    #[inline]
    pub fn with_tiled(self, is_tiled: bool) -> Self {
        Self { is_tiled, ..self }
    }

    /// Sets the innermost contiguous physical dimension of the bound buffer.
    #[inline]
    pub fn with_inner_dim(self, inner_dim: Dimension) -> Self {
        Self {
            inner_dim: Some(inner_dim),
            ..self
        }
    }

    /// Records whether `f32` inputs may round to `tf32` when executing contractions.
    #[inline]
    pub fn with_rounded_tf32(self, rounded_tf32: bool) -> Self {
        Self {
            rounded_tf32,
            ..self
        }
    }
}
