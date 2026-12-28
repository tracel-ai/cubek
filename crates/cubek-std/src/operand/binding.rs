//! Kernel-selection binding metadata ([`OperandBindingSpec`]), inline static dimensions
//! ([`InlineDims`]), stored tile geometry ([`StoredTileSpec`]), and codebook descriptor
//! ([`CodebookSpec`]) paired with an operand by [`TensorId`].

use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;

use crate::layout::stored::OuterScaleSpread;
use crate::layout::tile_order::TileOrder;
use crate::tensor::Placement;

use super::TensorId;

/// Maximum number of dimensions stored inline by [`InlineDims`].
pub const MAX_INLINE_DIM_COUNT: usize = 4;

/// Zero-allocation inline list of up to four [`Dimension`]s.
///
/// # Assumptions
///
/// - [`dim_count`](Self::dim_count) is at most `4`, and unused slots `dims[dim_count as usize..]`
///   hold `Dimension(0)`.
///
/// # Guarantees
///
/// - Constructors [`empty`](Self::empty) and [`from_slice`](Self::from_slice) maintain canonical
///   zero-filled trailing slots so derived equality and hashing depend solely on active elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct InlineDims {
    /// Fixed-capacity backing storage for active dimensions, zero-filled past `dim_count`.
    pub dims: [Dimension; MAX_INLINE_DIM_COUNT],
    /// Number of active dimensions stored in `dims` (`0..=4`).
    pub dim_count: u8,
}

impl InlineDims {
    /// Constructs an empty inline dimension list.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            dims: [Dimension(0); MAX_INLINE_DIM_COUNT],
            dim_count: 0,
        }
    }

    /// Constructs an inline dimension list from `slice`.
    ///
    /// # Assumptions
    ///
    /// - `slice.len() <= MAX_INLINE_DIM_COUNT`.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len() > MAX_INLINE_DIM_COUNT`, violating its Assumption.
    #[inline]
    pub fn from_slice(slice: &[Dimension]) -> Self {
        assert!(
            slice.len() <= MAX_INLINE_DIM_COUNT,
            "InlineDims holds at most {MAX_INLINE_DIM_COUNT} dimensions, got {}",
            slice.len()
        );
        let mut dims = [Dimension(0); MAX_INLINE_DIM_COUNT];
        dims[..slice.len()].copy_from_slice(slice);
        Self {
            dims,
            dim_count: slice.len() as u8,
        }
    }

    /// Returns the active dimensions as a borrowed slice.
    #[inline]
    pub fn as_slice(&self) -> &[Dimension] {
        let count = usize::from(self.dim_count).min(MAX_INLINE_DIM_COUNT);
        &self.dims[..count]
    }

    /// Returns the number of active dimensions stored inline.
    #[inline]
    pub const fn len(&self) -> usize {
        self.dim_count as usize
    }

    /// Returns `true` when no dimensions are stored inline.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.dim_count == 0
    }

    /// Returns an iterator over the active dimensions.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, Dimension> {
        self.as_slice().iter()
    }
}

impl Default for InlineDims {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

/// Physical stored-tile geometry for operands laid out in fixed-size tiles in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct StoredTileSpec {
    /// Number of logical rows stored in one physical tile.
    pub tile_row_count: u32,
    /// Number of logical columns stored in one physical tile.
    pub tile_col_count: u32,
}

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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// Separate physical buffer alignment when distinct from logical row alignment (for example,
    /// column-major operands whose buffer alignment reflects physical leading-axis strides).
    pub buffer_alignment: Option<ElemAlignment>,
    /// Physical stored-tile row and column counts when the operand is laid out in stored tiles.
    pub stored_tile: Option<StoredTileSpec>,
    /// How outer scale factors vary across the operand when block-scaled.
    pub outer_scale_spread: OuterScaleSpread,
    /// Dimensions whose extents remain statically specialized for binding (for example,
    /// block-factored quantized dimensions).
    pub static_dims: InlineDims,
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
            buffer_alignment: None,
            stored_tile: None,
            outer_scale_spread: OuterScaleSpread::Absent,
            static_dims: InlineDims::empty(),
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

    /// Sets the separate physical buffer [`ElemAlignment`] when distinct from `placement`.
    #[inline]
    pub fn with_buffer_alignment(self, buffer_alignment: ElemAlignment) -> Self {
        Self {
            buffer_alignment: Some(buffer_alignment),
            ..self
        }
    }

    /// Sets the physical [`StoredTileSpec`] of the bound buffer.
    #[inline]
    pub fn with_stored_tile(self, stored_tile: StoredTileSpec) -> Self {
        Self {
            stored_tile: Some(stored_tile),
            ..self
        }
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
    pub fn with_static_dims(self, static_dims: InlineDims) -> Self {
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

#[cfg(test)]
mod tests {
    use super::{InlineDims, OperandBindingSpec, StoredTileSpec};
    use crate::operand::TensorId;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Dimension;
    use cubecl::tile::layout::ElemAlignment;

    #[test]
    fn inline_dims_round_trips_empty_and_bounded_slices() {
        let empty = InlineDims::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_slice(), &[]);
        assert_eq!(empty, InlineDims::default());

        let dims = InlineDims::from_slice(&[Dimension(1), Dimension(3), Dimension(5)]);
        assert!(!dims.is_empty());
        assert_eq!(dims.len(), 3);
        assert_eq!(dims.as_slice(), &[Dimension(1), Dimension(3), Dimension(5)]);
    }

    #[test]
    #[should_panic(expected = "InlineDims holds at most 4 dimensions")]
    fn inline_dims_panics_past_capacity() {
        let _ = InlineDims::from_slice(&[
            Dimension(0),
            Dimension(1),
            Dimension(2),
            Dimension(3),
            Dimension(4),
        ]);
    }

    #[test]
    fn binding_spec_is_copy_and_carries_buffer_alignment_and_stored_tile() {
        let f16 = ElemType::Float(FloatKind::F16);
        let tile = StoredTileSpec {
            tile_row_count: 8,
            tile_col_count: 128,
        };
        let align = ElemAlignment::dense_rows(64);
        let spec = OperandBindingSpec::plain(TensorId::new(0), f16)
            .with_buffer_alignment(align)
            .with_stored_tile(tile)
            .with_static_dims(InlineDims::from_slice(&[Dimension(2)]));
        let copied = spec;
        assert_eq!(spec, copied);
        assert_eq!(copied.buffer_alignment, Some(align));
        assert_eq!(copied.stored_tile, Some(tile));
        assert_eq!(copied.static_dims.as_slice(), &[Dimension(2)]);
    }
}
