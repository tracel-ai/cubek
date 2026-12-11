//! Constructors and ingestion validation for [`StoredTensor`].

use super::super::PlainTensor;
use super::super::scaled::{self, SCALES_WITHIN_CONTRACTION};
use super::base::{
    PACKED_NOT_ONE_MATRIX_IN_ROWS, PackedMatrix, SCALES_NOT_ALONG_WORDS, STORED_TILES_UNREAD,
    ScaledMatrix, StoredRepr, StoredTensor, StoredTiles, WORD,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, IntKind, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Dimension;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubek_std::Hardware;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::K;

impl StoredTensor {
    /// A packed matrix over `dimensions`, each with its extent, its words running along `lined`
    /// under `scheme`.
    ///
    /// # Assumptions
    ///
    /// - `outer_scales` is given where `scheme` has two levels, and only there.
    /// - `scheme` reads words along `lined` over `dimensions` ([`Operand::of_scheme`]), and, in
    ///   `tiles`, in their order ([`Operand::in_tile_order`]).
    ///
    /// # Panics
    ///
    /// Outer scales given for a one-level scheme, or none for a two-level one.
    pub fn new(
        words: PlainTensor,
        block_scales: PlainTensor,
        outer_scales: Option<PlainTensor>,
        scheme: QuantScheme,
        lined: Dimension,
        tiles: Option<StoredTiles>,
        dimensions: [(Dimension, usize); 2],
    ) -> Self {
        assert_eq!(
            outer_scales.is_some(),
            scheme.levels().count() > 1,
            "a two-level scheme carries a per-tensor scale and a one-level one does not"
        );
        Self {
            repr: StoredRepr::Packed(Box::new(PackedMatrix {
                words,
                scheme,
                block_scales,
                outer_scales,
                matrix: dimensions,
                lined,
                tiles,
                stack: None,
                window: None,
            })),
        }
    }

    /// A plain unscaled operand: `values` as they are, carrying no quantization scheme.
    pub fn plain(values: PlainTensor) -> Self {
        Self {
            repr: StoredRepr::Float(values),
        }
    }

    /// A quantized matrix over `dimensions`, in the order its shape states them, as a framework
    /// stores one: 8-bit floats under contraction-constant scales, or packed words in rows or tile
    /// order.
    ///
    /// # Errors
    ///
    /// [`SCALES_WITHIN_CONTRACTION`], [`SCALES_NOT_ALONG_WORDS`],
    /// [`PACKED_NOT_ONE_MATRIX_IN_ROWS`], and [`STORED_TILES_UNREAD`].
    pub fn of_quantized(
        client: &Client,
        hw: &Hardware,
        values: TensorBinding,
        scheme: QuantScheme,
        block_scales: PlainTensor,
        outer_scales: Option<PlainTensor>,
        dimensions: [Dimension; 2],
    ) -> Result<Self, Decline> {
        if scaled::reads(&scheme, dimensions) {
            return Self::scaled(
                client,
                values,
                scheme,
                block_scales,
                outer_scales,
                dimensions,
            );
        }
        let lined = Operand::dimension_of(&scheme, dimensions).ok_or(SCALES_NOT_ALONG_WORDS)?;
        let operand =
            Operand::of_scheme(&scheme, lined, dimensions).ok_or(SCALES_NOT_ALONG_WORDS)?;
        let expected_levels = scheme.levels().count();
        if outer_scales.is_some() != (expected_levels > 1) {
            return Err(SCALES_NOT_ALONG_WORDS);
        }
        if values.tiling.is_tiled() {
            let words = PlainTensor::new(values, WORD);
            let shape = words.shape();
            if shape.rank() != 2 {
                return Err(STORED_TILES_UNREAD);
            }
            let sized = [(dimensions[0], shape[0]), (dimensions[1], shape[1])];
            let tiles = Self::read_in_tiles(hw, sized, operand, &words.meta())?;
            return Self::of_tile_order(
                client,
                words,
                block_scales,
                outer_scales,
                scheme,
                operand,
                (tiles, sized),
            );
        }
        let shape = values.shape.clone();
        if shape.rank() != 2 {
            return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
        }
        let raw_words = Self::stored_words(values, &scheme)?;
        if !raw_words.is_nonoverlapping() {
            return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
        }
        let words = raw_words.in_buffer_order();
        if !words.is_contiguous() {
            return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
        }
        if block_scales.binding().shape.rank() != 2 || !block_scales.is_nonoverlapping() {
            return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
        }
        let in_rows_of_words =
            |scale: PlainTensor| Self::bound_to_whole_words(scale.make_contiguous(client));
        Ok(Self::new(
            words,
            in_rows_of_words(block_scales.in_buffer_order()),
            outer_scales.map(in_rows_of_words),
            scheme,
            lined,
            None,
            [(dimensions[0], shape[0]), (dimensions[1], shape[1])],
        ))
    }

    /// Where the words of a matrix `sized` so, read as `operand` in rows, lie in the tile order
    /// `matrix` states ([`TileOrder::of_operand`]), and what one load of `hw` takes of them.
    ///
    /// # Errors
    ///
    /// [`STORED_TILES_UNREAD`].
    pub fn read_in_tiles(
        hw: &Hardware,
        sized: [(Dimension, usize); 2],
        operand: Operand,
        matrix: &Metadata,
    ) -> Result<StoredTiles, Decline> {
        let (k, across, matrix) = match sized {
            [(K, k), (across, _)] => (k, across, matrix.clone()),
            [(across, _), (K, k)] => (k, across, tile_order::swapped(matrix)),
            _ => return Err(STORED_TILES_UNREAD),
        };
        let block = operand.grouping(K, k).ok_or(STORED_TILES_UNREAD)?;
        let order = TileOrder::of_operand(&operand, &matrix).ok_or(STORED_TILES_UNREAD)?;
        if order.block() != block {
            return Err(STORED_TILES_UNREAD);
        }
        let words = hw.load_values(WORD);
        operand
            .in_tile_order(order, across, words)
            .ok_or(STORED_TILES_UNREAD)?;
        Ok(StoredTiles {
            order,
            across,
            words,
        })
    }
}

impl StoredTensor {
    /// A matrix of 8-bit floats over `dimensions`, under one level of scales constant along the
    /// contraction.
    fn scaled(
        client: &Client,
        values: TensorBinding,
        scheme: QuantScheme,
        scales: PlainTensor,
        outer_scales: Option<PlainTensor>,
        dimensions: [Dimension; 2],
    ) -> Result<Self, Decline> {
        if outer_scales.is_some() {
            return Err(SCALES_WITHIN_CONTRACTION);
        }
        let element = scaled::element(&scheme).ok_or(SCALES_WITHIN_CONTRACTION)?;
        let scaled_along =
            scaled::scaled_along(&scheme, dimensions).ok_or(SCALES_WITHIN_CONTRACTION)?;
        let values = scaled::bytes_of(values, &scheme, element)?;
        let shape = values.shape();
        if shape.len() < 2 {
            return Err(SCALES_WITHIN_CONTRACTION);
        }
        let extents = [shape[shape.len() - 2], shape[shape.len() - 1]];
        let expected_scales = match scaled_along {
            None => 1,
            Some(dim) if dim == dimensions[0] => extents[0],
            Some(_) => extents[1],
        };
        let level = scheme.levels().next().ok_or(SCALES_WITHIN_CONTRACTION)?;
        let expected_scale_elem = ElemType::from_scale_dtype(level.dtype);
        if scales.elem() != expected_scale_elem || scales.shape().num_elements() != expected_scales
        {
            return Err(SCALES_WITHIN_CONTRACTION);
        }
        Ok(Self {
            repr: StoredRepr::Scaled(Box::new(ScaledMatrix {
                values,
                scheme,
                scales: scales.make_contiguous(client),
                matrix: [(dimensions[0], extents[0]), (dimensions[1], extents[1])],
                scaled_along,
            })),
        })
    }

    /// A quantized matrix whose `words` are laid in tile order.
    fn of_tile_order(
        client: &Client,
        words: PlainTensor,
        block_scales: PlainTensor,
        outer_scales: Option<PlainTensor>,
        scheme: QuantScheme,
        operand: Operand,
        (tiles, sized): (StoredTiles, [(Dimension, usize); 2]),
    ) -> Result<Self, Decline> {
        let in_rows_of_words =
            |scale: PlainTensor| Self::bound_to_whole_words(scale.make_contiguous(client));
        let block_scales = match tiles.order.scales_in_tiles() {
            true => Self::bound_to_whole_words(block_scales),
            false => {
                if block_scales.binding().shape.rank() != 2 || !block_scales.is_nonoverlapping() {
                    return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
                }
                in_rows_of_words(block_scales.in_buffer_order())
            }
        };
        Ok(Self::new(
            words,
            block_scales,
            outer_scales.map(in_rows_of_words),
            scheme,
            operand.lined(),
            Some(tiles),
            sized,
        ))
    }

    /// The values of a quantized matrix bound under its logical shape as stored elements/words.
    fn stored_words(values: TensorBinding, scheme: &QuantScheme) -> Result<PlainTensor, Decline> {
        let packed = |mut values: TensorBinding, packed_dim: usize, elem: ElemType| {
            let rank = values.shape.rank();
            if packed_dim >= rank {
                return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
            }
            let dim = rank - packed_dim - 1;
            values.shape[dim] = values.shape[dim].div_ceil(scheme.num_quants());
            Ok(PlainTensor::new(values, elem))
        };
        match (scheme.store, scheme.value) {
            (QuantStore::Native, QuantValue::Q8F | QuantValue::Q8S) => {
                Ok(PlainTensor::new(values, ElemType::Int(IntKind::I8)))
            }
            (QuantStore::Native, QuantValue::E4M3 | QuantValue::E5M2) => {
                Ok(PlainTensor::new(values, ElemType::UInt(UIntKind::U8)))
            }
            (QuantStore::PackedU32(packed_dim), _) => packed(values, packed_dim, WORD),
            (QuantStore::PackedNative(packed_dim), QuantValue::E2M1) => {
                packed(values, packed_dim, ElemType::UInt(UIntKind::U8))
            }
            _ => Err(SCALES_NOT_ALONG_WORDS),
        }
    }

    /// `tensor`, its binding ending on the `u32` word holding its last element without
    /// underflowing `handle.size` or widening an existing `offset_end` sub-slice.
    pub(super) fn bound_to_whole_words(tensor: PlainTensor) -> PlainTensor {
        let elem = tensor.elem();
        let mut binding = tensor.into_binding();
        let (shape, strides) = (&binding.shape, &binding.strides);
        let elements = match shape.num_elements() {
            0 => 0,
            _ => {
                1 + (0..shape.rank())
                    .map(|dim| (shape[dim] - 1) * strides[dim])
                    .sum::<usize>()
            }
        };
        let bytes = (elements * elem.size()) as u64;
        let handle = &mut binding.handle;
        let start = handle.offset_start.unwrap_or(0);
        let desired_end = start.saturating_add(bytes.next_multiple_of(4));
        let current_end = handle.size.saturating_sub(handle.offset_end.unwrap_or(0));
        // Never exceed the handle's size or widen an existing tighter `offset_end`.
        let clamped_end = desired_end.min(current_end).min(handle.size);
        handle.offset_end = Some(handle.size.saturating_sub(clamped_end));
        PlainTensor::new(binding, elem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubecl::std::tensor::TensorHandle;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_test_utils::client;

    #[test]
    fn bound_to_whole_words_does_not_underflow_tight_unaligned_buffer() {
        let client = client();
        let u8_elem = ElemType::UInt(UIntKind::U8);
        // Existing sub-slice `offset_end` must never be widened even when rounding to 4B would
        // want 1 extra byte past the slice's end.
        let plain = PlainTensor::from_handle(TensorHandle::zeros(&client, vec![3], u8_elem));
        let original_end = plain.binding().handle.offset_end;
        let bounded = StoredTensor::bound_to_whole_words(plain);
        assert_eq!(bounded.binding().handle.offset_end, original_end);

        // Tight handle (`size == 3`, `offset_end == None`): `bytes.next_multiple_of(4) == 4 > 3`
        // must clamp cleanly to `offset_end == Some(0)` without underflow.
        let mut binding = TensorHandle::zeros(&client, vec![3], u8_elem).binding();
        binding.handle.size = 3;
        binding.handle.offset_end = None;
        let tight = StoredTensor::bound_to_whole_words(PlainTensor::new(binding, u8_elem));
        assert_eq!(tight.binding().handle.offset_end, Some(0));
    }

    #[test]
    fn scaled_rejects_outer_scales_and_wrong_scale_count() {
        let client = client();
        let hw = Hardware::from_client(&client);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let values = PlainTensor::zeros(&client, &[4, 64], [64, 1], e4m3).into_binding();
        let scheme = QuantScheme::fp8_per_row().with_store(QuantStore::Native);

        // Passing outer scales to a 1-level scaled FP8 scheme declines.
        let err = StoredTensor::of_quantized(
            &client,
            &hw,
            values.clone(),
            scheme,
            PlainTensor::zeros(&client, &[4, 1], [1, 1], f32_elem),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], f32_elem)),
            [M, K],
        )
        .unwrap_err();
        assert_eq!(err, SCALES_WITHIN_CONTRACTION);

        // Wrong scale count (2 instead of 4) declines.
        let err = StoredTensor::of_quantized(
            &client,
            &hw,
            values,
            scheme,
            PlainTensor::zeros(&client, &[2, 1], [1, 1], f32_elem),
            None,
            [M, K],
        )
        .unwrap_err();
        assert_eq!(err, SCALES_WITHIN_CONTRACTION);
    }
}
