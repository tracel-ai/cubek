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

/// Constructs a packed [`StoredTensor`].
pub fn new_packed(
    words: PlainTensor,
    block_scales: PlainTensor,
    outer_scales: Option<PlainTensor>,
    scheme: QuantScheme,
    lined: Dimension,
    tiles: Option<StoredTiles>,
    dimensions: [(Dimension, usize); 2],
) -> StoredTensor {
    assert_eq!(
        outer_scales.is_some(),
        scheme.levels().count() > 1,
        "a two-level scheme carries a per-tensor scale and a one-level one does not"
    );
    StoredTensor {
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

/// Constructs a plain unscaled [`StoredTensor`].
pub fn new_plain(values: PlainTensor) -> StoredTensor {
    StoredTensor {
        repr: StoredRepr::Float(values),
    }
}

/// Validates and ingests a quantized matrix over `dimensions` as a [`StoredTensor`].
pub fn of_quantized(
    client: &Client,
    hw: &Hardware,
    values: TensorBinding,
    scheme: QuantScheme,
    block_scales: PlainTensor,
    outer_scales: Option<PlainTensor>,
    dimensions: [Dimension; 2],
) -> Result<StoredTensor, Decline> {
    if scaled::reads(&scheme, dimensions) {
        return scaled(values, scheme, block_scales, outer_scales, dimensions);
    }
    let lined = Operand::dimension_of(&scheme, dimensions).ok_or(SCALES_NOT_ALONG_WORDS)?;
    let operand = Operand::of_scheme(&scheme, lined, dimensions).ok_or(SCALES_NOT_ALONG_WORDS)?;
    let expected_levels = scheme.levels().count();
    if outer_scales.is_some() != (expected_levels > 1) {
        return Err(SCALES_NOT_ALONG_WORDS);
    }
    let lined_at = usize::from(lined == dimensions[1]);
    let shape = PlainTensor::new(values.clone(), WORD).shape();
    if miscounts_rows(&scheme, outer_scales.as_ref(), lined_at, shape.as_slice()) {
        return Err(SCALES_NOT_ALONG_WORDS);
    }
    if values.tiling.is_tiled() {
        let words = PlainTensor::new(values, WORD);
        let shape = words.shape();
        if shape.rank() != 2 {
            return Err(STORED_TILES_UNREAD);
        }
        let sized = [(dimensions[0], shape[0]), (dimensions[1], shape[1])];
        let tiles = read_in_tiles(hw, sized, operand, &words.meta())?;
        return of_tile_order(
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
    let raw_words = stored_words(values, &scheme)?;
    if !raw_words.is_nonoverlapping() {
        return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
    }
    let words = raw_words.in_buffer_order();
    if !words.is_contiguous() {
        return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
    }
    Ok(new_packed(
        words,
        scales_in_rows(client, block_scales)?,
        outer_scales.map(|scales| in_one_column(client, scales)),
        scheme,
        lined,
        None,
        [(dimensions[0], shape[0]), (dimensions[1], shape[1])],
    ))
}

/// Resolves tile order and load width for a storage-tiled packed matrix.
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

/// A matrix of 8-bit floats over `dimensions`, under one level of scales constant along the
/// contraction, read where they lie.
fn scaled(
    values: TensorBinding,
    scheme: QuantScheme,
    scales: PlainTensor,
    outer_scales: Option<PlainTensor>,
    dimensions: [Dimension; 2],
) -> Result<StoredTensor, Decline> {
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
    // Never a copy: a producer writes its scales through this binding.
    if scales.elem() != expected_scale_elem
        || scales.shape().num_elements() != expected_scales
        || scales.column_step().is_none()
    {
        return Err(SCALES_WITHIN_CONTRACTION);
    }
    Ok(StoredTensor {
        repr: StoredRepr::Scaled(Box::new(ScaledMatrix {
            values,
            scheme,
            scales,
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
) -> Result<StoredTensor, Decline> {
    let block_scales = match tiles.order.scales_in_tiles() {
        true => Ok(bound_to_whole_words(block_scales)),
        false => scales_in_rows(client, block_scales),
    }?;
    Ok(new_packed(
        words,
        block_scales,
        outer_scales.map(|scales| in_one_column(client, scales)),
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

/// Whether `outer_scales`, where `scheme` varies them by row, are not one for each row of the
/// matrix of `shape` whose words run along its dimension `lined_at`.
fn miscounts_rows(
    scheme: &QuantScheme,
    outer_scales: Option<&PlainTensor>,
    lined_at: usize,
    shape: &[usize],
) -> bool {
    let by_row = scheme
        .levels()
        .nth(1)
        .and_then(|level| Operand::constant_along(&level, lined_at))
        .flatten()
        .is_some();
    by_row
        && shape.len() == 2
        && outer_scales.is_some_and(|scales| scales.shape().num_elements() != shape[1 - lined_at])
}

/// Block scales laid in rows, one matrix of them, as rows of `u32` words.
fn scales_in_rows(client: &Client, scales: PlainTensor) -> Result<PlainTensor, Decline> {
    if scales.binding().shape.rank() != 2 || !scales.is_nonoverlapping() {
        return Err(PACKED_NOT_ONE_MATRIX_IN_ROWS);
    }
    Ok(in_rows_of_words(client, scales.in_buffer_order()))
}

/// `scales` starting on a `u32` word, read where they lie when each row is whole words of its
/// own, else dense, where a row may end inside a word. An allocator pitches a weight's rows, and
/// a copy here would run again at every launch.
fn in_rows_of_words(client: &Client, scales: PlainTensor) -> PlainTensor {
    bound_to_whole_words(match scales.rows_are_whole_words() {
        true => scales,
        false => scales.make_dense_aligned(client, WORD.size() as u64),
    })
}

/// `scales` as one column, read where it lies when one step reaches every scale.
fn in_one_column(client: &Client, scales: PlainTensor) -> PlainTensor {
    bound_to_whole_words(match scales.column_step() {
        Some(_) => scales,
        None => scales.make_contiguous(client),
    })
}

/// `tensor`, its binding ending on the `u32` word holding its last element without
/// underflowing `handle.size` or widening an existing `offset_end` sub-slice.
fn bound_to_whole_words(tensor: PlainTensor) -> PlainTensor {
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::{BlockScale, BlockSize, ScaleDtype};
    use cubecl::std::tensor::TensorHandle;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_test_utils::client;

    #[test]
    fn bound_to_whole_words_does_not_underflow_tight_unaligned_buffer() {
        let client = client();
        let u8_elem = ElemType::UInt(UIntKind::U8);
        // Existing sub-slice `offset_end` must never be widened even when rounding to 4B would
        // want 1 extra byte past the slice's end.
        let mut binding = TensorHandle::zeros(&client, vec![3], u8_elem).binding();
        let tight_end = Some(binding.handle.size - 3);
        binding.handle.offset_end = tight_end;
        let bounded = bound_to_whole_words(PlainTensor::new(binding, u8_elem));
        assert_eq!(bounded.binding().handle.offset_end, tight_end);

        // Tight handle (`size == 3`, `offset_end == None`): `bytes.next_multiple_of(4) == 4 > 3`
        // must clamp cleanly to `offset_end == Some(0)` without underflow.
        let mut binding = TensorHandle::zeros(&client, vec![3], u8_elem).binding();
        binding.handle.size = 3;
        binding.handle.offset_end = None;
        let tight = bound_to_whole_words(PlainTensor::new(binding, u8_elem));
        assert_eq!(tight.binding().handle.offset_end, Some(0));
    }

    /// The strides `of_quantized` binds four rows of eight NVFP4 scales at, handed `pitch_bytes`
    /// apart.
    fn bound_scale_strides(pitch_bytes: usize) -> Vec<usize> {
        let client = client();
        let u8_elem = ElemType::UInt(UIntKind::U8);
        let stored = StoredTensor::of_quantized(
            &client,
            &Hardware::from_client(&client),
            PlainTensor::zeros(&client, &[4, 128], [16, 1], WORD).into_binding(),
            tile_order::nvfp4_row_scheme(),
            PlainTensor::zeros(&client, &[4, 8], [pitch_bytes, 1], u8_elem),
            Some(PlainTensor::zeros(
                &client,
                &[1, 1],
                [1, 1],
                ElemType::Float(FloatKind::F32),
            )),
            [M, K],
        )
        .expect("a packed matrix in rows");
        let scales = stored.scales().next().expect("block scales");
        scales.binding().strides.to_vec()
    }

    #[test]
    fn scale_rows_of_whole_words_are_read_where_they_lie() {
        assert_eq!(bound_scale_strides(64), [64, 1]);
    }

    #[test]
    fn scale_rows_starting_inside_a_word_are_copied_dense() {
        assert_eq!(bound_scale_strides(9), [8, 1]);
    }

    #[test]
    fn a_pitched_column_of_outer_scales_is_read_where_it_lies() {
        let client = client();
        let float = ElemType::Float(FloatKind::F32);
        let column = |shape: [usize; 2], strides: [usize; 2]| {
            let scales = PlainTensor::zeros(&client, &shape, strides, float);
            in_one_column(&client, scales).binding().strides.to_vec()
        };
        assert_eq!(column([4, 1], [16, 1]), [16, 1]);
    }

    #[test]
    fn pitched_rows_of_outer_scales_are_copied_dense() {
        let client = client();
        let float = ElemType::Float(FloatKind::F32);
        let scales = PlainTensor::zeros(&client, &[2, 3], [16, 1], float);
        let scales = in_one_column(&client, scales);
        assert_eq!(scales.binding().strides.to_vec(), [3, 1]);
    }

    #[test]
    fn dense_scale_rows_starting_off_a_word_are_copied_onto_one() {
        let client = client();
        let u8_elem = ElemType::UInt(UIntKind::U8);
        let mut binding = PlainTensor::zeros(&client, &[5, 8], [8, 1], u8_elem).into_binding();
        binding.shape = [4, 8].into();
        binding.handle.offset_start = Some(2);
        let scales = in_rows_of_words(&client, PlainTensor::new(binding, u8_elem));
        assert!(scales.start_bytes().is_multiple_of(4));
    }

    #[test]
    fn row_scales_other_than_one_a_row_decline() {
        let client = client();
        let float = ElemType::Float(FloatKind::F32);
        let u8_elem = ElemType::UInt(UIntKind::U8);
        let block = tile_order::nvfp4_row_scheme()
            .levels()
            .next()
            .expect("block scales");
        let row = BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32);
        let err = StoredTensor::of_quantized(
            &client,
            &Hardware::from_client(&client),
            PlainTensor::zeros(&client, &[4, 16], [16, 1], WORD).into_binding(),
            tile_order::nvfp4_row_scheme().with_levels([block, row]),
            PlainTensor::zeros(&client, &[4, 8], [16, 1], u8_elem),
            Some(PlainTensor::zeros(&client, &[3, 1], [1, 1], float)),
            [M, K],
        )
        .unwrap_err();
        assert_eq!(err, SCALES_NOT_ALONG_WORDS);
    }

    /// 8-bit floats of four rows as `of_quantized` reads them under `scales`.
    fn scaled_under(scales: [usize; 2], strides: [usize; 2]) -> Result<StoredTensor, Decline> {
        let client = client();
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let float = ElemType::Float(FloatKind::F32);
        StoredTensor::of_quantized(
            &client,
            &Hardware::from_client(&client),
            PlainTensor::zeros(&client, &[4, 64], [64, 1], e4m3).into_binding(),
            QuantScheme::fp8_per_row().with_store(QuantStore::Native),
            PlainTensor::zeros(&client, &scales, strides, float),
            None,
            [M, K],
        )
    }

    #[test]
    fn a_pitched_column_of_8_bit_float_scales_is_read_where_it_lies() {
        let stored = scaled_under([4, 1], [4, 1]).expect("one column");
        let scales = stored.scales().next().expect("scales");
        assert_eq!(scales.binding().strides.to_vec(), [4, 1]);
    }

    #[test]
    fn pitched_rows_of_8_bit_float_scales_decline() {
        let err = scaled_under([2, 2], [4, 1]).unwrap_err();
        assert_eq!(err, SCALES_WITHIN_CONTRACTION);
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
