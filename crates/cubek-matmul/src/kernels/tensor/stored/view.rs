//! View transforms and block-split / slab / batch / window layout helpers for [`StoredTensor`].

use super::super::PlainTensor;
use super::base::{
    PACKED_BATCH_UNREAD, PACKED_STACK_UNREAD, PackedStack, RowWindow, StoredRead, StoredRepr,
    StoredTensor, StoredTiles, matrix_of, packed_ref,
};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::BlockSize;
use cubecl::tile::Dimension;
use cubecl::tile::Projection;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::{AxesBuilder, Offset, PhysicalAxisMap};
use cubecl::zspace::metadata::Metadata;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order::TileOrder;
use cubek_std::matmul_dimensions::{EXPERT, K, blocked};

/// No slab splits a read, a scale block or a word of block scales; in tile order each slab is whole
/// strips (rows of tiles) with a single column role.
pub fn slabs_are_whole(operand: &Operand, along: Dimension, extent: usize, slabs: usize) -> bool {
    if slabs == 0 || !extent.is_multiple_of(slabs) {
        return false;
    }
    let slab = extent / slabs;
    let blocks_whole = operand.grouping(along, extent).is_none_or(|block| {
        slab.is_multiple_of(block) && (slab / block).is_multiple_of(operand.scales_per_word())
    });
    let strips_whole = operand.tile_order().is_none_or(|order| {
        along != operand.lined()
            && order.roles() == ColumnRoles::Single
            && order.holds_whole_strips(slab)
    });
    slab.is_multiple_of(operand.read(along)) && blocks_whole && strips_whole
}

/// For a stack, the whole matrix's layout split into one layout per slab; for one matrix, the layout
/// unchanged.
fn stated_by_slab(
    slabs: Option<usize>,
    rows: usize,
    stated: impl Fn(usize) -> Option<Metadata>,
) -> Option<Metadata> {
    let whole = stated(slabs.unwrap_or(1) * rows)?;
    match slabs {
        Some(slabs) => Some(
            TileOrder::stacked(&whole, slabs)
                .expect("a stack in tile order is whole strips a slab, as `stacked` admits"),
        ),
        None => Some(whole),
    }
}

/// Reads `tensor` as `slabs` matrices laid end to end along `along`.
pub fn stacked(
    tensor: StoredTensor,
    slabs: usize,
    along: Dimension,
) -> Result<StoredTensor, Decline> {
    let StoredRead::Blocks(operand) = tensor.read() else {
        return Err(PACKED_STACK_UNREAD);
    };
    let extent = tensor.matrix_extent(along);
    if !slabs_are_whole(&operand, along, extent, slabs) {
        return Err(PACKED_STACK_UNREAD);
    }
    let slab = extent / slabs;
    let StoredRepr::Packed(mut packed) = tensor.repr else {
        return Err(PACKED_STACK_UNREAD);
    };
    packed.matrix = packed
        .matrix
        .map(|(dimension, extent)| (dimension, if dimension == along { slab } else { extent }));
    packed.stack = Some(PackedStack::Slabs { slabs, along });
    Ok(StoredTensor {
        repr: StoredRepr::Packed(packed),
    })
}

/// Reads `tensor` as `batches` matrices laid end to end along its rows.
pub fn batched(
    tensor: StoredTensor,
    batches: usize,
    dimension: Dimension,
) -> Result<StoredTensor, Decline> {
    let StoredRepr::Packed(mut packed) = tensor.repr else {
        return Err(PACKED_BATCH_UNREAD);
    };
    let rows_dimension = other_dimension_of(packed.matrix, packed.lined);
    let rows = extent_of(packed.matrix, rows_dimension);
    let unread = packed.tiles.is_some()
        || (packed.outer_scales.is_some()
            && batches != 1
            && !packed
                .scheme
                .levels()
                .skip(1)
                .all(|level| level.size == BlockSize::TENSOR))
        || packed.stack.is_some()
        || packed.window.is_some()
        || batches == 0
        || !rows.is_multiple_of(batches);
    if unread {
        return Err(PACKED_BATCH_UNREAD);
    }
    let pitch = rows / batches;
    packed.matrix = packed
        .matrix
        .map(|(own, extent)| (own, if own == rows_dimension { pitch } else { extent }));
    packed.stack = Some(PackedStack::Batch {
        batches,
        pitch,
        dimension,
    });
    Ok(StoredTensor {
        repr: StoredRepr::Packed(packed),
    })
}

/// Restricts `tensor` to rows `at..at + count` read where they lie.
pub fn window(tensor: StoredTensor, at: usize, count: usize) -> Result<StoredTensor, Decline> {
    let StoredRepr::Packed(mut packed) = tensor.repr else {
        return Err(PACKED_BATCH_UNREAD);
    };
    let rows_dimension = other_dimension_of(packed.matrix, packed.lined);
    let stored = extent_of(packed.matrix, rows_dimension);
    let unread = packed.tiles.is_some()
        || packed.outer_scales.is_some()
        || matches!(packed.stack, Some(PackedStack::Slabs { .. }))
        || packed.window.is_some()
        || at.checked_add(count).is_none_or(|end| end > stored)
        || i32::try_from(at).is_err();
    if unread {
        return Err(PACKED_BATCH_UNREAD);
    }
    packed.matrix = packed.matrix.map(|(dimension, extent)| {
        (
            dimension,
            if dimension == rows_dimension {
                count
            } else {
                extent
            },
        )
    });
    packed.window = Some(RowWindow { at, stored });
    Ok(StoredTensor {
        repr: StoredRepr::Packed(packed),
    })
}

/// Renames dimension `from` to `to` across `tensor`'s stored layout metadata.
pub fn renamed(tensor: StoredTensor, from: Dimension, to: Dimension) -> StoredTensor {
    let rename = |dimension: Dimension| if dimension == from { to } else { dimension };
    let repr = match tensor.repr {
        StoredRepr::Float(values) => StoredRepr::Float(values),
        StoredRepr::Scaled(mut scaled) => {
            scaled.matrix = scaled
                .matrix
                .map(|(dimension, extent)| (rename(dimension), extent));
            scaled.scaled_along = scaled.scaled_along.map(rename);
            StoredRepr::Scaled(scaled)
        }
        StoredRepr::Packed(mut packed) => {
            packed.lined = rename(packed.lined);
            packed.tiles = packed.tiles.map(|tiles| StoredTiles {
                across: rename(tiles.across),
                ..tiles
            });
            packed.matrix = packed
                .matrix
                .map(|(dimension, extent)| (rename(dimension), extent));
            packed.stack = packed.stack.map(|stack| match stack {
                PackedStack::Slabs { slabs, along } => PackedStack::Slabs {
                    slabs,
                    along: rename(along),
                },
                PackedStack::Batch {
                    batches,
                    pitch,
                    dimension,
                } => PackedStack::Batch {
                    batches,
                    pitch,
                    dimension: rename(dimension),
                },
            });
            StoredRepr::Packed(packed)
        }
    };
    StoredTensor { repr }
}

/// Restates dense row-major dimensions in the block-split space of `tensor`.
pub fn restated_dims(
    tensor: &StoredTensor,
    rows: (Dimension, usize),
    columns: (Dimension, usize),
    step: usize,
) -> Vec<(Dimension, usize, usize)> {
    let mut dims = Vec::new();
    for ((dimension, extent), dimension_step) in [(rows, step), (columns, 1)] {
        let [(blocks, block_count), (inside, inside_count)] =
            tensor.operand().dimensions(dimension, extent);
        if block_count > 1 {
            dims.push((blocks, block_count, inside_count * dimension_step));
        }
        dims.push((inside, inside_count, dimension_step));
    }
    dims
}

/// Restates a dense `plain` tensor over the block-split dimensions of `tensor`.
pub fn restated(
    tensor: &StoredTensor,
    plain: &PlainTensor,
    rows: (Dimension, usize),
    columns: (Dimension, usize),
) -> (PlainTensor, Vec<Dimension>) {
    let dense = plain.as_rows(rows.1, columns.1);
    let dims = restated_dims(tensor, rows, columns, dense.binding().strides[0]);
    let meta = Metadata::new(
        dims.iter()
            .map(|&(_, extent, _)| extent)
            .collect::<Vec<_>>(),
        dims.iter()
            .map(|&(_, _, stride)| stride)
            .collect::<Vec<_>>(),
    );
    (
        dense.viewed(meta),
        dims.iter().map(|&(dimension, _, _)| dimension).collect(),
    )
}

pub fn stack_dimension(tensor: &StoredTensor) -> Option<Dimension> {
    match packed_ref(tensor).stack {
        Some(PackedStack::Slabs { .. }) => Some(EXPERT),
        Some(PackedStack::Batch { dimension, .. }) => Some(dimension),
        None => None,
    }
}

pub fn stack_dim(tensor: &StoredTensor) -> AxesBuilder {
    match stack_dimension(tensor) {
        Some(dimension) => Projection::axes().axis(PhysicalAxisMap::of(dimension)),
        None => Projection::axes(),
    }
}

pub fn stacked_dimensions(
    tensor: &StoredTensor,
    dimensions: &[Dimension],
) -> impl Iterator<Item = Dimension> {
    stack_dimension(tensor)
        .into_iter()
        .chain(dimensions.iter().copied())
}

pub fn values_in_tiles(
    tensor: &StoredTensor,
    order: TileOrder,
    words_per_load: usize,
    by_role: bool,
) -> Metadata {
    let (k, across) = (tensor.matrix_extent(K), other_dimension(tensor, K));
    stated_by_slab(tensor.slabs(), tensor.matrix_extent(across), |rows| {
        Some(match by_role {
            true => order.kernel_values_read_by_role(k, (across, rows), words_per_load),
            false => order.kernel_values_read(k, (across, rows), words_per_load),
        })
    })
    .expect("tile order states the values of any matrix it stores")
}

pub fn scales_in_tiles(
    tensor: &StoredTensor,
    rows_a_read: usize,
    by_role: bool,
) -> Option<Metadata> {
    let (k, across) = (tensor.matrix_extent(K), other_dimension(tensor, K));
    let order = packed_ref(tensor).tiles?.order;
    stated_by_slab(
        tensor.slabs(),
        tensor.matrix_extent(across),
        |rows| match by_role {
            true => order.kernel_scales_read_by_role(k, (across, rows), rows_a_read),
            false => order.kernel_scales_read(k, (across, rows), rows_a_read),
        },
    )
}

pub fn per_slab(tensor: &StoredTensor, binding: TensorBinding) -> TensorBinding {
    let packed = packed_ref(tensor);
    let (count, step) = match packed.stack {
        None => return binding,
        Some(PackedStack::Slabs { slabs, along }) => {
            let dim = usize::from(along == packed.lined);
            (slabs, binding.shape[dim] * binding.strides[dim])
        }
        Some(PackedStack::Batch { batches, pitch, .. }) => (batches, pitch * binding.strides[0]),
    };
    let lead = |first: usize, dims: &[usize]| [&[first][..], dims].concat();
    TensorBinding {
        shape: lead(count, &binding.shape).into(),
        strides: lead(step, &binding.strides).into(),
        ..binding
    }
}

pub fn rows_dimension(tensor: &StoredTensor) -> Dimension {
    other_dimension(tensor, packed_ref(tensor).lined)
}

pub fn stored_rows(tensor: &StoredTensor) -> usize {
    packed_ref(tensor)
        .window
        .map_or(tensor.matrix_extent(rows_dimension(tensor)), |window| {
            window.stored
        })
}

/// Whether a scale of `tensor` groups its rows.
pub fn rows_grouped(tensor: &StoredTensor, rows_along: Dimension) -> bool {
    tensor
        .operand()
        .grouping(rows_along, tensor.matrix_extent(rows_along))
        .is_some()
}

/// Rows no scale groups are one axis alone, which a table of row runs can place a window along.
pub fn rows_dim(tensor: &StoredTensor, rows_along: Dimension) -> PhysicalAxisMap {
    let rows = match rows_grouped(tensor, rows_along) {
        true => dim(tensor, rows_along),
        false => PhysicalAxisMap::of(blocked(rows_along).1),
    };
    match packed_ref(tensor).window {
        Some(_) => rows.shifted(Offset::Dynamic),
        None => rows,
    }
}

pub fn runtime_offsets(tensor: &StoredTensor) -> Vec<i32> {
    packed_ref(tensor)
        .window
        .map(|window| vec![i32::try_from(window.at).expect("a window's start fits an i32")])
        .unwrap_or_default()
}

pub fn other_dimension(tensor: &StoredTensor, dimension: Dimension) -> Dimension {
    other_dimension_of(matrix_of(tensor), dimension)
}

pub fn dim(tensor: &StoredTensor, dimension: Dimension) -> PhysicalAxisMap {
    PhysicalAxisMap::split(
        &tensor
            .operand()
            .dimensions(dimension, tensor.matrix_extent(dimension)),
    )
}

fn other_dimension_of(matrix: [(Dimension, usize); 2], dimension: Dimension) -> Dimension {
    match matrix {
        [(first, _), (second, _)] if first == dimension => second,
        [(first, _), _] => first,
    }
}

fn extent_of(matrix: [(Dimension, usize); 2], dimension: Dimension) -> usize {
    matrix
        .iter()
        .find(|&&(own, _)| own == dimension)
        .map(|&(_, extent)| extent)
        .unwrap_or_else(|| panic!("{dimension:?} is not one of the matrix's dimensions"))
}

#[cfg(test)]
mod tests {
    use super::super::base::WORD;
    use super::*;
    use cubecl::ir::{ElemType, UIntKind};
    use cubek_std::layout::tile_order::{TileWords, nvfp4_scheme};
    use cubek_std::matmul_dimensions::N;
    use cubek_test_utils::client;

    const DEPTH: usize = 256;
    const ROWS: usize = 24;

    fn in_rows() -> Operand {
        Operand::of_scheme(&nvfp4_scheme(), K, [K, N]).expect("NVFP4 blocks k")
    }

    fn in_tiles() -> (Operand, TileOrder) {
        let order = TileOrder::laid(&nvfp4_scheme(), TileWords::RowByRow, (128, 8))
            .expect("NVFP4 is tile order");
        let operand = in_rows()
            .in_tile_order(order, N, 4)
            .expect("tile order is read");
        (operand, order)
    }

    fn tiles() -> StoredTiles {
        StoredTiles {
            order: in_tiles().1,
            across: N,
            words: 4,
        }
    }

    fn matrix(tiles: Option<StoredTiles>) -> StoredTensor {
        let operand = tiles.map_or(in_rows(), |_| in_tiles().0);
        let words = DEPTH / operand.read(K).min(8);
        let blocks = DEPTH / 16;
        let client = client();
        let u8s = ElemType::UInt(UIntKind::U8);
        StoredTensor::new(
            PlainTensor::zeros(&client, &[ROWS, words], vec![words, 1], WORD),
            PlainTensor::zeros(&client, &[ROWS, blocks], vec![blocks, 1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], vec![1, 1], WORD)),
            nvfp4_scheme(),
            K,
            tiles,
            [(K, DEPTH), (N, ROWS)],
        )
    }

    #[test]
    fn no_slab_is_whole() {
        assert!(!slabs_are_whole(&in_rows(), N, ROWS, 0));
    }

    #[test]
    fn slabs_that_do_not_divide_the_extent_are_not_whole() {
        assert!(!slabs_are_whole(&in_rows(), N, ROWS, 5));
    }

    #[test]
    fn slabs_that_split_a_read_are_not_whole() {
        assert!(!slabs_are_whole(&Operand::packed(K, 4, K, 1, 1), K, 12, 2));
    }

    #[test]
    fn slabs_that_split_a_scale_s_block_are_not_whole() {
        assert!(!slabs_are_whole(&in_rows(), K, DEPTH, 32));
    }

    #[test]
    fn slabs_that_split_a_word_of_scales_are_not_whole() {
        assert!(!slabs_are_whole(&in_rows(), K, DEPTH, 8));
    }

    #[test]
    fn slabs_of_whole_words_of_scales_are_whole() {
        assert!(slabs_are_whole(&in_rows(), K, DEPTH, 4));
    }

    #[test]
    fn slabs_in_tiles_that_split_a_strip_are_not_whole() {
        assert!(!slabs_are_whole(&in_tiles().0, N, ROWS, 2));
    }

    #[test]
    fn slabs_in_tiles_along_k_are_not_whole() {
        assert!(!slabs_are_whole(&in_tiles().0, K, DEPTH, 2));
    }

    #[test]
    fn slabs_in_tiles_of_whole_strips_are_whole() {
        assert!(slabs_are_whole(&in_tiles().0, N, ROWS, 3));
    }

    #[test]
    fn a_stack_whose_slabs_are_not_whole_is_refused() {
        let stacked = matrix(Some(tiles())).stacked(2, N);
        assert_eq!(stacked.err(), Some(PACKED_STACK_UNREAD));
    }

    #[test]
    fn a_stack_measures_one_slab_along_its_slabs() {
        let stacked = matrix(Some(tiles())).stacked(3, N).expect("whole strips");
        assert_eq!(stacked.matrix_extent(N), ROWS / 3);
    }

    #[test]
    fn a_stack_states_its_values_by_slab() {
        let order = in_tiles().1;
        let stack = matrix(Some(tiles())).stacked(3, N).expect("whole strips");
        let whole = order.kernel_values_read(DEPTH, (N, ROWS), 4);
        assert_eq!(
            Some(values_in_tiles(&stack, order, 4, false)),
            TileOrder::stacked(&whole, 3)
        );
    }

    #[test]
    fn one_matrix_states_its_values_whole() {
        let order = in_tiles().1;
        assert_eq!(
            values_in_tiles(&matrix(Some(tiles())), order, 4, false),
            order.kernel_values_read(DEPTH, (N, ROWS), 4)
        );
    }

    #[test]
    fn a_stack_states_its_scales_by_slab() {
        let order = in_tiles().1;
        let stack = matrix(Some(tiles())).stacked(3, N).expect("whole strips");
        let whole = order
            .kernel_scales_read(DEPTH, (N, ROWS), 1)
            .expect("scales in tiles");
        assert_eq!(
            scales_in_tiles(&stack, 1, false),
            TileOrder::stacked(&whole, 3)
        );
    }

    #[test]
    fn scales_in_rows_are_stated_in_no_tiles() {
        assert_eq!(scales_in_tiles(&matrix(None), 1, false), None);
        assert_eq!(scales_in_tiles(&matrix(None), 1, true), None);
    }

    #[test]
    fn slabs_in_paired_tiles_are_rejected() {
        let order = in_tiles().1.in_roles(ColumnRoles::Pairs);
        let operand = in_rows()
            .in_tile_order(order, N, 4)
            .expect("paired tile order is read");
        assert!(!slabs_are_whole(&operand, N, 32, 2));
    }

    #[test]
    fn paired_matrix_states_values_and_scales_by_role() {
        let order = in_tiles().1.in_roles(ColumnRoles::Pairs);
        let rows = 32;
        let client = client();
        let u8s = ElemType::UInt(UIntKind::U8);
        let paired = StoredTensor::new(
            PlainTensor::zeros(&client, &[rows, DEPTH / 8], vec![DEPTH / 8, 1], WORD),
            PlainTensor::zeros(&client, &[rows, DEPTH / 16], vec![DEPTH / 16, 1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], vec![1, 1], WORD)),
            nvfp4_scheme(),
            K,
            Some(StoredTiles {
                order,
                across: N,
                words: 4,
            }),
            [(K, DEPTH), (N, rows)],
        );
        assert_eq!(
            values_in_tiles(&paired, order, 4, true),
            order.kernel_values_read_by_role(DEPTH, (N, rows), 4)
        );
        assert_eq!(
            scales_in_tiles(&paired, 1, true),
            order.kernel_scales_read_by_role(DEPTH, (N, rows), 1)
        );
    }

    #[test]
    fn window_rejects_overflowing_at_plus_count() {
        let scheme = cubecl::quant::scheme::QuantScheme::default()
            .with_value(cubecl::quant::scheme::QuantValue::Q4S)
            .with_levels([cubecl::quant::scheme::BlockScale::per_block(
                [32, 1],
                cubecl::quant::scheme::ScaleDtype::F16,
            )])
            .with_store(cubecl::quant::scheme::QuantStore::PackedU32(1));
        let client = client();
        let f16_elem = ElemType::Float(cubecl::ir::FloatKind::F16);
        let tensor = StoredTensor::new(
            PlainTensor::zeros(&client, &[8, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[8, 2], [2, 1], f16_elem),
            None,
            scheme,
            K,
            None,
            [(K, 64), (N, 8)],
        );
        let err = tensor.window(1, usize::MAX).unwrap_err();
        assert_eq!(err, PACKED_BATCH_UNREAD);
    }
}
