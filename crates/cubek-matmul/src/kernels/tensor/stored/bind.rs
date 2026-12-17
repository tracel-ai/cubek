//! Non-TMA tile binding for [`StoredTensor`]: packed words, block scales, outer scales, and
//! contraction-constant scales.

use super::super::PlainTensor;
use super::base::{
    PackedStack, StoredRead, StoredTensor, WORD, block_scale_tensor, block_scales_meta, packed_ref,
};
use super::view;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{Arg, Decline, Labelled};
use cubecl::tile::layout::PhysicalAxisMap;
use cubecl::tile::{Dimension, Launcher, Projection, TileTensorLaunch};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::MatmulBlocks;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{BlockScales, Operand, OuterScale};
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::{K, M, MI, N, S, blocked};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What should hold of a matrix bound with its block scales as words.
const SCALE_WORDS_OF_WHOLE_ROWS: &str =
    "block scales bound as words lie in rows, and no window of rows reads them";

/// What should hold of a block-scale row pitch bound as whole `u32` words.
const SCALE_WORDS_PITCH_ALIGNED: &str =
    "block scales bound as u32 words must have a 4-byte-aligned row pitch";

/// The extents of one scale, and the strides of a column of them.
const ONE_SCALE: [usize; 2] = [1, 1];

/// The strides of a run of scales, one a row of a single column.
const ONE_COLUMN_STRIDES: [usize; 2] = [1, 1];

/// Binds a packed [`StoredTensor`] under `launcher`.
pub fn bind(
    tensor: &StoredTensor,
    launcher: &Launcher,
    operand: Operand,
    width: usize,
    scales: BlockScales,
    outer: OuterScale,
) -> Result<TileTensorLaunch, Decline> {
    let packed = packed_ref(tensor);
    let lined = packed.lined;
    let rows_along = view::other_dimension(tensor, lined);
    let rows = view::stored_rows(tensor);
    let dimensions = view::stack_dim(tensor)
        .axis(view::rows_dim(tensor, rows_along))
        .axis(view::dim(tensor, lined))
        .build();
    let across = view::other_dimension(tensor, K);
    let by_role = across == N
        && launcher.space().contains(S)
        && operand
            .tile_order()
            .is_some_and(|order| order.roles() == ColumnRoles::Pairs);
    let values_dimensions = match (by_role, operand.tile_order()) {
        (true, Some(order)) => order.values_dimensions(across),
        _ => tile_order::values_dimensions(across).to_vec(),
    };
    let values_bound: Vec<Dimension> =
        view::stacked_dimensions(tensor, &values_dimensions).collect();
    let scales_dimensions = match (by_role, operand.tile_order()) {
        (true, Some(order)) => order.scales_dimensions(across),
        _ => tile_order::scales_dimensions(across).to_vec(),
    };
    let scales_bound: Vec<Dimension> =
        view::stacked_dimensions(tensor, &scales_dimensions).collect();
    let (words_dimensions, words): (Vec<Dimension>, _) = match operand.tile_order() {
        None => (
            [rows_along, lined]
                .into_iter()
                .flat_map(|dimension| <[Dimension; 2]>::from(blocked(dimension)))
                .collect(),
            launcher
                .arg(
                    view::per_slab(
                        tensor,
                        packed.words.rows_unpacked(
                            rows,
                            tensor.matrix_extent(lined),
                            packed.scheme.num_quants(),
                        ),
                    ),
                    WORD,
                )
                .gathered(dimensions),
        ),
        Some(order) => {
            let words_per_load = width / packed.scheme.num_quants();
            let stated = match by_role {
                true => view::values_in_tiles_by_role(tensor, order, words_per_load),
                false => view::values_in_tiles(tensor, order, words_per_load),
            };
            (
                values_dimensions.clone(),
                launcher
                    .arg(packed.words.bound_as(stated), WORD)
                    .dimensions(&values_bound),
            )
        }
    };
    let words = words.vectorize(width);
    let tiled_along = operand
        .scaled_along()
        .expect("a block-scaled matrix groups one of its dimensions");
    let (blocks_dimension, inside) = blocked(tiled_along);
    let blocks = tensor.matrix_extent(tiled_along) / launcher.space().extent(inside);
    let scale_rows = match operand.tile_order() {
        None => view::rows_dim(tensor, rows_along),
        Some(_) => PhysicalAxisMap::of(blocked(rows_along).1),
    };
    let outer_scales = outer_scales(tensor, launcher, &words_dimensions, tiled_along)?;
    match scales {
        BlockScales::Fields if tensor.read_as(operand).reads_scales_alone() => {
            let block_scales = scales_alone_in_roles(
                tensor,
                launcher,
                rows,
                blocks,
                scale_rows,
                blocks_dimension,
                &scales_bound,
                by_role,
            );
            shifted_words(tensor, words).and_then(|words| {
                Ok(under_scales(
                    words,
                    shifted(tensor, block_scales.build()?.arg()),
                    outer_scales,
                    outer,
                ))
            })
        }
        BlockScales::Fields => {
            let block_scales = scale_fields_in_roles(
                tensor,
                &operand,
                launcher,
                rows,
                blocks,
                scale_rows,
                blocks_dimension,
                &scales_bound,
                by_role,
            );
            shifted_words(tensor, words).and_then(|words| {
                let field = block_scale_field(tensor);
                let block_scales = shifted(tensor, block_scales.packed(field).build()?.arg());
                Ok(under_scales(words, block_scales, outer_scales, outer))
            })
        }
        BlockScales::Words
            if packed.window.is_some()
                || operand.tile_order().is_some_and(TileOrder::scales_in_tiles) =>
        {
            Breakable::broken(SCALE_WORDS_OF_WHOLE_ROWS)
        }
        BlockScales::Words => scale_words(
            tensor,
            &operand,
            launcher,
            scale_rows,
            blocks_dimension,
            blocks,
        )
        .and_then(|block_scales| {
            let words = words.packed(packed.scheme.value).build()?.arg();
            Ok(under_scales(words, block_scales, outer_scales, outer))
        }),
    }
    .or_broken(ADMITTED_PLAN_RUNS)
}

/// Binds contraction-constant scales onto already-bound 8-bit float `values`.
pub fn bind_scales_along(
    tensor: &StoredTensor,
    launcher: &Launcher,
    blocks: &MatmulBlocks,
    values: TileTensorLaunch,
) -> Result<TileTensorLaunch, Decline> {
    let StoredRead::ScalesAlong(scaled_along) = tensor.read() else {
        panic!("only 8-bit floats under scales constant along the contraction are bound so");
    };
    let (position, axis, count) = match scaled_along {
        Some(dimension) => {
            let position = blocked(dimension).1;
            (
                position,
                PhysicalAxisMap::of(position),
                blocks.extent(dimension),
            )
        }
        None => (blocked(K).1, PhysicalAxisMap::broadcast(), 1),
    };
    let scales = block_scale_tensor(tensor).bound_as(Metadata::new([count, 1], ONE_COLUMN_STRIDES));
    let scales = launcher
        .arg(scales, block_scale_tensor(tensor).elem())
        .gathered(Projection::new(
            &[position],
            &[axis, PhysicalAxisMap::broadcast()],
        ))
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    Ok(values.scales(scales.arg()))
}

/// Binds per-row scales onto a producer's rows of 8-bit floats.
pub fn bind_scales_of_rows(
    tensor: &StoredTensor,
    launcher: &Launcher,
    values: TileTensorLaunch,
) -> Result<TileTensorLaunch, Decline> {
    assert_eq!(
        tensor.read(),
        StoredRead::ScalesAlong(Some(M)),
        "a producer's rows of 8-bit floats lie under one scale a row"
    );
    let rows = tensor.matrix_extent(M);
    let scales = block_scale_tensor(tensor).bound_as(Metadata::new([rows], [1]));
    let scales = launcher
        .arg(scales, block_scale_tensor(tensor).elem())
        .dimensions(&[MI])
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    Ok(values.scales(scales.arg()))
}

pub fn under_scales(
    words: TileTensorLaunch,
    block_scales: TileTensorLaunch,
    outer_scales: Option<TileTensorLaunch>,
    outer: OuterScale,
) -> TileTensorLaunch {
    match (outer, outer_scales) {
        (OuterScale::Factored, Some(scales)) => words.scales(block_scales).scales(scales),
        (OuterScale::Kept, Some(scales)) => words
            .scales(block_scales.scales(scales))
            .scales(TileTensorLaunch::one()),
        (OuterScale::Factored | OuterScale::Kept, None) => {
            words.scales(block_scales).scales(TileTensorLaunch::one())
        }
    }
}

pub fn outer_scales(
    tensor: &StoredTensor,
    launcher: &Launcher,
    words_dimensions: &[Dimension],
    tiled_along: Dimension,
) -> Result<Option<TileTensorLaunch>, Decline> {
    let packed = packed_ref(tensor);
    let lined = tensor
        .dimensions()
        .iter()
        .position(|&dimension| dimension == packed.lined);
    let (Some(level), Some(scales), Some(lined)) = (
        packed.scheme.levels().nth(1),
        packed.outer_scales.as_ref(),
        lined,
    ) else {
        return Ok(None);
    };
    let Some(along) = Operand::constant_along(&level, lined) else {
        return Ok(None);
    };
    let (binding, projection) = match along {
        None => (
            scales.bound_as(Metadata::new(ONE_SCALE, ONE_SCALE)),
            over_whole_matrix(words_dimensions, tiled_along),
        ),
        Some(_) => outer_scales_of_rows(tensor, scales),
    };
    let outer = launcher
        .arg(binding, ElemType::from_scale_dtype(level.dtype))
        .gathered(projection)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    Ok(Some(outer.arg()))
}

fn outer_scales_of_rows(
    tensor: &StoredTensor,
    scales: &PlainTensor,
) -> (TensorBinding, Projection) {
    let packed = packed_ref(tensor);
    let row = PhysicalAxisMap::of(blocked(view::rows_dimension(tensor)).1);
    let binding = scales.bound_as(Metadata::new([view::stored_rows(tensor), 1], ONE_SCALE));
    let shared =
        matches!(packed.stack, Some(PackedStack::Slabs { along, .. }) if along == packed.lined);
    let (binding, axes) = match shared {
        true => (binding, Projection::axes()),
        false => (view::per_slab(tensor, binding), view::stack_dim(tensor)),
    };
    (
        binding,
        axes.axis(row).axis(PhysicalAxisMap::broadcast()).build(),
    )
}

fn shifted_words(
    tensor: &StoredTensor,
    words: Arg<'_, Labelled>,
) -> Result<TileTensorLaunch, Decline> {
    Ok(shifted(
        tensor,
        words.packed(packed_ref(tensor).scheme.value).build()?.arg(),
    ))
}

fn shifted(tensor: &StoredTensor, arg: TileTensorLaunch) -> TileTensorLaunch {
    match view::runtime_offsets(tensor) {
        offsets if offsets.is_empty() => arg,
        offsets => arg.runtime_map(Vec::new(), offsets),
    }
}

pub fn scales_alone<'l>(
    tensor: &StoredTensor,
    launcher: &'l Launcher,
    rows: usize,
    blocks: usize,
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    scales_dimensions: &'l [Dimension],
) -> Arg<'l, Labelled> {
    scales_alone_in_roles(
        tensor,
        launcher,
        rows,
        blocks,
        scale_rows,
        blocks_dimension,
        scales_dimensions,
        false,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the planned reads beside the grid the scales are gathered over"
)]
fn scales_alone_in_roles<'l>(
    tensor: &StoredTensor,
    launcher: &'l Launcher,
    rows: usize,
    blocks: usize,
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    scales_dimensions: &'l [Dimension],
    by_role: bool,
) -> Arg<'l, Labelled> {
    let scale = ElemType::from_scale_dtype(block_scales_meta(packed_ref(tensor)).dtype);
    let tiled = match by_role {
        true => view::scales_in_tiles_by_role(tensor, 1),
        false => view::scales_in_tiles(tensor, 1),
    };
    match tiled {
        None => launcher
            .arg(
                view::per_slab(tensor, block_scale_bytes(tensor, rows, blocks)),
                scale,
            )
            .gathered(scales_gathered(tensor, scale_rows, blocks_dimension)),
        Some(stated) => launcher
            .arg(block_scale_tensor(tensor).bound_as(stated), scale)
            .dimensions(scales_dimensions),
    }
    .vectorize(1)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the planned reads beside the grid the scales are gathered over"
)]
pub fn scale_fields<'l>(
    tensor: &StoredTensor,
    operand: &Operand,
    launcher: &'l Launcher,
    rows: usize,
    blocks: usize,
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    scales_dimensions: &'l [Dimension],
) -> Arg<'l, Labelled> {
    scale_fields_in_roles(
        tensor,
        operand,
        launcher,
        rows,
        blocks,
        scale_rows,
        blocks_dimension,
        scales_dimensions,
        false,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the planned reads beside the grid the scales are gathered over"
)]
fn scale_fields_in_roles<'l>(
    tensor: &StoredTensor,
    operand: &Operand,
    launcher: &'l Launcher,
    rows: usize,
    blocks: usize,
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    scales_dimensions: &'l [Dimension],
    by_role: bool,
) -> Arg<'l, Labelled> {
    let rows_a_read = operand.scale_read(view::other_dimension(tensor, K));
    let tiled = match by_role {
        true => view::scales_in_tiles_by_role(tensor, rows_a_read),
        false => view::scales_in_tiles(tensor, rows_a_read),
    };
    match tiled {
        None => launcher
            .arg(
                view::per_slab(tensor, block_scale_tensor(tensor).rows(rows, blocks)),
                WORD,
            )
            .gathered(scales_gathered(tensor, scale_rows, blocks_dimension)),
        Some(stated) => launcher
            .arg(block_scale_tensor(tensor).bound_as(stated), WORD)
            .dimensions(scales_dimensions),
    }
    .vectorize(operand.scale_read_values())
}

fn scales_gathered(
    tensor: &StoredTensor,
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
) -> Projection {
    view::stack_dim(tensor)
        .axis(scale_rows)
        .axis(view::dim(tensor, packed_ref(tensor).lined))
        .build()
        .scales_per(blocks_dimension)
}

fn block_scale_bytes(tensor: &StoredTensor, rows: usize, blocks: usize) -> TensorBinding {
    let scale = ElemType::from_scale_dtype(block_scales_meta(packed_ref(tensor)).dtype).size();
    let per_element = block_scale_tensor(tensor).elem().size();
    let step = block_scale_tensor(tensor)
        .row_step()
        .map_or(blocks, |step| step * per_element / scale);
    block_scale_tensor(tensor).bound_as(Metadata::new([rows, blocks], [step, 1]))
}

pub fn scale_words(
    tensor: &StoredTensor,
    operand: &Operand,
    launcher: &Launcher,
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    blocks: usize,
) -> Result<TileTensorLaunch, Decline> {
    let per_word = operand.scales_per_word();
    let rows = view::stored_rows(tensor);
    let binding = block_scale_words(tensor, rows, blocks / per_word)?;
    let arg = launcher
        .arg(view::per_slab(tensor, binding), WORD)
        .gathered(
            view::stack_dim(tensor)
                .axis(scale_rows)
                .axis(PhysicalAxisMap::of(blocks_dimension).over(per_word))
                .build(),
        );
    Ok(arg.words(block_scale_field(tensor)).build()?.arg())
}

/// The block scales as `u32` words, validating that multi-row buffers have a 4-byte-aligned
/// row pitch (preventing silent truncation on unaligned pitches or rank-1 `u8` scale tensors).
pub fn block_scale_words(
    tensor: &StoredTensor,
    rows: usize,
    words: usize,
) -> Result<TensorBinding, Decline> {
    let scales = block_scale_tensor(tensor);
    let binding = scales.binding();
    let row_stride_words = if rows <= 1 {
        words
    } else {
        if binding.shape.rank() < 2 {
            return Breakable::broken(SCALE_WORDS_PITCH_ALIGNED);
        }
        let pitch_bytes = binding.strides[0].saturating_mul(scales.elem().size());
        if pitch_bytes == 0 || !pitch_bytes.is_multiple_of(4) {
            return Breakable::broken(SCALE_WORDS_PITCH_ALIGNED);
        }
        pitch_bytes / 4
    };
    Ok(scales.bound_as(Metadata::new([rows, words], [row_stride_words, 1])))
}

pub fn block_scale_field(tensor: &StoredTensor) -> Field {
    Field::of_scale(block_scales_meta(packed_ref(tensor)).dtype)
}

fn over_whole_matrix(words_dimensions: &[Dimension], tiled_along: Dimension) -> Projection {
    let inside = blocked(tiled_along).1;
    let dimensions: Vec<Dimension> = words_dimensions
        .iter()
        .copied()
        .filter(|&dimension| dimension != inside)
        .collect();
    Projection::new(
        &dimensions,
        &[PhysicalAxisMap::broadcast(), PhysicalAxisMap::broadcast()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::UIntKind;
    use cubek_std::layout::tile_order::nvfp4_scheme;
    use cubek_std::matmul_dimensions::N;
    use cubek_test_utils::client;

    #[test]
    fn block_scale_words_rejects_unaligned_pitch_and_rank1_multi_row() {
        let client = client();
        let u8s = ElemType::UInt(UIntKind::U8);
        let scheme = nvfp4_scheme();

        // Multi-row rank-2 u8 scales with odd pitch (5 bytes, not a multiple of 4).
        let unaligned = StoredTensor::new(
            PlainTensor::zeros(&client, &[4, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[4, 4], [5, 1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            scheme,
            K,
            None,
            [(K, 64), (N, 4)],
        );
        assert!(matches!(
            block_scale_words(&unaligned, 4, 1),
            Err(Decline::Broken { .. })
        ));

        // Multi-row rank-1 u8 scales (stride[0] == 1 -> 1 / 4 would truncate to 0).
        let rank1 = StoredTensor::new(
            PlainTensor::zeros(&client, &[4, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[16], [1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            scheme,
            K,
            None,
            [(K, 64), (N, 4)],
        );
        assert!(matches!(
            block_scale_words(&rank1, 4, 1),
            Err(Decline::Broken { .. })
        ));
    }
}
