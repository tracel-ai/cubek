//! Non-TMA tile binding for [`StoredTensor`]: packed words, block scales, outer scales, and
//! contraction-constant scales.

use super::super::{PlainTensor, PlainTensorMatmulExt};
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
use cubek_std::layout::stored::{BlockScales, Operand, OuterScale, OuterScaleSpread};
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::{K, M, MI, N, S, blocked};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What should hold of a matrix bound with its block scales as words.
const SCALE_WORDS_OF_WHOLE_ROWS: &str =
    "block scales bound as words lie in rows, and no window of rows reads them";

/// What should hold of scales bound one a row.
const SCALES_ONE_COLUMN: &str = "scales one a row lie in one column, a constant step apart";

/// What should hold of the scales a producer writes.
const WRITTEN_SCALES_APART: &str = "a producer writes the scale of each row to a cell of its own";

/// What should hold of a block-scale row pitch.
const SCALE_PITCH_WHOLE: &str = "block scales have a row pitch of whole units of what they are \
    bound in, and u32 words one of at least a word";

/// What should hold of where block scales bound as whole `u32` words start.
const SCALE_WORDS_START_ALIGNED: &str = "block scales bound as u32 words start on one";

/// What should hold of a matrix bound in runs of `K`.
const RUNS_OF_WHOLE_ROWS: &str =
    "a matrix bound in runs of K lies in rows along K, and no window of rows reads it";

/// What should hold of a matrix bound as the words its codes lie in.
const WORDS_IN_ROWS_ALONG_K: &str = "a matrix bound in whole words lies in rows along K";

/// What should hold when a paired packed matrix is bound with a role axis (`S`) in `launcher`.
const PAIRED_ROLES_REQUIRES_TILED_SCALES: &str = "a paired packed tensor bound by role stores \
    block scales in tiles as fields and has no per-column outer scales";

/// The extents of one scale, and its strides.
const ONE_SCALE: [usize; 2] = [1, 1];

/// Binds a packed [`StoredTensor`] under `launcher`.
///
/// # Assumptions
///
/// When `launcher.space()` contains [`S`] and `operand` is a tile-ordered matrix across [`N`] with
/// [`ColumnRoles::Pairs`], `operand`'s block scales lie in tiles
/// ([`TileOrder::scales_in_tiles`]), `scales` is not [`BlockScales::Words`], and `tensor` has no
/// per-column outer scales ([`OuterScaleSpread::PerRow`] or [`OuterScaleSpread::PerSlabRow`]).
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
    let tile_order = operand.tile_order();
    let by_role = across == N
        && launcher.space().contains(S)
        && tile_order.is_some_and(|order| order.roles() == ColumnRoles::Pairs);
    if by_role
        && (!tile_order.is_some_and(TileOrder::scales_in_tiles)
            || scales == BlockScales::Words
            || matches!(
                tensor.outer_spread(),
                OuterScaleSpread::PerRow | OuterScaleSpread::PerSlabRow
            ))
    {
        return Breakable::broken(PAIRED_ROLES_REQUIRES_TILED_SCALES);
    }
    let (values_dimensions, scales_dimensions) = match tile_order.filter(|_| by_role) {
        Some(order) => (
            order.values_dimensions(across),
            order.scales_dimensions(across),
        ),
        None => (
            tile_order::values_dimensions(across).to_vec(),
            tile_order::scales_dimensions(across).to_vec(),
        ),
    };
    let values_bound: Vec<Dimension> =
        view::stacked_dimensions(tensor, &values_dimensions).collect();
    let scales_bound: Vec<Dimension> =
        view::stacked_dimensions(tensor, &scales_dimensions).collect();
    let (words_dimensions, words): (Vec<Dimension>, _) = match tile_order {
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
        Some(order) => (
            values_dimensions.clone(),
            bind_tiled_words(tensor, launcher, order, width, by_role, &values_bound),
        ),
    };
    let words = words.vectorize(width);
    let tiled_along = operand
        .scaled_along()
        .expect("a block-scaled matrix groups one of its dimensions");
    let (blocks_dimension, inside) = blocked(tiled_along);
    let blocks = tensor.matrix_extent(tiled_along) / launcher.space().extent(inside);
    let scale_rows = match tile_order {
        None => view::rows_dim(tensor, rows_along),
        Some(_) => PhysicalAxisMap::of(blocked(rows_along).1),
    };
    let outer_scales = outer_scales(tensor, launcher, &words_dimensions, tiled_along)?;
    match scales {
        BlockScales::Fields if tensor.read_as(operand).reads_scales_alone() => {
            let block_scales = scales_alone(
                tensor,
                launcher,
                (rows, blocks),
                scale_rows,
                blocks_dimension,
                &scales_bound,
                by_role,
            )?;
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
            let block_scales = scale_fields(
                tensor,
                &operand,
                launcher,
                (rows, blocks),
                scale_rows,
                blocks_dimension,
                &scales_bound,
                by_role,
            )?;
            shifted_words(tensor, words).and_then(|words| {
                let field = block_scale_field(tensor);
                let block_scales = shifted(tensor, block_scales.packed(field).build()?.arg());
                Ok(under_scales(words, block_scales, outer_scales, outer))
            })
        }
        BlockScales::Words
            if packed.window.is_some() || tile_order.is_some_and(TileOrder::scales_in_tiles) =>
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

/// Binds a [`StoredTensor`] packed along `K` with the dimension across it innermost, each line a
/// run of `width` values of `K` and each block scale read alone.
///
/// # Assumptions
///
/// - `tensor` lies in rows along `K`, whole, and `width` divides its scale block along `K`.
///
/// # Errors
///
/// [`Decline::Broken`] where the first does not hold, or where the tile engine refuses what the
/// routine prepared.
pub fn bind_along_k(
    tensor: &StoredTensor,
    launcher: &Launcher,
    operand: Operand,
    width: usize,
    outer: OuterScale,
) -> Result<TileTensorLaunch, Decline> {
    let packed = packed_ref(tensor);
    let across = view::other_dimension(tensor, K);
    if packed.lined != K || packed.window.is_some() || operand.tile_order().is_some() {
        return Breakable::broken(RUNS_OF_WHOLE_ROWS);
    }
    let (rows, k) = (view::stored_rows(tensor), tensor.matrix_extent(K));
    let [(blocks_dimension, block_count), (inside, _)] = operand.dimensions(K, k);
    let row = blocked(across).1;
    let blocks = (block_count > 1).then_some(blocks_dimension);
    let dimensions: Vec<Dimension> = blocks.into_iter().chain([inside, row]).collect();
    let bound: Vec<Dimension> = view::stacked_dimensions(tensor, &dimensions).collect();
    let values = packed
        .words
        .rows_unpacked(rows, k, packed.scheme.num_quants());
    let runs =
        PlainTensor::new(view::per_slab(tensor, values), WORD).across_runs(block_count, width);
    let words = launcher
        .arg(runs.binding().clone(), WORD)
        .dimensions(&bound)
        .packed(packed.scheme.value)
        .vectorize(width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?
        .arg();
    let block_scales = scales_alone(
        tensor,
        launcher,
        (rows, block_count),
        view::rows_dim(tensor, across),
        blocks_dimension,
        &[],
        false,
    )?
    .build()
    .or_broken(ADMITTED_PLAN_RUNS)?
    .arg();
    let outer_scales = outer_scales(tensor, launcher, &dimensions, K)?;
    Ok(under_scales(words, block_scales, outer_scales, outer))
}

/// Binds a [`StoredTensor`] packed along `K` as the words its codes lie in, each line `width` of
/// them and each block scale read alone.
///
/// # Assumptions
///
/// - `tensor` lies in rows along `K`, and `width` divides the words one scale covers.
/// - `launcher`'s space and `operand` count `K` in words.
///
/// # Errors
///
/// [`Decline::Broken`] where `tensor` lies otherwise, or where the tile engine refuses what the
/// routine prepared.
pub fn bind_whole_words(
    tensor: &StoredTensor,
    launcher: &Launcher,
    operand: Operand,
    width: usize,
    outer: OuterScale,
) -> Result<TileTensorLaunch, Decline> {
    let packed = packed_ref(tensor);
    let across = view::other_dimension(tensor, K);
    if packed.lined != K || packed.tiles.is_some() {
        return Breakable::broken(WORDS_IN_ROWS_ALONG_K);
    }
    let rows = view::stored_rows(tensor);
    let word_count = tensor.matrix_extent(K) / packed.scheme.num_quants();
    let [(blocks_dimension, block_count), (inside, block_word_count)] =
        operand.dimensions(K, word_count);
    let words = packed.words.rows(rows, word_count);
    let words = TensorBinding {
        shape: [rows, block_count, block_word_count].into(),
        strides: [words.strides[0], block_word_count, 1].into(),
        ..words
    };
    let axes = view::stack_dim(tensor)
        .axis(view::rows_dim(tensor, across))
        .axis(PhysicalAxisMap::of(blocks_dimension))
        .axis(PhysicalAxisMap::of(inside))
        .build();
    let words = launcher
        .arg(view::per_slab(tensor, words), WORD)
        .gathered(axes)
        .words(packed.scheme.value)
        .vectorize(width)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?
        .arg();
    let block_scales = scales_alone(
        tensor,
        launcher,
        (rows, block_count),
        view::rows_dim(tensor, across),
        blocks_dimension,
        &[],
        false,
    )?
    .build()
    .or_broken(ADMITTED_PLAN_RUNS)?
    .arg();
    let dimensions = [blocked(across).1, blocks_dimension, inside];
    let outer_scales = outer_scales(tensor, launcher, &dimensions, K)?;
    Ok(under_scales(
        shifted(tensor, words),
        shifted(tensor, block_scales),
        outer_scales,
        outer,
    ))
}

fn bind_tiled_words<'l>(
    tensor: &StoredTensor,
    launcher: &'l Launcher,
    order: TileOrder,
    width: usize,
    by_role: bool,
    values_bound: &'l [Dimension],
) -> Arg<'l, Labelled> {
    let packed = packed_ref(tensor);
    let words_per_load = width / packed.scheme.num_quants();
    let stated = view::values_in_tiles(tensor, order, words_per_load, by_role);
    launcher
        .arg(packed.words.bound_as(stated), WORD)
        .dimensions(values_bound)
}

/// Binds contraction-constant scales onto already-bound 8-bit float `values`, stored over the
/// positions `blocks` states: a page of `page` each where `values` are a pool of one-row pages.
pub fn bind_scales_along(
    tensor: &StoredTensor,
    launcher: &Launcher,
    blocks: &MatmulBlocks,
    page: Option<Dimension>,
    values: TileTensorLaunch,
) -> Result<TileTensorLaunch, Decline> {
    let StoredRead::ScalesAlong(scaled_along) = tensor.read() else {
        panic!("only 8-bit floats under scales constant along the contraction are bound so");
    };
    let count = scaled_along.map_or(1, |dimension| blocks.extent(dimension));
    let scales = column_of_scales(block_scale_tensor(tensor), count)?;
    let scales = launcher
        .arg(scales, block_scale_tensor(tensor).elem())
        .gathered(scales_along_projection(scaled_along, page))
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    Ok(values.scales(scales.arg()))
}

/// How a column of scales, one a position of `scaled_along` or one over the matrix, is read: a
/// scale a page where the positions are the pages of a pool.
fn scales_along_projection(scaled_along: Option<Dimension>, page: Option<Dimension>) -> Projection {
    let one = PhysicalAxisMap::broadcast();
    match (scaled_along.map(|dimension| blocked(dimension).1), page) {
        (Some(position), Some(page)) => Projection::new(
            &[page, position],
            &[PhysicalAxisMap::of(page), PhysicalAxisMap::of(position)],
        ),
        (Some(position), None) => {
            Projection::new(&[position], &[PhysicalAxisMap::of(position), one])
        }
        (None, _) => Projection::new(&[blocked(K).1], &[one.clone(), one]),
    }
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
    let scales = scales_of_rows(tensor)?;
    let scales = launcher
        .arg(scales, block_scale_tensor(tensor).elem())
        .dimensions(&[MI])
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    Ok(values.scales(scales.arg()))
}

/// The scales a producer writes, `[rows]` at the step they lie at.
fn scales_of_rows(tensor: &StoredTensor) -> Result<TensorBinding, Decline> {
    let rows = tensor.matrix_extent(M);
    let column = column_of_scales(block_scale_tensor(tensor), rows)?;
    if rows > 1 && column.strides[0] == 0 {
        return Breakable::broken(WRITTEN_SCALES_APART);
    }
    Ok(TensorBinding {
        shape: [rows].into(),
        strides: [column.strides[0]].into(),
        ..column
    })
}

/// `count` of `scales` as a column, `[count, 1]` at the step between them.
fn column_of_scales(scales: &PlainTensor, count: usize) -> Result<TensorBinding, Decline> {
    let Some(step) = scales.column_step() else {
        return Breakable::broken(SCALES_ONE_COLUMN);
    };
    Ok(scales.bound_as(Metadata::new([count, 1], [step, 1])))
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
            over_whole_matrix(&spanned(tensor, words_dimensions), tiled_along),
        ),
        Some(_) => outer_scales_of_rows(tensor, scales)?,
    };
    let outer = launcher
        .arg(binding, ElemType::from_scale_dtype(level.dtype))
        .gathered(projection)
        .build()
        .or_broken(ADMITTED_PLAN_RUNS)?;
    Ok(Some(outer.arg()))
}

/// `words_dimensions` less rows no scale groups: one scale over them all does not span them, so a
/// table of row runs has nothing of it to move.
fn spanned(tensor: &StoredTensor, words_dimensions: &[Dimension]) -> Vec<Dimension> {
    let rows = tensor
        .row_grouping()
        .is_none()
        .then(|| blocked(view::rows_dimension(tensor)).1);
    words_dimensions
        .iter()
        .copied()
        .filter(|&dimension| Some(dimension) != rows)
        .collect()
}

fn outer_scales_of_rows(
    tensor: &StoredTensor,
    scales: &PlainTensor,
) -> Result<(TensorBinding, Projection), Decline> {
    let packed = packed_ref(tensor);
    let row = PhysicalAxisMap::of(blocked(view::rows_dimension(tensor)).1);
    let binding = column_of_scales(scales, view::stored_rows(tensor))?;
    let shared =
        matches!(packed.stack, Some(PackedStack::Slabs { along, .. }) if along == packed.lined);
    let (binding, axes) = match shared {
        true => (binding, Projection::axes()),
        false => (view::per_slab(tensor, binding), view::stack_dim(tensor)),
    };
    Ok((
        binding,
        axes.axis(row).axis(PhysicalAxisMap::broadcast()).build(),
    ))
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
    (rows, blocks): (usize, usize),
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    scales_dimensions: &'l [Dimension],
    by_role: bool,
) -> Result<Arg<'l, Labelled>, Decline> {
    let scale = ElemType::from_scale_dtype(block_scales_meta(packed_ref(tensor)).dtype);
    let block_scales = match view::scales_in_tiles(tensor, 1, by_role) {
        None => launcher
            .arg(
                view::per_slab(tensor, block_scale_bytes(tensor, rows, blocks)?),
                scale,
            )
            .gathered(scales_gathered(tensor, scale_rows, blocks_dimension)),
        Some(stated) => launcher
            .arg(block_scale_tensor(tensor).bound_as(stated), scale)
            .dimensions(scales_dimensions),
    };
    Ok(block_scales.vectorize(1))
}

#[expect(
    clippy::too_many_arguments,
    reason = "the planned reads beside the grid the scales are gathered over"
)]
pub fn scale_fields<'l>(
    tensor: &StoredTensor,
    operand: &Operand,
    launcher: &'l Launcher,
    (rows, blocks): (usize, usize),
    scale_rows: PhysicalAxisMap,
    blocks_dimension: Dimension,
    scales_dimensions: &'l [Dimension],
    by_role: bool,
) -> Result<Arg<'l, Labelled>, Decline> {
    let rows_a_read = operand.scale_read(view::other_dimension(tensor, K));
    let block_scales = match view::scales_in_tiles(tensor, rows_a_read, by_role) {
        None => launcher
            .arg(
                view::per_slab(tensor, block_scale_bytes(tensor, rows, blocks)?),
                WORD,
            )
            .gathered(scales_gathered(tensor, scale_rows, blocks_dimension)),
        Some(stated) => launcher
            .arg(block_scale_tensor(tensor).bound_as(stated), WORD)
            .dimensions(scales_dimensions),
    };
    Ok(block_scales.vectorize(operand.scale_read_values()))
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

/// The block scales, `rows` of `blocks` each, stepping in scales.
fn block_scale_bytes(
    tensor: &StoredTensor,
    rows: usize,
    blocks: usize,
) -> Result<TensorBinding, Decline> {
    let scale = ElemType::from_scale_dtype(block_scales_meta(packed_ref(tensor)).dtype).size();
    let scales = block_scale_tensor(tensor);
    let step = row_step_in(scales, scale)?.unwrap_or(blocks);
    Ok(scales.bound_as(Metadata::new([rows, blocks], [step, 1])))
}

/// The step between rows of `scales` in units of `unit_bytes`, `None` where their rank states none.
fn row_step_in(scales: &PlainTensor, unit_bytes: usize) -> Result<Option<usize>, Decline> {
    scales
        .row_step()
        .map(|step| {
            let step_bytes = step.saturating_mul(scales.elem().size());
            match step_bytes.is_multiple_of(unit_bytes) {
                true => Ok(step_bytes / unit_bytes),
                false => Breakable::broken(SCALE_PITCH_WHOLE),
            }
        })
        .transpose()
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

/// The bytes in a `u32` word of block scales.
const WORD_BYTES: usize = 4;

/// The block scales as `u32` words, `rows` of `words` each. Rows step at the buffer's row pitch
/// whenever more than one is read or the stack steps by row, since an allocator may pad that pitch
/// past `words`.
///
/// # Assumptions
///
/// - The scales are not stored in tiles.
///
/// # Guarantees
///
/// - Returns a Broken when the scales start off a word, when the pitch is zero or not a whole
///   number of words, or when a rank-1 buffer is read as several rows, instead of truncating it.
///
/// # Panics
///
/// When the scales are stored in tiles, are rank 0, or have an innermost stride other than 1.
pub fn block_scale_words(
    tensor: &StoredTensor,
    rows: usize,
    words: usize,
) -> Result<TensorBinding, Decline> {
    let scales = block_scale_tensor(tensor);
    if !scales.start_bytes().is_multiple_of(WORD_BYTES as u64) {
        return Breakable::broken(SCALE_WORDS_START_ALIGNED);
    }
    let row_stride_words = match rows <= 1 && !steps_by_row(tensor) {
        true => Some(words),
        false => row_step_in(scales, WORD_BYTES)?.filter(|&step| step != 0),
    };
    let Some(row_stride_words) = row_stride_words else {
        return Breakable::broken(SCALE_PITCH_WHOLE);
    };
    Ok(scales.bound_as(Metadata::new([rows, words], [row_stride_words, 1])))
}

/// Whether `tensor`'s stack steps its binding from row to row, as a batch or slabs of rows do.
fn steps_by_row(tensor: &StoredTensor) -> bool {
    let packed = packed_ref(tensor);
    match packed.stack {
        Some(PackedStack::Batch { batches, .. }) => batches > 1,
        Some(PackedStack::Slabs { slabs, along }) => slabs > 1 && along != packed.lined,
        None => false,
    }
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
    use cubecl::ir::{FloatKind, UIntKind};
    use cubecl::quant::scheme::{BlockScale, BlockSize, QuantScheme, QuantStore, ScaleDtype};
    use cubek_std::Hardware;
    use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};
    use cubek_std::matmul_dimensions::{EXPERT, N};
    use cubek_test_utils::client;

    /// Six rows of 64 NVFP4 values as two slabs of three, each row under a scale of its own.
    fn two_slabs_scaled_by_row() -> StoredTensor {
        let client = client();
        let block = nvfp4_row_scheme().levels().next().expect("block scales");
        let row = BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32);
        StoredTensor::new(
            PlainTensor::zeros(&client, &[6, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[6, 4], [4, 1], ElemType::UInt(UIntKind::U8)),
            Some(outer_scales_laid([6, 1], [16, 1])),
            nvfp4_row_scheme().with_levels([block, row]),
            K,
            None,
            [(N, 6), (K, 64)],
        )
        .stacked(2, N)
        .expect("whole slabs")
    }

    fn outer_scales_laid(shape: [usize; 2], strides: [usize; 2]) -> PlainTensor {
        PlainTensor::zeros(&client(), &shape, strides, ElemType::Float(FloatKind::F32))
    }

    #[test]
    fn outer_scales_of_slabs_step_at_the_column_pitch() {
        let scales = outer_scales_laid([6, 1], [16, 1]);
        let (binding, _) =
            outer_scales_of_rows(&two_slabs_scaled_by_row(), &scales).expect("one column");
        assert_eq!(binding.shape.to_vec(), [2, 3, 1]);
        assert_eq!(binding.strides.to_vec(), [48, 16, 1]);
    }

    #[test]
    fn outer_scales_in_pitched_rows_are_broken() {
        let scales = outer_scales_laid([2, 3], [16, 1]);
        assert!(matches!(
            outer_scales_of_rows(&two_slabs_scaled_by_row(), &scales),
            Err(Decline::Broken { .. })
        ));
    }

    /// Four rows of 8-bit floats under `scales`, one a row.
    fn rows_of_fp8_under(scales: PlainTensor) -> StoredTensor {
        let client = client();
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        StoredTensor::of_quantized(
            &client,
            &Hardware::from_client(&client),
            PlainTensor::zeros(&client, &[4, 64], [64, 1], e4m3).into_binding(),
            QuantScheme::fp8_per_row().with_store(QuantStore::Native),
            scales,
            None,
            [M, K],
        )
        .expect("one scale a row over 8-bit floats")
    }

    #[test]
    fn a_producer_s_rows_sharing_one_scale_are_broken() {
        let float = ElemType::Float(FloatKind::F32);
        let shared = PlainTensor::zeros(&client(), &[4, 1], [0, 1], float);
        assert!(matches!(
            scales_of_rows(&rows_of_fp8_under(shared)),
            Err(Decline::Broken { .. })
        ));
    }

    #[test]
    fn a_producer_binds_pitched_scales_of_rows_in_the_caller_s_buffer() {
        let float = ElemType::Float(FloatKind::F32);
        let scales = PlainTensor::zeros(&client(), &[4, 1], [4, 1], float);
        let stored = rows_of_fp8_under(scales.clone());
        let binding = scales_of_rows(&stored).expect("one column");
        assert_eq!(binding.strides.to_vec(), [4]);
        assert!(binding.handle.claim_key() == scales.binding().handle.claim_key());
    }

    #[test]
    fn block_scale_words_off_a_word_are_broken() {
        let client = client();
        let u8s = ElemType::UInt(UIntKind::U8);
        let mut scales = PlainTensor::zeros(&client, &[5, 8], [8, 1], u8s).into_binding();
        scales.shape = [4, 8].into();
        scales.handle.offset_start = Some(2);
        let stored = StoredTensor::new(
            PlainTensor::zeros(&client, &[4, 8], [8, 1], WORD),
            PlainTensor::new(scales, u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            nvfp4_scheme(),
            K,
            None,
            [(K, 128), (N, 4)],
        );
        assert!(matches!(
            block_scale_words(&stored, 4, 2),
            Err(Decline::Broken { .. })
        ));
    }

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

    /// Four rows of 8 scale bytes, pitched to 16 bytes as a rounding allocator lays them.
    fn pitched_scales() -> StoredTensor {
        let client = client();
        StoredTensor::new(
            PlainTensor::zeros(&client, &[4, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[4, 8], [16, 1], ElemType::UInt(UIntKind::U8)),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            nvfp4_scheme(),
            K,
            None,
            [(K, 128), (N, 4)],
        )
    }

    #[test]
    fn block_scale_words_steps_a_batch_of_one_row_pages_at_the_buffer_pitch() {
        let batched = pitched_scales()
            .batched(4, EXPERT)
            .expect("four rows batch by one");
        let binding =
            block_scale_words(&batched, view::stored_rows(&batched), 2).expect("an aligned pitch");
        assert_eq!(binding.strides[0], 4);
    }

    #[test]
    fn block_scale_words_reads_one_unstacked_row_whatever_the_buffer_strides() {
        let client = client();
        let one_row = StoredTensor::new(
            PlainTensor::zeros(&client, &[1, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[4, 1], [1, 1], ElemType::UInt(UIntKind::U8)),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            nvfp4_scheme(),
            K,
            None,
            [(K, 64), (N, 1)],
        );
        let binding = block_scale_words(&one_row, 1, 1).expect("one row needs no pitch");
        assert_eq!(binding.strides[0], 1);
    }

    #[test]
    fn bind_by_role_rejects_untiled_scales_and_binds_tiled_scales() {
        use super::super::base::StoredTiles;
        use crate::kernels::{
            CubeStagedRegionMatmulRoutineSettings, MatmulRegion, MatmulRegionOutput,
            MatmulRegionSpec, MatmulRegionStrategy, MatmulTensors,
        };
        use cubecl::ir::FloatKind;
        use cubek_std::devices;
        use cubek_std::layout::tile_order::TileWords;

        let client = client();
        let mut hw = devices::rdna4();
        let client_hw = client.properties().hardware.max_shared_memory_size;
        let topology = devices::topology(&mut hw);
        topology.max_shared_memory_size = topology.max_shared_memory_size.min(client_hw);
        let scheme = nvfp4_scheme();
        let (m, n, k) = (64, 128, 256);
        let tiled_order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        let words_per_load = hw.load_values(WORD);
        let tiled_rhs = StoredTensor::new(
            PlainTensor::zeros(&client, &[n, k / 8], [k / 8, 1], WORD),
            PlainTensor::zeros(
                &client,
                &[n, k / 16],
                [k / 16, 1],
                ElemType::UInt(UIntKind::U8),
            ),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            scheme,
            K,
            Some(StoredTiles {
                order: tiled_order,
                across: N,
                words: words_per_load,
            }),
            [(K, k), (N, n)],
        );
        let f16 = ElemType::Float(FloatKind::F16);
        let lhs = StoredTensor::plain(PlainTensor::zeros(&client, &[m, k], [k, 1], f16));
        let half = PlainTensor::zeros(&client, &[m, n / 2], [n / 2, 1], f16);
        let tensors: MatmulTensors<MatmulRegionOutput> =
            MatmulTensors::for_region(&client, lhs, tiled_rhs.clone(), ColumnRoles::Pairs, half)
                .expect("valid paired region tensors");
        let problem = tensors.problem();
        let prepared = CubeStagedRegionMatmulRoutineSettings::all_list(&hw)
            .into_iter()
            .find_map(|s| {
                MatmulRegion::new(MatmulRegionStrategy::Specific(s))
                    .prepare(&hw, &problem, MatmulRegionSpec::default())
                    .ok()
            })
            .expect("RDNA4 prepares paired region");
        let launch = prepared.prepared_launch();
        let rhs_width = launch.operand_widths().expect("operand widths settled")[1];
        let compiled = launch.blueprint().partitioning().clone();
        let launcher = Launcher::new(
            &client,
            compiled,
            launch.concrete_space(),
            cubecl::tile::launch::Grid::Stated {
                cube_count: cubecl::prelude::CubeCount::Static(1, 1, 1),
                cube_dim: cubecl::prelude::CubeDim::new_1d(1),
            },
        )
        .expect("1-unit region launcher builds on any test device");
        assert!(launcher.space().contains(S));
        let tiled_operand = tiled_rhs.operand();
        assert!(
            bind(
                &tiled_rhs,
                &launcher,
                tiled_operand,
                rhs_width,
                BlockScales::Fields,
                OuterScale::Factored,
            )
            .is_ok()
        );

        let untiled_order = TileOrder::laid(&scheme, TileWords::RowByRow, (32, 8))
            .expect("NVFP4 lays a 32 x 8 tile")
            .in_roles(ColumnRoles::Pairs);
        assert!(!untiled_order.scales_in_tiles());
        let untiled_operand = Operand::of_scheme(&scheme, K, [K, N])
            .and_then(|op| op.in_tile_order(untiled_order, N, words_per_load))
            .expect("untiled-scale operand builds");
        let err = bind(
            &tiled_rhs,
            &launcher,
            untiled_operand,
            rhs_width,
            BlockScales::Fields,
            OuterScale::Factored,
        )
        .err()
        .expect("by-role bind rejects scales not stored in tiles");
        assert!(matches!(err, Decline::Broken { .. }), "{err:?}");
    }

    /// Binding tile-ordered NVFP4 row-by-row weights at `width = 32` (`words_per_load = 4`)
    /// produces a valid 4-word `TileTensorLaunch` spanning two contiguous scale blocks along `K`.
    #[test]
    fn bind_tiled_words_handles_four_word_nvfp4_load() {
        use super::super::base::StoredTiles;
        use cubecl::ir::{AddressType, FloatKind, settings};
        use cubecl::prelude::{KernelLauncher, KernelSettings, LaunchArg};
        use cubecl::tile::launch::Grid as TileGrid;
        use cubecl::tile::{Levels, Partitioning, Space, TileTensor};
        use cubek_std::layout::tile_order::TileWords;
        use cubek_std::matmul_dimensions::{KB, KI, NI};

        let client = client();
        let scheme = nvfp4_scheme();
        let (n, k) = (64, 256);
        let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 lays a 128 x 8 tile");
        let rhs = StoredTensor::new(
            PlainTensor::zeros(&client, &[n, k / 8], [k / 8, 1], WORD),
            PlainTensor::zeros(
                &client,
                &[n, k / 16],
                [k / 16, 1],
                ElemType::UInt(UIntKind::U8),
            ),
            Some(PlainTensor::zeros(
                &client,
                &[1, 1],
                [1, 1],
                ElemType::Float(FloatKind::F32),
            )),
            scheme,
            K,
            Some(StoredTiles {
                order,
                across: N,
                words: 4,
            }),
            [(K, k), (N, n)],
        );
        let wide_operand = rhs
            .operand()
            .by_load(N, 4)
            .expect("NVFP4 row-by-row supports 4-word loads");
        assert_eq!(wide_operand.read(K), 32);
        assert_eq!(wide_operand.read_values(), 32);

        let space = Space::new(&[(NI, n), (KB, k / 16), (KI, 16)]);
        let levels = Levels::leaf(&[(NI, 1), (KB, 2), (KI, 16)])
            .cubes(&[NI])
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let launcher = Launcher::new(&client, partitioning, &space, TileGrid::FromLevels)
            .expect("launcher builds for tiled space");
        let bound = bind(
            &rhs,
            &launcher,
            wide_operand,
            32,
            BlockScales::Fields,
            OuterScale::Factored,
        )
        .expect("32-value (4-word) NVFP4 tile-order binding should succeed");

        let mut kernel_launcher = KernelLauncher::new(KernelSettings::new(
            settings::Dim3::new_single(),
            settings::ExecutionMode::Checked,
            AddressType::U32,
        ));
        let compiled = TileTensor::register(bound, &mut kernel_launcher);
        let rendered = format!("{compiled:?}");
        assert!(
            rendered.contains("width: 4"),
            "expected 4-word (128-bit) vector width, got: {rendered}"
        );
    }
}
