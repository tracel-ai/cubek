use super::offsets::TapOffsetValues;
use super::slots::{SpanField, span_field, span_of_slot};
use crate::kernels::tiled::problem::{OUT, TAP};
use crate::kernels::tiled::{B, G};
use cubecl::std::tensor::layout::CoordsDyn;
use cubecl::tile::procedural::{MemoryValues, Procedural, Sum};
use cubecl::tile::{Dimension, Partitioning, Region, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::plane::{LhsRunPair, LhsRuns, PlaneWindowMatmulMicrokernel};
use cubek_microkernel::matmul::unit::UnitRegistersBlock;

/// The dimension along a span: a row's place in its cube's box.
const ROWS: Dimension = OUT[0];
/// The taps of the one spatial dim.
const TAPS: Dimension = TAP[0];

/// A cube for every block slot and box of channels. Each unit finds the slot's sequence and block
/// in the span table. The units contract the block's rows of the span, the first block's past read
/// from the sequence's ring as further terms of the same held sum, and drain it. Once every unit
/// of the cube has read, those of a span's first block write its newest rows into the ring. A slot
/// past the last block contracts and writes nothing.
///
/// # Assumptions
///
/// - Every slot of the table is below the ring's slot count.
/// - The past is at most a box's rows, and the ring has at least as many columns as the past, and
///   one at least.
///
/// # Operands
///
/// - `input`: the packed rows `[1, rows, channels]`, gathered by the causal window.
/// - `rhs`: the filters.
/// - `offsets`: `[rows, groups, taps]` added to the filters, where the launch has them.
/// - `ring`: `[slots, columns, channels]`, gathered as the input is, read and advanced.
/// - `table`: four `u32` a sequence: its slot, the positions held, its first row, its rows. Read
///   by its strides: a tile operand's axes are dimensions of the launch's space, which the
///   sequences and their fields are not.
/// - `out`: the packed output rows.
/// - `ring_columns`: the columns of the ring.
/// - `past_row_count`: the rows before a position that its taps reach.
/// - `channels_per_offset_group`: the channels sharing one filter's offsets.
/// - `partitioning`: how the cubes, planes and units lay over the block slots.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "a launch takes each operand apart"
)]
#[cube(launch_unchecked)]
pub fn plane_window_span_conv_kernel<EA: Float, EL: Numeric, EO: Float>(
    input: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    offsets: ComptimeOption<&TileTensor<'static>>,
    ring: &mut TileTensor<'_>,
    table: &Tensor<u32>,
    out: &mut TileTensor<'_>,
    ring_columns: u32,
    channels_per_offset_group: u32,
    past_row_count: u32,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
    #[comptime] block: UnitRegistersBlock,
    #[comptime] reads_ring: bool,
    #[define(EA, EL, EO)] _elements: [ElemType; 3],
) {
    let input = input.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let offsets = offsets.map(|offsets| offsets.tile(&partitioning));
    let ring = ring.tile_mut(&partitioning);
    let out = out.tile_mut(&partitioning);
    let sequences = table.shape(0) as u32;
    let box_rows = comptime!(partitioning.space().extent(ROWS) as u32).runtime();

    for cube in &partitioning {
        let (sequence, block_index) = span_of_slot(
            table.as_slice(),
            table.stride(0) as u32,
            table.stride(1) as u32,
            sequences,
            box_rows,
            cube.origin(B) as u32,
        );
        let span = SpanEntry::read(table, sequence, sequences);
        cube_span_box_sum::<EA>(
            &cube,
            block_index,
            &span,
            &input,
            &rhs,
            &offsets,
            &ring,
            &out,
            ring_columns,
            channels_per_offset_group,
            &partitioning,
            microkernel,
            reads_ring,
        );
        // Every unit's reads of the ring precede every unit's writes of it.
        sync_cube();
        cube_span_box_advance::<EL>(
            &cube,
            block_index,
            &span,
            &input,
            &ring,
            ring_columns,
            block,
            past_row_count,
        );
    }
}

/// One sequence's row of the span table, empty for a slot past the last block.
#[derive(CubeType)]
struct SpanEntry {
    pub slot: u32,
    pub held_position_count: u32,
    pub first_row: u32,
    pub row_count: u32,
}

#[cube]
impl SpanEntry {
    fn read(table: &Tensor<u32>, sequence: u32, sequences: u32) -> SpanEntry {
        let (stride, field_stride) = (table.stride(0) as u32, table.stride(1) as u32);
        let cells = table.as_slice();
        SpanEntry {
            slot: span_field(
                cells,
                stride,
                field_stride,
                sequences,
                sequence,
                comptime!(SpanField::Slot),
            ),
            held_position_count: span_field(
                cells,
                stride,
                field_stride,
                sequences,
                sequence,
                comptime!(SpanField::Held),
            ),
            first_row: span_field(
                cells,
                stride,
                field_stride,
                sequences,
                sequence,
                comptime!(SpanField::First),
            ),
            row_count: span_field(
                cells,
                stride,
                field_stride,
                sequences,
                sequence,
                comptime!(SpanField::Rows),
            ),
        }
    }
}

/// `tile`, one batch of packed rows, as the box of the block `shift_rows` rows into `span`: zero
/// and unwritten outside the span.
#[cube]
fn span_rows(tile: &Tile, span: &SpanEntry, from_slot: i32, shift_rows: u32) -> Tile {
    let (first_batch, batch_count) = (0usize, 1usize);
    tile.rebased_along(B, first_batch, from_slot, batch_count)
        .rebased_along(
            ROWS,
            span.first_row as usize,
            shift_rows as i32,
            span.row_count as usize,
        )
}

/// The ring's two runs of the positions before `span`, as the first block's box reaches them: the
/// columns up to `held`'s, then those that wrapped.
#[cube]
fn span_ring_runs(ring: &Tile, span: &SpanEntry, from_slot: i32, ring_columns: u32) -> LhsRunPair {
    let newest = span.held_position_count % ring_columns;
    let kept = span.held_position_count.min(ring_columns);
    // An empty run starts at its slot's first column, which a masked read still addresses.
    let wrapped_from = select(kept > newest, newest + ring_columns - kept, 0u32);
    let slot_count = 1usize;
    let slot = ring.rebased_along(B, span.slot as usize, from_slot, slot_count);
    let first_column = 0usize;
    LhsRunPair {
        second: slot.rebased_along(ROWS, first_column, newest as i32, newest as usize),
        third: slot.rebased_along(
            ROWS,
            wrapped_from as usize,
            kept as i32,
            (kept - newest) as usize,
        ),
    }
}

/// The filters of the block's rows: `weight`, plus the offsets of the packed row each output row
/// is, from `first_row`.
#[cube]
fn span_weight(
    weight: &Tile,
    offsets: &ComptimeOption<Tile>,
    first_row: u32,
    channels_per_offset_group: u32,
    partitioning: &Partitioning,
) -> Tile {
    #[comptime]
    match offsets {
        ComptimeOption::Some(offsets) => offset_weight(
            weight,
            offsets,
            first_row,
            channels_per_offset_group,
            partitioning,
        ),
        ComptimeOption::None => weight.clone(),
    }
}

/// `weight` plus `offsets`, computed where they are read.
#[cube]
fn offset_weight(
    weight: &Tile,
    offsets: &Tile,
    first_row: u32,
    channels_per_group: u32,
    partitioning: &Partitioning,
) -> Tile {
    let dimensions = comptime!(partitioning.space().subspace(&[ROWS, TAPS, G]));
    let recipe = Sum::<MemoryValues, TapOffsetValues>::of(
        weight.values(),
        TapOffsetValues {
            values: offsets.values(),
            first_row,
            channels_per_group,
        },
    );
    Procedural::new::<f32, Sum<MemoryValues, TapOffsetValues>>(dimensions, recipe)
        .tile_in::<f32>(partitioning)
}

/// The block `block_index` of `span` contracted by every plane of `cube` whose box holds some of
/// it.
#[allow(
    clippy::too_many_arguments,
    reason = "one box reads each operand of the launch"
)]
#[cube]
fn cube_span_box_sum<EA: Float>(
    cube: &Region,
    block_index: u32,
    span: &SpanEntry,
    input: &Tile,
    rhs: &Tile,
    offsets: &ComptimeOption<Tile>,
    ring: &Tile,
    out: &Tile,
    ring_columns: u32,
    channels_per_offset_group: u32,
    partitioning: &Partitioning,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
    #[comptime] reads_ring: bool,
) {
    let box_rows = comptime!(out.space().extent(ROWS) as u32).runtime();
    let channels = comptime!(out.space().extent(G));
    let shift_rows = block_index * box_rows;
    // The launch's batch is the block slots, every buffer's one batch is every slot's.
    let from_slot = 0i32 - cube.origin(B) as i32;
    let rows = span_rows(input, span, from_slot, shift_rows);
    let written = span_rows(out, span, from_slot, shift_rows);
    let weight = span_weight(
        rhs,
        offsets,
        span.first_row + shift_rows,
        channels_per_offset_group,
        partitioning,
    );
    let past = span_ring_runs(ring, span, from_slot, ring_columns);

    for plane in cube {
        let inside = plane.origin(G) < channels
            && shift_rows as usize + plane.origin(ROWS) < span.row_count as usize;
        if inside {
            plane_window_span_sum::<EA>(
                &plane,
                block_index,
                &rows,
                &past,
                &weight,
                &written,
                microkernel,
                reads_ring,
            );
        }
    }
}

/// One plane's box: the rows of the span, and in its first block the ring's runs beside them.
#[allow(
    clippy::too_many_arguments,
    reason = "one plane reads each operand of the launch"
)]
#[cube]
fn plane_window_span_sum<EA: Float>(
    plane: &Region,
    block_index: u32,
    rows: &Tile,
    past: &LhsRunPair,
    weight: &Tile,
    out: &Tile,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
    #[comptime] reads_ring: bool,
) {
    if block_index == 0 {
        plane_window_span_runs_sum::<EA>(
            plane,
            &first_block_runs(rows, past, reads_ring),
            weight,
            out,
            microkernel,
        )
    } else {
        plane_window_span_runs_sum::<EA>(plane, &rows_alone(rows), weight, out, microkernel)
    }
}

/// The runs a span's first block reads: the ring's too where its taps reach before the span.
#[cube]
fn first_block_runs(rows: &Tile, past: &LhsRunPair, #[comptime] reads_ring: bool) -> LhsRuns {
    LhsRuns {
        first: rows.clone(),
        rest: ring_rest(past, reads_ring),
    }
}

#[cube]
fn ring_rest(past: &LhsRunPair, #[comptime] reads_ring: bool) -> ComptimeOption<LhsRunPair> {
    #[comptime]
    match reads_ring {
        true => ComptimeOption::new_Some(past.clone()),
        false => ComptimeOption::new_None(),
    }
}

#[cube]
fn rows_alone(rows: &Tile) -> LhsRuns {
    LhsRuns {
        first: rows.clone(),
        rest: ComptimeOption::new_None(),
    }
}

/// The plane's blocks of `out`, each unit's sum over `runs` stored.
#[cube]
fn plane_window_span_runs_sum<EA: Float>(
    plane: &Region,
    runs: &LhsRuns,
    weight: &Tile,
    out: &Tile,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
) {
    microkernel
        .runtime()
        .matmul_runs::<EA>(plane, runs, weight, out)
}

/// The ring advanced by `span`'s newest rows, by the cube of its first block.
#[allow(
    clippy::too_many_arguments,
    reason = "one box copies its share of the rows"
)]
#[cube]
fn cube_span_box_advance<EL: Numeric>(
    cube: &Region,
    block_index: u32,
    span: &SpanEntry,
    input: &Tile,
    ring: &Tile,
    ring_columns: u32,
    #[comptime] block: UnitRegistersBlock,
    past_row_count: u32,
) {
    if block_index == 0 {
        cube_span_ring_advance::<EL>(cube, span, input, ring, ring_columns, block, past_row_count);
    }
}

/// Each unit of `cube` copying its channels of `span`'s last `min(rows, columns)` input rows into
/// the ring of the span's slot, row `r` of the span at column `(held + r) mod columns`.
///
/// # Assumptions
///
/// - Every unit of `cube` has passed a barrier since it last read the ring.
/// - `input` and `ring` are the launch's own tiles.
#[cube]
fn cube_span_ring_advance<EL: Numeric>(
    cube: &Region,
    span: &SpanEntry,
    input: &Tile,
    ring: &Tile,
    ring_columns: u32,
    #[comptime] block: UnitRegistersBlock,
    past_row_count: u32,
) {
    let size!(L) = input.vector_size();
    // The gathered window starts the past rows before the buffer: moved back, a coordinate is a
    // row of the span, or a column of the ring.
    let back = past_row_count as i32;
    let rows = input.rebased_along(ROWS, span.first_row as usize, back, span.row_count as usize);
    let (first_column, slot_count, unmoved) = (0usize, 1usize, 0i32);
    let mut columns = ring
        .rebased_along(B, span.slot as usize, unmoved, slot_count)
        .rebased_along(ROWS, first_column, back, ring_columns as usize);
    for plane in cube {
        for unit in plane {
            unit_ring_advance::<EL, L>(&unit, &rows, &mut columns, span, ring_columns, block);
        }
    }
}

/// The unit's channels of the rows it copies: of every box of rows, those at its block's place.
#[cube]
fn unit_ring_advance<EL: Numeric, L: Size>(
    unit: &Region,
    rows: &Tile,
    columns: &mut Tile,
    span: &SpanEntry,
    ring_columns: u32,
    #[comptime] block: UnitRegistersBlock,
) {
    let space = comptime!(rows.space());
    let box_rows = comptime!(space.extent(ROWS) as u32);
    let block_rows = comptime!(block.rows.get() as u32);
    let width = L::value();
    let block_lines = comptime!(block.columns.get().div_ceil(width));
    let line_count = comptime!(space.extent(G).div_ceil(width));
    let first_line = unit.origin(G) / width;
    let kept = span.row_count.min(ring_columns);
    let from = rows.view::<EL, L>();
    let mut to = columns.view_mut::<EL, L>();

    let mut offset = unit.origin(ROWS) as u32;
    while offset < kept {
        for copied in offset..(offset + block_rows).min(kept) {
            let row = span.row_count - kept + copied;
            let column =
                (span.held_position_count % ring_columns + row % ring_columns) % ring_columns;
            for line in first_line..(first_line + block_lines).min(line_count.runtime()) {
                to.write_checked(
                    line_position(column, line as u32),
                    from.read_checked(line_position(row, line as u32)),
                );
            }
        }
        offset += box_rows;
    }
}

/// Line `line` of row `row` of a window over one batch.
#[cube]
fn line_position(row: u32, line: u32) -> CoordsDyn {
    let mut position = CoordsDyn::new();
    position.push(0u32);
    position.push(row);
    position.push(line);
    position
}

#[cfg(test)]
mod tests;
