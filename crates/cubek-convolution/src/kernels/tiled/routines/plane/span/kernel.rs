use crate::kernels::tiled::problem::OUT;
use crate::kernels::tiled::{B, ConvEpilogue, G, plane_epilogue, plane_inside};
use cubecl::tile::{Dimension, Partitioning, Region, SoftwareMatmul, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::plane::plane_window_microkernel;

/// The physical axis of the input, the ring and the output that holds their sequence: the batch,
/// or the ring's slot.
const SEQUENCE_AXIS: usize = 0;
/// The physical axis of the input, the ring and the output along a sequence: the packed rows, or
/// the ring's columns.
const ROW_AXIS: usize = 1;
/// The output dimension along a sequence: a row's place in its span.
const ROWS: Dimension = OUT[0];

/// Every plane of a launch over packed sequences, laid as a batch of `sequences` spans of at most
/// the problem's output extent: each plane's box of a sequence's span is the plane window
/// microkernel's, its input read over the span's rows alone and, in a span's first box, the
/// positions before them read from the ring of the sequence's slot in at most two runs of its
/// columns. Each unit of a span's first row block then writes the span's last values of its
/// channels into the ring, after its own reads of it: no other unit reads the ring.
///
/// # Operands
///
/// - `input`, `ring`: the packed rows `[1, rows, channels]` and the ring
///   `[slots, columns, channels]`, both gathered through the input's projection.
/// - `rhs`: the weight.
/// - `out`: the packed output rows.
/// - `input_lines`, `ring_lines`: the same input and ring as lines, for the ring's advance.
/// - `table`: four `u32` a sequence: its slot, the positions it held, its first row, its rows.
/// - `out_lines`, `epilogue_input`, `bias`, `gate`: the output, the input, the bias and the gate as
///   lines of `M` channels, read by the `epilogue` where there is one.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn plane_span_conv_kernel<EA: Numeric, EL: Numeric, EO: Float, N: Size, M: Size>(
    input: &TileTensor<'_>,
    ring: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    input_lines: &Tensor<Vector<EL, N>>,
    ring_lines: &mut Tensor<Vector<EL, N>>,
    table: &Tensor<u32>,
    out_lines: &mut Tensor<Vector<EO, M>>,
    epilogue_input: &Tensor<Vector<EL, M>>,
    bias: ComptimeOption<&Tensor<Vector<EO, M>>>,
    gate: ComptimeOption<&Tensor<Vector<EO, M>>>,
    scale: f32,
    columns: usize,
    channels: usize,
    partitioning: Partitioning,
    #[comptime] block: SoftwareMatmul,
    #[comptime] bounded: Vec<Dimension>,
    #[comptime] past_rows: usize,
    #[comptime] unit_lines: usize,
    #[comptime] epilogue: Option<ConvEpilogue>,
    #[comptime] unit_rows: usize,
    #[comptime] epilogue_lines: usize,
    extents: Sequence<usize>,
    #[define(EA, EL, EO)] _elements: [ElemType; 3],
) {
    let input = input.tile(&partitioning);
    let ring = ring.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let out = out.tile_mut(&partitioning);

    for plane in &partitioning {
        if plane_inside(&plane, bounded.clone(), &extents) {
            let sequence = plane.origin(B);
            let entry = sequence * 4;
            let span = SpanEntry {
                slot: usize::cast_from(table[entry]),
                held: usize::cast_from(table[entry + 1]),
                first: usize::cast_from(table[entry + 2]),
                rows: usize::cast_from(table[entry + 3]),
            };
            if plane.origin(ROWS) < span.rows {
                plane_span_microkernel::<EL, N>(
                    &plane,
                    sequence,
                    &span,
                    &input,
                    &ring,
                    &rhs,
                    &out,
                    input_lines,
                    ring_lines,
                    columns,
                    channels,
                    block,
                    past_rows,
                    unit_lines,
                );
                if comptime!(epilogue.is_some()) {
                    plane_epilogue::<EL, EO, M>(
                        &plane,
                        out_lines,
                        epilogue_input,
                        &bias,
                        &gate,
                        scale,
                        span.first,
                        span.rows,
                        channels,
                        comptime!(epilogue.unwrap_or_default()),
                        unit_rows,
                        epilogue_lines,
                    );
                }
            }
        }
    }
}

/// One sequence's place in the packed rows and in the ring.
#[derive(CubeType)]
pub struct SpanEntry {
    pub slot: usize,
    pub held: usize,
    pub first: usize,
    pub rows: usize,
}

/// One plane's box of `sequence`'s span: the input and the output placed at the span's rows, the
/// ring's two runs added where the box holds rows that read before the span, then the ring's
/// advance.
#[allow(clippy::too_many_arguments)]
#[cube]
fn plane_span_microkernel<EL: Numeric, N: Size>(
    plane: &Region,
    sequence: usize,
    span: &SpanEntry,
    input: &Tile,
    ring: &Tile,
    rhs: &Tile,
    out: &Tile,
    input_lines: &Tensor<Vector<EL, N>>,
    ring_lines: &mut Tensor<Vector<EL, N>>,
    columns: usize,
    channels: usize,
    #[comptime] block: SoftwareMatmul,
    #[comptime] past_rows: usize,
    #[comptime] unit_lines: usize,
) {
    // The launch's batch is the sequences, the buffers' one batch is every sequence's.
    let to_buffer = 0i32 - i32::cast_from(sequence);
    let rows = input
        .rebased_along(SEQUENCE_AXIS, 0usize, to_buffer, 1usize)
        .rebased_along(ROW_AXIS, span.first, 0i32, span.rows);
    let written = out
        .rebased_along(SEQUENCE_AXIS, 0usize, to_buffer, 1usize)
        .rebased_along(ROW_AXIS, span.first, 0i32, span.rows);
    if plane.origin(ROWS) < past_rows {
        // A tap `q` positions before the span's first row reads position `held - q`: in the
        // columns from 0 up to `held`'s where those hold it, else in the columns that wrapped.
        let newest = span.held % columns;
        let kept = span.held.min(columns);
        let slot = ring.rebased_along(SEQUENCE_AXIS, span.slot, to_buffer, 1usize);
        let past = slot.rebased_along(ROW_AXIS, 0usize, i32::cast_from(newest), newest);
        // An empty run starts at its slot's first column, which a masked read still addresses.
        let mut wrapped_from = 0usize;
        if kept > newest {
            wrapped_from = newest + columns - kept;
        }
        let wrapped = slot.rebased_along(
            ROW_AXIS,
            wrapped_from,
            i32::cast_from(kept),
            kept - newest,
        );
        plane_window_microkernel(
            plane.clone(),
            &rows,
            ComptimeOption::new_Some(past),
            ComptimeOption::new_Some(wrapped),
            rhs,
            &written,
            block,
        );
        advance_ring::<EL, N>(
            plane,
            span,
            input_lines,
            ring_lines,
            columns,
            channels,
            unit_lines,
        );
    } else {
        plane_window_microkernel(
            plane.clone(),
            &rows,
            ComptimeOption::new_None(),
            ComptimeOption::new_None(),
            rhs,
            &written,
            block,
        );
    }
}

/// Each unit of `plane` holding the span's first row writes the span's last `min(rows, columns)`
/// input rows of its channels into the ring, row `r` at column `(held + r) mod columns`.
#[allow(clippy::too_many_arguments)]
#[cube]
fn advance_ring<EL: Numeric, N: Size>(
    plane: &Region,
    span: &SpanEntry,
    input_lines: &Tensor<Vector<EL, N>>,
    ring_lines: &mut Tensor<Vector<EL, N>>,
    columns: usize,
    channels: usize,
    #[comptime] unit_lines: usize,
) {
    let width = N::value();
    let lines_a_row = channels / width;
    let kept = span.rows.min(columns);
    for unit in plane {
        if unit.origin(ROWS) == 0 {
            let first_line = unit.origin(G) / width;
            for row in span.rows - kept..span.rows {
                let column = (span.held + row) % columns;
                let from = (span.first + row) * lines_a_row;
                let to = (span.slot * columns + column) * lines_a_row;
                for line in first_line..first_line + unit_lines {
                    if line < lines_a_row {
                        ring_lines[to + line] = input_lines[from + line];
                    }
                }
            }
        }
    }
}
