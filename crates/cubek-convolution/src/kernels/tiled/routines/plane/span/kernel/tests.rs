use super::*;
use crate::kernels::tiled::B;
use crate::kernels::tiled::component_support::{
    F32, OutputShape, bound, launcher, plane_width, tensor, written,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Level, Space};
use cubecl::zspace::shape;
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{
    MatmulDestination, MatmulDimensions, MatmulLayout, MatmulOperands, MatmulReading, MatmulRows,
    MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::{Microkernel, OperandSource};
use cubek_test_utils::{HostData, HostDataVec, ScopeChecker, Written};

const SLOT_COUNT: usize = 2;
const SPARE_ROW_COUNT: usize = 2;
/// What the ring held before the launch.
const UNTOUCHED: f32 = -1.0;
const BLOCK_ROW_COUNT: usize = 2;
const BLOCK_COLUMN_COUNT: usize = 2;
const BLOCK_COUNT: usize = 3;
const ROW_PLANE_COUNT: usize = 2;

/// Every cube of the launch advancing the ring by one span.
///
/// # Operands
///
/// - `input`: `[1, rows, channels]`.
/// - `ring`: `[slots, columns, channels]`.
/// - `slot`, `held_position_count`, `first_row`, `row_count`: the span's table row.
/// - `ring_columns`: the columns of the ring.
/// - `partitioning`: how the cubes, planes and units lay over a box of rows and the channels.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn ring_advance_kernel<E: Numeric>(
    input: &TileTensor<'_>,
    ring: &mut TileTensor<'_>,
    slot: u32,
    held_position_count: u32,
    first_row: u32,
    row_count: u32,
    ring_columns: u32,
    partitioning: Partitioning,
    #[comptime] block: UnitRegistersBlock,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let ring = ring.tile_mut(&partitioning);
    let span = SpanEntry {
        slot,
        held_position_count,
        first_row,
        row_count,
    };
    // The tiles bound here start at their buffers, with no past to move back over.
    let past_row_count = 0u32;
    for cube in &partitioning {
        cube_span_ring_advance::<E>(
            &cube,
            &span,
            &input,
            &ring,
            ring_columns,
            block,
            past_row_count,
        );
    }
}

/// One span, written into the second slot of a ring.
#[derive(Debug, Clone, Copy)]
struct RingAdvanceCase {
    held_position_count: usize,
    first_row: usize,
    row_count: usize,
    ring_column_count: usize,
}

struct RingAdvanceScopeChecker;

impl RingAdvanceScopeChecker {
    const SLOT: usize = 1;

    fn channel_count(plane_width: usize) -> usize {
        OutputShape::overhanging_plane_width(plane_width).channel_count
    }

    fn input(case: &RingAdvanceCase, channel_count: usize) -> Vec<f32> {
        let cell_count = (case.first_row + case.row_count + SPARE_ROW_COUNT) * channel_count;
        (0..cell_count).map(|i| (i % 251) as f32).collect()
    }

    fn work_item() -> MatmulWorkItem {
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: F32,
                rhs: F32,
                out: F32,
            },
            sum: F32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions {
                m: ROWS,
                n: G,
                k: TAPS,
            },
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }
}

impl ScopeChecker for RingAdvanceScopeChecker {
    type Case = RingAdvanceCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let hw = Hardware::from_client(client);
        let plane_width = plane_width(client);
        let channel_count = Self::channel_count(plane_width);
        let microkernel = UnitRegistersMatmulMicrokernel::best(
            &hw,
            &Self::work_item(),
            &UnitRegistersMatmulMicrokernelSettings {
                rows: NonZeroUsize::new(BLOCK_ROW_COUNT).expect("a row"),
                columns: NonZeroUsize::new(BLOCK_COLUMN_COUNT).expect("a column"),
                depth: NonZeroUsize::MIN,
            },
        )?;
        let block = microkernel.block();
        let levels: Vec<Level> = microkernel
            .block_tiling()
            .units_distributed(G, BLOCK_COUNT)
            .planes(&[(ROWS, ROW_PLANE_COUNT), (G, 1)])
            .cubes(&[G])
            .build();
        let box_row_count = block.rows.get() * ROW_PLANE_COUNT;
        let space = Space::new(&[(B, 1), (ROWS, box_row_count), (G, channel_count), (TAPS, 1)]);
        let partitioning = Partitioning::new(space.clone(), levels);
        let launcher = launcher(client, partitioning, &space, plane_width as u32)?;
        let units = launcher.cube_dim().num_elems() as usize;
        let values = Self::input(case, channel_count);
        let row_count = values.len() / channel_count;
        let input = tensor(client, &[1, row_count, channel_count], values);
        let ring_shape = [SLOT_COUNT, case.ring_column_count, channel_count];
        let untouched = vec![UNTOUCHED; ring_shape.iter().product()];
        let ring = tensor(client, &ring_shape, untouched);
        // SAFETY: both operands are tiles bound through the launcher, which masks the accesses a
        // box reaches past them; the kernel indexes no buffer but through those tiles and holds no
        // shared memory.
        unsafe {
            ring_advance_kernel::launch_unchecked(
                launcher.client(),
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(&input, &[B, ROWS, G], units),
                bound(&ring, &[B, ROWS, G], units),
                Self::SLOT as u32,
                case.held_position_count as u32,
                case.first_row as u32,
                case.row_count as u32,
                case.ring_column_count as u32,
                launcher.partitioning_arg(),
                block,
                F32,
            );
        }
        Ok(written(ring))
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let client = cubecl::test_device().client();
        let channel_count = Self::channel_count(plane_width(&client));
        let input = Self::input(case, channel_count);
        let shape = shape![SLOT_COUNT, case.ring_column_count, channel_count];
        let mut ring = vec![UNTOUCHED; SLOT_COUNT * case.ring_column_count * channel_count];
        for row in case.row_count - case.row_count.min(case.ring_column_count)..case.row_count {
            let column = (case.held_position_count + row) % case.ring_column_count;
            let to = (Self::SLOT * case.ring_column_count + column) * channel_count;
            let from = (case.first_row + row) * channel_count;
            ring[to..to + channel_count].copy_from_slice(&input[from..from + channel_count]);
        }
        vec![HostData::row_major(HostDataVec::F32(ring), shape)]
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        0.0
    }
}

#[test]
fn the_ring_holds_a_spans_newest_rows_at_their_columns() {
    let longer_than_the_ring = RingAdvanceCase {
        held_position_count: 4,
        first_row: 3,
        row_count: 11,
        ring_column_count: 6,
    };
    let wrapping = RingAdvanceCase {
        held_position_count: 7,
        first_row: 0,
        row_count: 3,
        ring_column_count: 8,
    };
    RingAdvanceScopeChecker.check([longer_than_the_ring, wrapping]);
}
