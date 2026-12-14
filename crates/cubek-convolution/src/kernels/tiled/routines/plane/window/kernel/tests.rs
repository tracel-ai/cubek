use super::*;
use crate::kernels::tiled::component_support::{
    F32, OutputShape, bias_of_channel_count, bound, launcher, lhs_of_cell_count, plane_width,
    rhs_of_cell_count, tensor, written,
};
use crate::kernels::tiled::{B, CI, CO, bias_tile};
use core::num::NonZeroUsize;
use cubecl::prelude::SequenceArg;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Level, Partitioning, Space};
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

const DEPTH_CELLS: usize = 7;
/// Output rows past the product's, in the space and the output, so a plane starts beyond the
/// bounded rows and must leave them as they were.
const OVERHANG_ROW_COUNT: usize = 2;
/// What the output held before the launch, near the scale of the products so that a cell written
/// by mistake is far from it in every channel.
const UNTOUCHED: f32 = -100.0;
const BLOCK_COUNT: usize = 3;
const BLOCK_ROW_COUNT: usize = 2;
const BLOCK_COLUMN_COUNT: usize = 2;

/// Every plane of the launch running the microkernel alone, bounded on the rows and columns.
///
/// # Operands
///
/// - `input`: the lhs, `[rows, depth]`.
/// - `rhs`: the rhs, `[depth, channels]`.
/// - `out`: the output, `[rows + overhang, channels]`, written by the units' blocks.
/// - `bias`: one value for each output channel.
/// - `partitioning`: how the planes and units lay over the output.
/// - `extents`: the extent of each bounded dimension.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn bounded_window_kernel<EA: Numeric, EO: Float>(
    input: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    bias: ComptimeOption<&TileTensor<'static>>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneWindowMatmulMicrokernel,
    #[comptime] bounded: Vec<Dimension>,
    #[comptime] bias_dimensions: Vec<Dimension>,
    extents: Sequence<usize>,
    #[define(EA, EO)] _elements: [ElemType; 2],
) {
    let input = input.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let out = out.tile_mut(&partitioning);
    let bias = bias.map(|bias| bias_tile::<EO>(bias, &partitioning, bias_dimensions));
    for plane in &partitioning {
        plane_bounded_window_microkernel::<EO>(
            &plane,
            &input,
            &rhs,
            &out,
            &bias,
            microkernel,
            bounded.clone(),
            &extents,
        );
    }
}

/// The microkernel on a product whose planes and blocks overhang the output, with a bias,
/// into an output that held other values.
struct BoundedWindowScopeChecker;

impl BoundedWindowScopeChecker {
    /// Whole planes of rows, so the bounded rows end where a plane's box does.
    fn shape_for_plane_width(plane_width: usize) -> OutputShape {
        OutputShape {
            row_count: 3 * BLOCK_ROW_COUNT,
            ..OutputShape::overhanging_plane_width(plane_width)
        }
    }

    fn lhs(shape: OutputShape) -> Vec<f32> {
        lhs_of_cell_count(shape.row_count * DEPTH_CELLS)
    }

    fn rhs(shape: OutputShape) -> Vec<f32> {
        rhs_of_cell_count(DEPTH_CELLS * shape.channel_count)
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
            dimensions: MatmulDimensions { m: B, n: CO, k: CI },
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }
}

impl ScopeChecker for BoundedWindowScopeChecker {
    type Case = ();

    fn launch(&self, client: &Client, _: &()) -> Result<Vec<Written>, Decline> {
        let hw = Hardware::from_client(client);
        let plane_width = plane_width(client);
        let shape = Self::shape_for_plane_width(plane_width);
        let microkernel = UnitRegistersMatmulMicrokernel::best(
            &hw,
            &Self::work_item(),
            &UnitRegistersMatmulMicrokernelSettings {
                rows: NonZeroUsize::new(BLOCK_ROW_COUNT).expect("a row"),
                columns: NonZeroUsize::new(BLOCK_COLUMN_COUNT).expect("a column"),
                depth: NonZeroUsize::MIN,
            },
        )?;
        let levels: Vec<Level> = microkernel
            .block_tiling()
            .units_distributed(CO, BLOCK_COUNT)
            .launch_planes(&[B, CO], PlaneOrder::new(&[], CubeOrder::RowMajor))
            .build();
        let space = Space::new(&[
            (B, shape.row_count + OVERHANG_ROW_COUNT),
            (CO, shape.channel_count),
            (CI, DEPTH_CELLS),
        ]);
        let partitioning = Partitioning::new(space.clone(), levels);
        let launcher = launcher(client, partitioning, &space, plane_width as u32)?;
        let units = launcher.cube_dim().num_elems() as usize;
        let (rows, channels) = (shape.row_count, shape.channel_count);
        let input = tensor(client, &[rows, DEPTH_CELLS], Self::lhs(shape));
        let rhs = tensor(client, &[DEPTH_CELLS, channels], Self::rhs(shape));
        let out = tensor(
            client,
            &[rows + OVERHANG_ROW_COUNT, channels],
            vec![UNTOUCHED; (rows + OVERHANG_ROW_COUNT) * channels],
        );
        let bias = tensor(client, &[channels], bias_of_channel_count(channels));
        let mut extents = SequenceArg::new();
        extents.push(rows);
        extents.push(channels);
        // SAFETY: every operand is a tile bound through the launcher, which masks the
        // accesses a box reaches past its tensor; the kernel indexes no buffer but through
        // those tiles and holds no shared memory.
        unsafe {
            bounded_window_kernel::launch_unchecked(
                launcher.client(),
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(&input, &[B, CI], units),
                bound(&rhs, &[CI, CO], units),
                bound(&out, &[B, CO], units),
                Some(bound(&bias, &[CO], units)).into(),
                launcher.partitioning_arg(),
                PlaneWindowMatmulMicrokernel::from_block(
                    microkernel.software_matmul().split_edge(),
                ),
                vec![B, CO],
                vec![CO],
                extents,
                [F32, F32],
            );
        }
        Ok(written(out))
    }

    fn reference(&self, _: &()) -> Vec<HostData> {
        let client = cubecl::test_device().client();
        let shape = Self::shape_for_plane_width(plane_width(&client));
        let (lhs, rhs) = (Self::lhs(shape), Self::rhs(shape));
        let bias = bias_of_channel_count(shape.channel_count);
        let out = (0..(shape.row_count + OVERHANG_ROW_COUNT) * shape.channel_count)
            .map(|cell| {
                let (row, channel) = (cell / shape.channel_count, cell % shape.channel_count);
                if row >= shape.row_count {
                    return UNTOUCHED;
                }
                let sum: f32 = (0..DEPTH_CELLS)
                    .map(|depth| {
                        lhs[row * DEPTH_CELLS + depth] * rhs[depth * shape.channel_count + channel]
                    })
                    .sum();
                sum + bias[channel]
            })
            .collect();
        vec![HostData::row_major(
            HostDataVec::F32(out),
            shape![shape.row_count + OVERHANG_ROW_COUNT, shape.channel_count],
        )]
    }

    fn tolerance(&self, _: &()) -> f32 {
        1e-4
    }
}

/// Every unit writes its block of the product and the bias joins it, while the rows past the
/// bounded ones, whose plane starts beyond them, keep what they held.
#[test]
fn plane_bounded_window_microkernel_writes_the_product_and_adds_the_bias() {
    BoundedWindowScopeChecker.check([()]);
}
