use crate::reduce::cube::CubeStridedReduceMicrokernel;
use crate::reduce::testing::{
    ComponentLaunch, LaunchedRows, LineDirection, MicrokernelLauncher, cube_lanes,
};
use crate::reduce::write::UnitRegionWriteMicrokernel;
use crate::reduce::{BATCH, REDUCED, ReduceCarrierFamily, ReduceWorkItem, SLOTS};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Levels, Partitioning, Space, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_std::Hardware;

/// The parts the host lays a row in, which an overhanging cube reads as one window.
const PARTS: Dimension = Dimension(3);

/// A cube reads its rows into a carrier, whose line its first unit writes.
#[derive(Debug, Clone, Copy)]
pub struct CubeStridedMicrokernelLauncher {
    planes: usize,
}

impl CubeStridedMicrokernelLauncher {
    pub const fn new(planes: usize) -> Self {
        Self { planes }
    }
}

impl MicrokernelLauncher for CubeStridedMicrokernelLauncher {
    fn levels(&self, _hw: &Hardware, rows: &LaunchedRows) -> Levels {
        rows.whole_rows().cubes(&[BATCH])
    }

    fn plane_width(&self, hw: &Hardware, item: &ReduceWorkItem) -> Result<usize, Decline> {
        cube_lanes(hw, item, self.planes)
    }

    fn launch_plane_width(&self, _hw: &Hardware, rows: &LaunchedRows) -> usize {
        rows.plane_lane_count * self.planes
    }

    fn launch_into<F: ReduceCarrierFamily>(&self, launch: ComponentLaunch<'_>) {
        let elements = launch.elements();
        launch_component!(
            launch,
            cube_strided_reduce_kernel::<F>,
            sizes: [launch.rows.cells()],
            [launch.rows.value_count, launch.rows.item],
            CubeStridedReduceMicrokernel::new(launch.rows.item, launch.rows.plane_lane_count, self.planes),
            elements,
        );
    }
}

/// A cube reads its row laid in parts as one window, which runs past the row's end where the
/// last part does, the host filling it with the identity; its first unit writes the carrier.
#[derive(Debug, Clone, Copy)]
pub struct CubeStridedOverhangMicrokernelLauncher {
    planes: usize,
    parts: usize,
}

impl CubeStridedOverhangMicrokernelLauncher {
    pub const fn new(planes: usize, parts: usize) -> Self {
        Self { planes, parts }
    }

    /// Values of a part of a row.
    fn part_len(&self, rows: &LaunchedRows) -> usize {
        rows.value_count.div_ceil(self.parts)
    }
}

impl MicrokernelLauncher for CubeStridedOverhangMicrokernelLauncher {
    fn parts(&self) -> usize {
        self.parts
    }

    fn space(&self, rows: &LaunchedRows) -> Space {
        Space::new(&[
            (BATCH, rows.row_count),
            (REDUCED, self.part_len(rows)),
            (SLOTS, rows.cells()),
            (PARTS, self.parts),
        ])
    }

    fn bound_input(&self, input: TensorArg, rows: &LaunchedRows) -> TileTensorLaunch {
        match rows.direction() {
            LineDirection::Along => rows.bound_input(input, &[BATCH, PARTS, REDUCED]),
            LineDirection::Across => rows.bound_input(input, &[PARTS, REDUCED, BATCH]),
        }
    }

    fn levels(&self, _hw: &Hardware, rows: &LaunchedRows) -> Levels {
        Levels::leaf(&[
            (BATCH, rows.owned()),
            (REDUCED, self.part_len(rows)),
            (SLOTS, rows.cells()),
            (PARTS, self.parts),
        ])
        .cubes(&[BATCH])
    }

    fn plane_width(&self, hw: &Hardware, item: &ReduceWorkItem) -> Result<usize, Decline> {
        cube_lanes(hw, item, self.planes)
    }

    fn launch_plane_width(&self, _hw: &Hardware, rows: &LaunchedRows) -> usize {
        rows.plane_lane_count * self.planes
    }

    fn launch_into<F: ReduceCarrierFamily>(&self, launch: ComponentLaunch<'_>) {
        let elements = launch.elements();
        launch_component!(
            launch,
            cube_strided_reduce_kernel::<F>,
            sizes: [launch.rows.cells()],
            [launch.rows.value_count, launch.rows.item],
            CubeStridedReduceMicrokernel::new(launch.rows.item, launch.rows.plane_lane_count, self.planes),
            elements,
        );
    }
}

/// Every cube's row, `values` long, read by the cube into its carrier, which the region's write
/// writes.
///
/// Its operands' leaves:
/// - `input`: the cube strided's rows, laid along or across the reduced dimension, the identity
///   past each row's end.
/// - `out`: the cube strided's cells, one a row (`k` for a top-k).
/// - `values`: one scalar, the values a row holds.
#[cube(launch_unchecked)]
fn cube_strided_reduce_kernel<
    In: Numeric,
    Acc: Numeric,
    Out: Numeric,
    N: Size,
    K: Size,
    F: ReduceCarrierFamily,
>(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    values: usize,
    #[comptime] item: ReduceWorkItem,
    #[comptime] microkernel: CubeStridedReduceMicrokernel,
    #[define(In, Acc, Out)] _elements: [ElemType; 3],
) {
    let x = input.tile(&partitioning);
    let o = out.tile_mut(&partitioning);

    for cube in &partitioning {
        let first_line = 0usize;
        let window = x.at(&cube);
        let read = microkernel
            .runtime()
            .reduce::<In, Acc, N, F::Carrier<Acc, N, K>>(&window, first_line, values);
        comptime!(UnitRegionWriteMicrokernel::from_item(item))
            .runtime()
            .write::<Out, Out, Acc, N, F::Carrier<Acc, N, K>>(
                &cube,
                read.carrier,
                &o,
                &ComptimeOption::new_None(),
                read.value_count,
                UNIT_POS == 0,
            );
    }
}
