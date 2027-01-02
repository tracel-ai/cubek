//! The generic cube map microkernel launched alone on its work item: 1-input restricted SwiGLU
//! rows `[rows, 2, dim]` and 2-input scaled pointwise rows `[rows, dim]`.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid, Vectorization};
use cubecl::tile::{
    Dimension, Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::map::cube::{CubeMapMicrokernel, CubeMapMicrokernelSettings};
use cubek_microkernel::map::{MapInputTiles, MapProgram, MapTileOperand, MapWorkItem};
use cubek_microkernel::row_store::{CubeStage, ROWS, RowStore, WIDTH};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::batch_dimension;
use cubek_std::microkernel::Microkernel;

use crate::launch::{Lines, RowBatch};

pub const R: Dimension = ROWS;
pub const H: Dimension = batch_dimension(0);
pub const D: Dimension = WIDTH;

fn f32_sequence_arg(values: &[f32]) -> SequenceArg<f32> {
    let mut seq = SequenceArg::new();
    for &value in values {
        seq.push(value);
    }
    seq
}

/// A cube map microkernel ready to launch over `rows` rows, its operands bound at `width`.
#[derive(Debug, Clone, Copy)]
pub struct MapLaunch {
    pub microkernel: CubeMapMicrokernel,
    pub item: MapWorkItem,
    pub out_element: ElemType,
    pub rows: usize,
    pub width: usize,
}

impl MapLaunch {
    /// Selects the cube map microkernel for `program` reading `element` and writing `out_element`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_mixed(
        hw: &Hardware,
        program: MapProgram,
        element: ElemType,
        out_element: ElemType,
        batch: RowBatch,
        settings: &CubeMapMicrokernelSettings,
        planned: Lines,
        bound: Lines,
    ) -> Result<Self, Decline> {
        let RowBatch { rows, dim } = batch;
        let shared_ceiling = hw
            .vector_ceiling(element)
            .min(hw.vector_ceiling(out_element));
        let ceiling = |_| shared_ceiling;
        let mut vectorization = Vectorization::new();
        for requirement in MapTileOperand::along_run(program.distinct_operand_count(), dim) {
            vectorization.require(requirement);
        }
        let item = MapWorkItem {
            program,
            element,
            dim_count: dim,
            store: RowStore::Plain,
            lane_count: planned.width(MapTileOperand::Out, &vectorization, ceiling),
        };
        let microkernel = CubeMapMicrokernel::best(hw, &item, settings)?;
        microkernel.vectorize(&(), &mut vectorization);
        let width = bound.width(MapTileOperand::Out, &vectorization, ceiling);
        Ok(Self {
            microkernel,
            item,
            out_element,
            rows,
            width,
        })
    }

    /// Launches a 1-input restricted program over `[rows, 2, dim]` -> `[rows, dim]`.
    pub fn launch_restricted(
        &self,
        client: &Client,
        input: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let store = self.item.store;
        let space = Space::new(
            &[
                store.rows_dimensions(self.rows),
                vec![(H, 2)],
                store.width_dimensions(self.item.dim_count),
            ]
            .concat(),
        );
        let run_box = [
            vec![(R, 1), (H, 2)],
            store.width_dimensions(self.microkernel.run_element_count()),
        ]
        .concat();
        let partitioning = Partitioning::new(
            space.clone(),
            Levels::leaf(&run_box)
                .planes(&[(R, 1)])
                .cubes(&[R, store.cut()])
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.microkernel.unit_count() as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let (element, out_element, width) = (self.item.element, self.out_element, self.width);
        // SAFETY: both operands are bound through the launcher at the problem's own extents.
        unsafe {
            cube_map_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                ComptimeOptionArgs::Some(TileTensorLaunch::new(
                    input,
                    element,
                    width,
                    TileSpec::direct(&[R, H, D]),
                )),
                ComptimeOptionArgs::None,
                TileTensorLaunch::new(out, out_element, width, TileSpec::direct(&[R, D])),
                f32_sequence_arg(&[]),
                launcher.partitioning_arg(),
                self.microkernel,
                [element, out_element],
            );
        }
        Ok(())
    }

    /// Launches a 2-input program with runtime `scalars` over `[rows, dim]` -> `[rows, dim]`.
    pub fn launch_binary_scalars(
        &self,
        client: &Client,
        in0: TensorArg,
        in1: TensorArg,
        out: TensorArg,
        scalars: &[f32],
    ) -> Result<(), Decline> {
        let store = self.item.store;
        let space = Space::new(
            &[
                store.rows_dimensions(self.rows),
                store.width_dimensions(self.item.dim_count),
            ]
            .concat(),
        );
        let run_box = [
            vec![(R, 1)],
            store.width_dimensions(self.microkernel.run_element_count()),
        ]
        .concat();
        let partitioning = Partitioning::new(
            space.clone(),
            Levels::leaf(&run_box)
                .planes(&[(R, 1)])
                .cubes(&[R, store.cut()])
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.microkernel.unit_count() as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let (element, out_element, width) = (self.item.element, self.out_element, self.width);
        // SAFETY: all operands are bound through the launcher at the problem's own extents.
        unsafe {
            cube_map_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                ComptimeOptionArgs::Some(TileTensorLaunch::new(
                    in0,
                    element,
                    width,
                    TileSpec::direct(&[R, D]),
                )),
                ComptimeOptionArgs::Some(TileTensorLaunch::new(
                    in1,
                    element,
                    width,
                    TileSpec::direct(&[R, D]),
                )),
                TileTensorLaunch::new(out, out_element, width, TileSpec::direct(&[R, D])),
                f32_sequence_arg(scalars),
                launcher.partitioning_arg(),
                self.microkernel,
                [element, out_element],
            );
        }
        Ok(())
    }
}

/// Component-test launch kernel for [`CubeMapMicrokernel`].
///
/// - `in0`: optional primary input tile tensor.
/// - `in1`: optional secondary input tile tensor.
/// - `out`: output tile tensor.
/// - `scalars`: runtime `f32` scalar sequence.
/// - `partitioning`: cube and group partitioning.
#[cube(launch_unchecked)]
fn cube_map_kernel<EI: Float, EO: Float>(
    in0: &ComptimeOption<TileTensor<'_>>,
    in1: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    scalars: Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeMapMicrokernel,
    #[define(EI, EO)] _elements: [ElemType; 2],
) {
    let inputs = MapInputTiles {
        in0: opt_tile(in0, &partitioning),
        in1: opt_tile(in1, &partitioning),
        in2: ComptimeOption::new_None(),
        in3: ComptimeOption::new_None(),
        in4: ComptimeOption::new_None(),
        in5: ComptimeOption::new_None(),
    };
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let cube_inputs = inputs.window(&cube);
        microkernel.runtime().map::<EI, EO>(
            &cube,
            &cube_inputs,
            &o.at(&cube),
            &scalars,
            CubeStage::Direct,
        );
    }
}

#[cube]
fn opt_tile(
    tensor: &ComptimeOption<TileTensor<'_>>,
    partitioning: &Partitioning,
) -> ComptimeOption<cubecl::tile::Tile> {
    #[comptime]
    match tensor {
        ComptimeOption::Some(t) => ComptimeOption::new_Some(t.tile(partitioning)),
        ComptimeOption::None => ComptimeOption::new_None(),
    }
}
