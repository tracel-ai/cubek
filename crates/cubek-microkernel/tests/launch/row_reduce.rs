//! The generic row-reduce microkernels (`Plane`, `Cube`, `CubeGroups`) launched alone on both
//! auxiliary+scalar programs (RMS norm) and aux-free/scalar-free programs (max centering).

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings,
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::plane::{
    PlaneRowReduceMicrokernel, PlaneRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::{
    B, D, R, RowReduceOperand, RowReduceProgram, RowReduceWorkItem,
};
use cubek_microkernel::row_store::{CubeStage, OwnerLines, RowStore};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use super::{Lines, RowBatch};

/// Which generic row-reduce microkernel runs, at its chosen settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReduceSettings {
    Plane(PlaneRowReduceMicrokernelSettings),
    Cube(CubeRowReduceMicrokernelSettings),
    CubeGroups {
        group: CubeGroupsRowReduceMicrokernelSettings,
        group_count: usize,
    },
}

/// The resolved generic row-reduce microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReduceMicrokernel {
    Plane(PlaneRowReduceMicrokernel),
    Cube(CubeRowReduceMicrokernel),
    CubeGroups {
        microkernel: CubeGroupsRowReduceMicrokernel,
        group_count: usize,
    },
}

/// A generic row-reduce microkernel ready to launch over `rows` rows.
#[derive(Debug, Clone, Copy)]
pub struct RowReduceLaunch {
    pub microkernel: RowReduceMicrokernel,
    pub item: RowReduceWorkItem,
    pub rows: usize,
    pub width: usize,
}

impl RowReduceLaunch {
    /// Prepares the row-reduce microkernel for `program` over `batch`.
    pub fn new(
        hw: &Hardware,
        program: RowReduceProgram,
        element: ElemType,
        batch: RowBatch,
        settings: &RowReduceSettings,
        planned: Lines,
        bound: Lines,
    ) -> Result<Self, Decline> {
        let RowBatch { rows, dim } = batch;
        let ceiling = |_| hw.vector_ceiling(element);
        let mut vectorization = Vectorization::new();
        for requirement in RowReduceOperand::along_run(dim, program.has_aux_input) {
            vectorization.require(requirement);
        }
        let item = RowReduceWorkItem {
            program,
            element,
            dim_count: dim,
            store: RowStore::Plain,
            lane_count: planned.width(RowReduceOperand::Input, &vectorization, ceiling),
        };
        let microkernel = match settings {
            RowReduceSettings::Plane(s) => {
                RowReduceMicrokernel::Plane(PlaneRowReduceMicrokernel::best(hw, &item, s)?)
            }
            RowReduceSettings::Cube(s) => {
                RowReduceMicrokernel::Cube(CubeRowReduceMicrokernel::best(hw, &item, s)?)
            }
            RowReduceSettings::CubeGroups { group, group_count } => {
                RowReduceMicrokernel::CubeGroups {
                    microkernel: CubeGroupsRowReduceMicrokernel::best(hw, &item, group)?,
                    group_count: *group_count,
                }
            }
        };
        match microkernel {
            RowReduceMicrokernel::Plane(mk) => mk.vectorize(&(), &mut vectorization),
            RowReduceMicrokernel::Cube(mk) => mk.vectorize(&(), &mut vectorization),
            RowReduceMicrokernel::CubeGroups { microkernel, .. } => {
                microkernel.vectorize(&(), &mut vectorization)
            }
        }
        let width = bound.width(RowReduceOperand::Input, &vectorization, ceiling);
        Ok(Self {
            microkernel,
            item,
            rows,
            width,
        })
    }

    /// Launches the selected row-reduce microkernel with optional `aux` tile and `scalar0`.
    pub fn launch(
        &self,
        client: &Client,
        input: TensorArg,
        aux: Option<TensorArg>,
        out: TensorArg,
        scalar0: Option<f32>,
    ) -> Result<(), Decline> {
        let (store, dim) = (self.item.store, self.item.dim_count);
        let space = Space::new(&[(B, 1), (R, self.rows), (D, dim)]);
        let (levels, plane_width) = match self.microkernel {
            RowReduceMicrokernel::Plane(mk) => (
                Levels::leaf(&[(R, 1), (D, dim)])
                    .launch_planes(&[R, B], PlaneOrder::new(&[(R, 1)], CubeOrder::RowMajor)),
                mk.lane_count(),
            ),
            RowReduceMicrokernel::Cube(mk) => (
                Levels::leaf(&[(R, 1), (D, mk.run_element_count())])
                    .planes(&[(store.cut(), mk.plane_count())])
                    .cubes(&[R])
                    .batches(&[B]),
                mk.lane_count(),
            ),
            RowReduceMicrokernel::CubeGroups {
                microkernel,
                group_count,
            } => (
                Levels::leaf(&[(R, 1), (D, dim)])
                    .planes(&[(R, group_count)])
                    .cubes(&[R])
                    .batches(&[B]),
                microkernel.unit_count(),
            ),
        };
        let partitioning = Partitioning::new(space.clone(), levels.build());
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(plane_width as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let (element, width) = (self.item.element, self.width);
        let input = TileTensorLaunch::new(input, element, width, TileSpec::direct(&[B, R, D]));
        let aux = match aux {
            Some(arg) => ComptimeOptionArgs::Some(TileTensorLaunch::new(
                arg,
                element,
                width,
                TileSpec::direct(&[D]),
            )),
            None => ComptimeOptionArgs::None,
        };
        let out = TileTensorLaunch::new(out, element, width, TileSpec::direct(&[B, R, D]));
        let scalar0 = match scalar0 {
            Some(v) => ComptimeOptionArgs::Some(v),
            None => ComptimeOptionArgs::None,
        };
        // SAFETY: every operand is bound through the launcher at the problem's own extents.
        unsafe {
            match self.microkernel {
                RowReduceMicrokernel::Plane(mk) => plane_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    aux,
                    out,
                    scalar0,
                    launcher.partitioning_arg(),
                    mk,
                    element,
                ),
                RowReduceMicrokernel::Cube(mk) => cube_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    aux,
                    out,
                    scalar0,
                    launcher.partitioning_arg(),
                    mk,
                    element,
                ),
                RowReduceMicrokernel::CubeGroups {
                    microkernel,
                    group_count,
                } => cube_groups_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    aux,
                    out,
                    scalar0,
                    launcher.partitioning_arg(),
                    microkernel,
                    group_count,
                    element,
                ),
            }
        }
        Ok(())
    }
}

/// Component-test launch kernel for [`PlaneRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tile.
/// - `out`: output rows `[1, rows, dim]`.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `partitioning`: launch planes and rows.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn plane_row_reduce_kernel<E: Float>(
    input: &TileTensor<'_>,
    aux: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    scalar0: ComptimeOption<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneRowReduceMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = opt_tile(aux, &partitioning);
    let o = out.tile_mut(&partitioning);
    let dim_count = comptime!(x.space().extent(D));
    for plane in &partitioning {
        let mut row_out = OwnerLines::from_window(o.at(&plane));
        let w_plane = opt_at(&w, &plane);
        microkernel.runtime().row_reduce::<E>(
            &x.at(&plane),
            &w_plane,
            &mut row_out,
            scalar0,
            dim_count,
        );
    }
}

/// Component-test launch kernel for [`CubeRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tile.
/// - `out`: output rows `[1, rows, dim]`.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `partitioning`: launch cubes and plane runs.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn cube_row_reduce_kernel<E: Float>(
    input: &TileTensor<'_>,
    aux: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    scalar0: ComptimeOption<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRowReduceMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = opt_tile(aux, &partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let w_cube = opt_at(&w, &cube);
        microkernel.runtime().row_reduce::<E>(
            &cube,
            &x.at(&cube),
            &w_cube,
            &o.at(&cube),
            scalar0,
            CubeStage::Direct,
        );
    }
}

/// Component-test launch kernel for [`CubeGroupsRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tile.
/// - `out`: output rows `[1, rows, dim]`.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `partitioning`: launch cubes and unit groups.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn cube_groups_row_reduce_kernel<E: Float>(
    input: &TileTensor<'_>,
    aux: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    scalar0: ComptimeOption<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeGroupsRowReduceMicrokernel,
    #[comptime] group_count: usize,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = opt_tile(aux, &partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let w_cube = opt_at(&w, &cube);
        microkernel.runtime().row_reduce::<E>(
            &cube,
            &x.at(&cube),
            &w_cube,
            &o.at(&cube),
            scalar0,
            group_count,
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

#[cube]
fn opt_at(
    tile: &ComptimeOption<cubecl::tile::Tile>,
    region: &cubecl::tile::Region,
) -> ComptimeOption<cubecl::tile::Tile> {
    #[comptime]
    match tile {
        ComptimeOption::Some(t) => ComptimeOption::new_Some(t.at(region)),
        ComptimeOption::None => ComptimeOption::new_None(),
    }
}
