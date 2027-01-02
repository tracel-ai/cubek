//! The generic row-reduce microkernels (`Plane`, `Cube`, `CubeGroups`) launched alone across
//! 1-input, 2-input with held intermediate and live side output, optional auxiliary weight,
//! optional runtime scalar, and optional global finite `amax`.

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline, Grid, Vectorization};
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
    B, D, R, RowReduceAuxTiles, RowReduceOperand, RowReduceProgram, RowReduceWorkItem,
};
use cubek_microkernel::row_store::{CubeStage, OwnerLines, RowStore};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use super::{Lines, RowBatch};

fn f32_sequence_arg(values: &[f32]) -> SequenceArg<f32> {
    let mut seq = SequenceArg::new();
    for &value in values {
        seq.push(value);
    }
    seq
}

/// Optional auxiliary tile tensors (`aux0..aux3`) passed to row-reduce component-test kernels.
#[derive(CubeLaunch, CubeType)]
struct RowReduceAuxTensorArgs {
    aux0: ComptimeOption<TileTensor<'static>>,
    aux1: ComptimeOption<TileTensor<'static>>,
    aux2: ComptimeOption<TileTensor<'static>>,
    aux3: ComptimeOption<TileTensor<'static>>,
}

#[cube]
impl RowReduceAuxTensorArgs {
    fn tiles(&self, partitioning: &Partitioning) -> RowReduceAuxTiles {
        RowReduceAuxTiles {
            aux0: opt_tile(&self.aux0, partitioning),
            aux1: opt_tile(&self.aux1, partitioning),
            aux2: opt_tile(&self.aux2, partitioning),
            aux3: opt_tile(&self.aux3, partitioning),
        }
    }
}

/// Which generic row-reduce microkernel runs, at its chosen settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReduceSettings {
    Plane {
        plane: PlaneRowReduceMicrokernelSettings,
        planes_per_cube: usize,
    },
    Cube(CubeRowReduceMicrokernelSettings),
    CubeGroups {
        group: CubeGroupsRowReduceMicrokernelSettings,
        group_count: usize,
    },
}

/// The resolved generic row-reduce microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReduceMicrokernel {
    Plane {
        microkernel: PlaneRowReduceMicrokernel,
        planes_per_cube: usize,
    },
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
        Self::new_mixed(
            hw, program, element, element, batch, settings, planned, bound,
        )
    }

    /// Prepares the row-reduce microkernel for `program` reading `element` and writing
    /// `out_element` over `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_mixed(
        hw: &Hardware,
        program: RowReduceProgram,
        element: ElemType,
        out_element: ElemType,
        batch: RowBatch,
        settings: &RowReduceSettings,
        planned: Lines,
        bound: Lines,
    ) -> Result<Self, Decline> {
        let RowBatch { rows, dim } = batch;
        let shared_ceiling = hw
            .vector_ceiling(element)
            .min(hw.vector_ceiling(out_element));
        let ceiling = |_| shared_ceiling;
        let mut vectorization = Vectorization::new();
        for requirement in RowReduceOperand::along_run(dim, program) {
            vectorization.require(requirement);
        }
        let item = RowReduceWorkItem {
            program,
            element,
            out_element,
            dim_count: dim,
            store: RowStore::Plain,
            lane_count: planned.width(RowReduceOperand::Input, &vectorization, ceiling),
        };
        let microkernel = match settings {
            RowReduceSettings::Plane {
                plane,
                planes_per_cube,
            } => RowReduceMicrokernel::Plane {
                microkernel: PlaneRowReduceMicrokernel::best(hw, &item, plane)?,
                planes_per_cube: *planes_per_cube,
            },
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
            RowReduceMicrokernel::Plane { microkernel, .. } => {
                microkernel.vectorize(&(), &mut vectorization)
            }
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

    /// Launches the selected row-reduce microkernel with optional `input1`, `aux` (`aux0..aux3`),
    /// `side_out`, `amax`, and runtime `scalars`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        client: &Client,
        input: TensorArg,
        input1: Option<TensorArg>,
        aux: [Option<TensorArg>; 4],
        out: TensorArg,
        side_out: Option<TensorArg>,
        amax: Option<BufferArg>,
        scalars: &[f32],
    ) -> Result<(), Decline> {
        let (store, dim) = (self.item.store, self.item.dim_count);
        let space = Space::new(&[(B, 1), (R, self.rows), (D, dim)]);
        let (levels, plane_width) = match self.microkernel {
            RowReduceMicrokernel::Plane {
                microkernel,
                planes_per_cube,
            } => (
                Levels::leaf(&[(R, 1), (D, dim)]).launch_planes(
                    &[R, B],
                    PlaneOrder::new(&[(R, planes_per_cube)], CubeOrder::RowMajor),
                ),
                microkernel.lane_count(),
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
        let row_spec = match partitioning.overhangs(R) {
            true => TileSpec::direct(&[B, R, D]).boundary(BoundaryPolicy::Every(Boundary::Zero)),
            false => TileSpec::direct(&[B, R, D]),
        };
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(plane_width as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let (element, out_element, width) = (self.item.element, self.item.out_element, self.width);
        let input = TileTensorLaunch::new(input, element, width, row_spec.clone());
        let input1 = match input1 {
            Some(arg) => ComptimeOptionArgs::Some(TileTensorLaunch::new(
                arg,
                element,
                width,
                row_spec.clone(),
            )),
            None => ComptimeOptionArgs::None,
        };
        let [aux0, aux1, aux2, aux3] = aux.map(|opt| match opt {
            Some(arg) => ComptimeOptionArgs::Some(TileTensorLaunch::new(
                arg,
                element,
                width,
                TileSpec::direct(&[D]),
            )),
            None => ComptimeOptionArgs::None,
        });
        let aux_args = RowReduceAuxTensorArgsLaunch::new(aux0, aux1, aux2, aux3);
        let out = TileTensorLaunch::new(out, out_element, width, row_spec.clone());
        let side_out = match side_out {
            Some(arg) => {
                ComptimeOptionArgs::Some(TileTensorLaunch::new(arg, element, width, row_spec))
            }
            None => ComptimeOptionArgs::None,
        };
        let amax = match amax {
            Some(arg) => ComptimeOptionArgs::Some(arg),
            None => ComptimeOptionArgs::None,
        };
        let scalars = f32_sequence_arg(scalars);
        // SAFETY: every operand is bound through the launcher at the problem's own extents.
        unsafe {
            match self.microkernel {
                RowReduceMicrokernel::Plane { microkernel, .. } => {
                    plane_row_reduce_kernel::launch_unchecked(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        input,
                        input1,
                        aux_args,
                        out,
                        side_out,
                        amax,
                        scalars,
                        launcher.partitioning_arg(),
                        microkernel,
                        [element, out_element],
                    )
                }
                RowReduceMicrokernel::Cube(mk) => cube_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    input1,
                    aux_args,
                    out,
                    side_out,
                    amax,
                    scalars,
                    launcher.partitioning_arg(),
                    mk,
                    [element, out_element],
                ),
                RowReduceMicrokernel::CubeGroups {
                    microkernel,
                    group_count,
                } => cube_groups_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    input1,
                    aux_args,
                    out,
                    side_out,
                    amax,
                    scalars,
                    launcher.partitioning_arg(),
                    microkernel,
                    group_count,
                    [element, out_element],
                ),
            }
        }
        Ok(())
    }
}

/// Component-test launch kernel for [`PlaneRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `input1`: optional secondary prologue rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tiles (`aux0..aux3`).
/// - `out`: primary output rows `[1, rows, dim]`.
/// - `side_out`: optional side output rows `[1, rows, dim]`.
/// - `amax`: optional 1-word `Atomic<u32>` holding finite `amax` bit pattern.
/// - `scalars`: runtime `f32` scalar sequence.
/// - `partitioning`: launch planes and rows.
#[cube(launch_unchecked)]
fn plane_row_reduce_kernel<EI: Float, EO: Float>(
    input: &TileTensor<'_>,
    input1: &ComptimeOption<TileTensor<'_>>,
    aux: &RowReduceAuxTensorArgs,
    out: &mut TileTensor<'_>,
    side_out: &mut ComptimeOption<TileTensor<'static>>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalars: Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneRowReduceMicrokernel,
    #[define(EI, EO)] _elements: [ElemType; 2],
) {
    let x = input.tile(&partitioning);
    let x1 = opt_tile(input1, &partitioning);
    let aux_tiles = aux.tiles(&partitioning);
    let o = out.tile_mut(&partitioning);
    let side = opt_tile_mut(side_out, &partitioning);
    let dim_count = comptime!(x.space().extent(D));
    for plane in &partitioning {
        let mut row_out = OwnerLines::from_window(o.at(&plane));
        let x1_plane = opt_at(&x1, &plane);
        let aux_plane = aux_tiles.window(&plane);
        let side_plane = opt_at(&side, &plane);
        microkernel.runtime().row_reduce::<EI, EO>(
            &x.at(&plane),
            &x1_plane,
            &aux_plane,
            &mut row_out,
            &side_plane,
            amax,
            &scalars,
            dim_count,
        );
    }
}

/// Component-test launch kernel for [`CubeRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `input1`: optional secondary prologue rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tiles (`aux0..aux3`).
/// - `out`: primary output rows `[1, rows, dim]`.
/// - `side_out`: optional side output rows `[1, rows, dim]`.
/// - `amax`: optional 1-word `Atomic<u32>` holding finite `amax` bit pattern.
/// - `scalars`: runtime `f32` scalar sequence.
/// - `partitioning`: launch cubes and plane runs.
#[cube(launch_unchecked)]
fn cube_row_reduce_kernel<EI: Float, EO: Float>(
    input: &TileTensor<'_>,
    input1: &ComptimeOption<TileTensor<'_>>,
    aux: &RowReduceAuxTensorArgs,
    out: &mut TileTensor<'_>,
    side_out: &mut ComptimeOption<TileTensor<'static>>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalars: Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRowReduceMicrokernel,
    #[define(EI, EO)] _elements: [ElemType; 2],
) {
    let x = input.tile(&partitioning);
    let x1 = opt_tile(input1, &partitioning);
    let aux_tiles = aux.tiles(&partitioning);
    let o = out.tile_mut(&partitioning);
    let side = opt_tile_mut(side_out, &partitioning);
    for cube in &partitioning {
        let x1_cube = opt_at(&x1, &cube);
        let aux_cube = aux_tiles.window(&cube);
        let side_cube = opt_at(&side, &cube);
        microkernel.runtime().row_reduce::<EI, EO>(
            &cube,
            &x.at(&cube),
            &x1_cube,
            &aux_cube,
            &o.at(&cube),
            &side_cube,
            amax,
            &scalars,
            CubeStage::Direct,
        );
    }
}

/// Component-test launch kernel for [`CubeGroupsRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `input1`: optional secondary prologue rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tiles (`aux0..aux3`).
/// - `out`: primary output rows `[1, rows, dim]`.
/// - `side_out`: optional side output rows `[1, rows, dim]`.
/// - `amax`: optional 1-word `Atomic<u32>` holding finite `amax` bit pattern.
/// - `scalars`: runtime `f32` scalar sequence.
/// - `partitioning`: launch cubes and unit groups.
#[cube(launch_unchecked)]
fn cube_groups_row_reduce_kernel<EI: Float, EO: Float>(
    input: &TileTensor<'_>,
    input1: &ComptimeOption<TileTensor<'_>>,
    aux: &RowReduceAuxTensorArgs,
    out: &mut TileTensor<'_>,
    side_out: &mut ComptimeOption<TileTensor<'static>>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalars: Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeGroupsRowReduceMicrokernel,
    #[comptime] group_count: usize,
    #[define(EI, EO)] _elements: [ElemType; 2],
) {
    let x = input.tile(&partitioning);
    let x1 = opt_tile(input1, &partitioning);
    let aux_tiles = aux.tiles(&partitioning);
    let o = out.tile_mut(&partitioning);
    let side = opt_tile_mut(side_out, &partitioning);
    for cube in &partitioning {
        let x1_cube = opt_at(&x1, &cube);
        let aux_cube = aux_tiles.window(&cube);
        let side_cube = opt_at(&side, &cube);
        microkernel.runtime().row_reduce::<EI, EO>(
            &cube,
            &x.at(&cube),
            &x1_cube,
            &aux_cube,
            &o.at(&cube),
            &side_cube,
            amax,
            &scalars,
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
fn opt_tile_mut(
    tensor: &mut ComptimeOption<TileTensor<'static>>,
    partitioning: &Partitioning,
) -> ComptimeOption<cubecl::tile::Tile> {
    #[comptime]
    match tensor {
        ComptimeOption::Some(t) => ComptimeOption::new_Some(t.tile_mut(partitioning)),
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
