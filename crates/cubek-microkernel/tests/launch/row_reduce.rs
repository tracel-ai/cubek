//! The generic row-reduce microkernels (`Plane`, `Cube`, `CubeGroups`) launched alone on both
//! auxiliary+scalar programs (RMS norm) and aux-free/scalar-free programs (max centering).

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::tile::launch::{Decline, Grid, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Launcher, Levels, Partitioning, Space, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings,
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::plane::{
    PlaneRowReduceMicrokernel, PlaneRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::{
    B, D, R, RowAmax, RowReduceOperand, RowReduceProgram, RowReduceWorkItem,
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

    /// Launches the selected row-reduce microkernel with optional `addend` rows, `aux` tile,
    /// `sum` rows, `scalar0` and, where the program records an amax, the `word` it raises.
    #[allow(
        clippy::too_many_arguments,
        reason = "each operand is its own argument"
    )]
    pub fn launch(
        &self,
        client: &Client,
        input: TensorBinding,
        addend: Option<TensorBinding>,
        aux: Option<TensorBinding>,
        out: TensorBinding,
        sum: Option<TensorBinding>,
        scalar0: Option<f32>,
        word: Option<Handle>,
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
        let bound = |binding: TensorBinding, dimensions: &'static [Dimension]| {
            launcher
                .arg(binding, element)
                .dimensions(dimensions)
                .vectorize(width)
                .build()
                .map(|bound| bound.arg())
        };
        let rows_operand = |binding: TensorBinding| bound(binding, &[B, R, D]);
        let input = rows_operand(input)?;
        let addend = addend.map(rows_operand).transpose()?.into();
        let sum = sum.map(rows_operand).transpose()?.into();
        let aux = aux.map(|aux| bound(aux, &[D])).transpose()?.into();
        let out = rows_operand(out)?;
        let scalar0 = match scalar0 {
            Some(v) => ComptimeOptionArgs::Some(v),
            None => ComptimeOptionArgs::None,
        };
        let writes_amax = self.item.program.writes_amax;
        let word = word.unwrap_or_else(|| client.empty(size_of::<u32>()));
        // SAFETY: every operand is bound through the launcher at the problem's own extents, which
        // masks the rows a group past the last one reaches, and `word` holds a `u32`.
        unsafe {
            let word = BufferArg::from_raw_parts(word, 1);
            match self.microkernel {
                RowReduceMicrokernel::Plane(mk) => plane_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    addend,
                    aux,
                    out,
                    sum,
                    scalar0,
                    word,
                    launcher.partitioning_arg(),
                    mk,
                    writes_amax,
                    element,
                ),
                RowReduceMicrokernel::Cube(mk) => cube_row_reduce_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    addend,
                    aux,
                    out,
                    sum,
                    scalar0,
                    word,
                    launcher.partitioning_arg(),
                    mk,
                    writes_amax,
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
                    addend,
                    aux,
                    out,
                    sum,
                    scalar0,
                    word,
                    launcher.partitioning_arg(),
                    microkernel,
                    group_count,
                    writes_amax,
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
/// - `addend`: optional second rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tile.
/// - `out`: output rows `[1, rows, dim]`.
/// - `sum`: optional held rows `[1, rows, dim]`.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `word`: the `u32` raised to the amax, where `writes_amax`.
/// - `partitioning`: launch planes and rows.
#[cube(launch_unchecked)]
fn plane_row_reduce_kernel<E: Float>(
    input: &TileTensor<'_>,
    addend: &ComptimeOption<TileTensor<'_>>,
    aux: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    sum: &mut ComptimeOption<TileTensor<'_>>,
    scalar0: ComptimeOption<f32>,
    word: &[Atomic<u32>],
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneRowReduceMicrokernel,
    #[comptime] writes_amax: bool,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = opt_tile(aux, &partitioning);
    let addend = opt_tile(addend, &partitioning);
    let o = out.tile_mut(&partitioning);
    let s = opt_tile_mut(sum, &partitioning);
    let dim_count = comptime!(x.space().extent(D));
    let mut amax = RowAmax::new(writes_amax);
    for plane in &partitioning {
        let mut row_out = OwnerLines::from_window(o.at(&plane));
        let w_plane = opt_at(&w, &plane);
        microkernel.runtime().row_reduce::<E>(
            &x.at(&plane),
            &opt_at(&addend, &plane),
            &w_plane,
            &mut row_out,
            &opt_at(&s, &plane),
            &mut amax,
            scalar0,
            dim_count,
        );
    }
    if writes_amax {
        microkernel.runtime().raise_amax(&amax, word);
    }
}

/// Component-test launch kernel for [`CubeRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `addend`: optional second rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tile.
/// - `out`: output rows `[1, rows, dim]`.
/// - `sum`: optional held rows `[1, rows, dim]`.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `word`: the `u32` raised to the amax, where `writes_amax`.
/// - `partitioning`: launch cubes and plane runs.
#[cube(launch_unchecked)]
fn cube_row_reduce_kernel<E: Float>(
    input: &TileTensor<'_>,
    addend: &ComptimeOption<TileTensor<'_>>,
    aux: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    sum: &mut ComptimeOption<TileTensor<'_>>,
    scalar0: ComptimeOption<f32>,
    word: &[Atomic<u32>],
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRowReduceMicrokernel,
    #[comptime] writes_amax: bool,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = opt_tile(aux, &partitioning);
    let addend = opt_tile(addend, &partitioning);
    let o = out.tile_mut(&partitioning);
    let s = opt_tile_mut(sum, &partitioning);
    let mut amax = RowAmax::new(writes_amax);
    for cube in &partitioning {
        let w_cube = opt_at(&w, &cube);
        microkernel.runtime().row_reduce::<E>(
            &cube,
            &x.at(&cube),
            &opt_at(&addend, &cube),
            &w_cube,
            &o.at(&cube),
            &opt_at(&s, &cube),
            &mut amax,
            scalar0,
            CubeStage::Direct,
        );
    }
    if writes_amax {
        microkernel.runtime().raise_amax(&amax, word);
    }
}

/// Component-test launch kernel for [`CubeGroupsRowReduceMicrokernel`].
///
/// - `input`: primary rows `[1, rows, dim]`.
/// - `addend`: optional second rows `[1, rows, dim]`.
/// - `aux`: optional auxiliary `[dim]` tile.
/// - `out`: output rows `[1, rows, dim]`.
/// - `sum`: optional held rows `[1, rows, dim]`.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `word`: the `u32` raised to the amax, where `writes_amax`.
/// - `partitioning`: launch cubes and unit groups.
#[cube(launch_unchecked)]
fn cube_groups_row_reduce_kernel<E: Float>(
    input: &TileTensor<'_>,
    addend: &ComptimeOption<TileTensor<'_>>,
    aux: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    sum: &mut ComptimeOption<TileTensor<'_>>,
    scalar0: ComptimeOption<f32>,
    word: &[Atomic<u32>],
    partitioning: Partitioning,
    #[comptime] microkernel: CubeGroupsRowReduceMicrokernel,
    #[comptime] group_count: usize,
    #[comptime] writes_amax: bool,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = opt_tile(aux, &partitioning);
    let addend = opt_tile(addend, &partitioning);
    let o = out.tile_mut(&partitioning);
    let s = opt_tile_mut(sum, &partitioning);
    let mut amax = RowAmax::new(writes_amax);
    for cube in &partitioning {
        let w_cube = opt_at(&w, &cube);
        microkernel.runtime().row_reduce::<E>(
            &cube,
            &x.at(&cube),
            &opt_at(&addend, &cube),
            &w_cube,
            &o.at(&cube),
            &opt_at(&s, &cube),
            &mut amax,
            scalar0,
            group_count,
            CubeStage::Direct,
        );
    }
    if writes_amax {
        microkernel.runtime().raise_amax(&amax, word, group_count);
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
    tensor: &mut ComptimeOption<TileTensor<'_>>,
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
