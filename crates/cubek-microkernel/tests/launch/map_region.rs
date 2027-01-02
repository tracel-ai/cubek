//! Region map microkernel launch harnesses for [`CubeRegionMapMicrokernel`] and
//! [`CubeRegionNvfp4MapMicrokernel`]: single-tile, paired-role restricted, and multi-tile
//! region programs with optional runtime `scalar0`, `amax` reduction, and NVFP4 output packing.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::{Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::map::cube::{
    CubeRegionMapMicrokernel, CubeRegionNvfp4MapMicrokernel, RegionBoxBounds,
};
use cubek_microkernel::map::{MapInputTiles, MapProgram};
use cubek_microkernel::row_store::{
    BoundScalar, BoundScalarArgs, Nvfp4OutputLayout, Nvfp4OutputLayoutArgs,
};
use cubek_std::matmul_dimensions::{M, N, S};

fn opt_scalar_sequence(scalar0: Option<f32>) -> SequenceArg<f32> {
    let mut seq = SequenceArg::new();
    if let Some(value) = scalar0 {
        seq.push(value);
    }
    seq
}

/// Where a cube reads its primary input region from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionMapInput {
    /// Global-memory tile bound `width` elements a line.
    Global { width: usize },
    /// Shared-memory box the cube copies its Region into first, one element a line.
    Shared,
}

/// Cubes of `units` units, `cubes` along rows by along columns, each mapping a box of `rows` by
/// `columns` (optionally with `roles = 2` along `S`), executing `program` on `element`.
#[derive(Debug, Clone, Copy)]
pub struct RegionMapLaunch {
    pub program: MapProgram,
    pub element: ElemType,
    pub rows: usize,
    pub columns: usize,
    pub roles: Option<usize>,
    pub cubes: (usize, usize),
    pub input: RegionMapInput,
    pub width: usize,
    pub units: usize,
}

impl RegionMapLaunch {
    /// Total rows across all cubes.
    pub fn total_rows(&self) -> usize {
        self.rows * self.cubes.0
    }

    /// Total columns across all cubes.
    pub fn total_cols(&self) -> usize {
        self.columns * self.cubes.1
    }

    /// Launches [`CubeRegionMapMicrokernel::map`] on 1 input (`[rows, roles, cols]` if
    /// `self.roles` is `Some`, else `[rows, cols]`) and optional `scalar0`.
    pub fn launch(
        &self,
        client: &Client,
        in0: TensorArg,
        out: TensorArg,
        scalar0: Option<f32>,
    ) -> Result<(), Decline> {
        let (launcher, microkernel, input_width, shared) = self.prepare_launcher(client)?;
        let spec0 = self.input0_spec();
        let scalars = opt_scalar_sequence(scalar0);
        // SAFETY: operands are bound through `launcher` at the problem's exact extents.
        unsafe {
            cube_region_map_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(in0, self.element, input_width, spec0),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                TileTensorLaunch::new(out, self.element, self.width, TileSpec::direct(&[M, N])),
                scalars,
                launcher.partitioning_arg(),
                microkernel,
                shared,
                self.element,
            );
        }
        Ok(())
    }

    /// Launches [`CubeRegionMapMicrokernel::map`] on two `[rows, cols]` inputs with independent
    /// vector widths (`in0_width` from `self.input`, `in1_width` explicit) and optional `scalar0`.
    pub fn launch_binary(
        &self,
        client: &Client,
        in0: TensorArg,
        in1: TensorArg,
        in1_width: usize,
        out: TensorArg,
        scalar0: Option<f32>,
    ) -> Result<(), Decline> {
        self.launch_multi(
            client,
            in0,
            Some((in1, in1_width)),
            None,
            None,
            out,
            scalar0,
        )
    }

    /// Launches [`CubeRegionMapMicrokernel::map`] on up to four `[rows, cols]` inputs with
    /// independent vector widths and optional `scalar0`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_multi(
        &self,
        client: &Client,
        in0: TensorArg,
        in1: Option<(TensorArg, usize)>,
        in2: Option<(TensorArg, usize)>,
        in3: Option<(TensorArg, usize)>,
        out: TensorArg,
        scalar0: Option<f32>,
    ) -> Result<(), Decline> {
        let (launcher, microkernel, input_width, shared) = self.prepare_launcher(client)?;
        let spec0 = self.input0_spec();
        let opt_arg = |arg: Option<(TensorArg, usize)>| match arg {
            Some((tensor, width)) => ComptimeOptionArgs::Some(TileTensorLaunch::new(
                tensor,
                self.element,
                width,
                TileSpec::direct(&[M, N]),
            )),
            None => ComptimeOptionArgs::None,
        };
        let scalars = opt_scalar_sequence(scalar0);
        // SAFETY: operands are bound through `launcher` at the problem's exact extents.
        unsafe {
            cube_region_map_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(in0, self.element, input_width, spec0),
                opt_arg(in1),
                opt_arg(in2),
                opt_arg(in3),
                TileTensorLaunch::new(out, self.element, self.width, TileSpec::direct(&[M, N])),
                scalars,
                launcher.partitioning_arg(),
                microkernel,
                shared,
                self.element,
            );
        }
        Ok(())
    }

    /// Launches [`CubeRegionMapMicrokernel::map_with_amax`], recording the largest finite
    /// magnitude written inside `[0..valid_rows, 0..valid_cols)` into `amax[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_with_amax(
        &self,
        client: &Client,
        in0: TensorArg,
        out: TensorArg,
        scalar0: Option<f32>,
        amax: BufferArg,
        valid_rows: usize,
        valid_cols: usize,
    ) -> Result<(), Decline> {
        let (launcher, microkernel, input_width, shared) = self.prepare_launcher(client)?;
        let spec0 = self.input0_spec();
        let scalars = opt_scalar_sequence(scalar0);
        // SAFETY: operands are bound through `launcher`, and `amax` holds one 32-bit atomic word.
        unsafe {
            cube_region_map_with_amax_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(in0, self.element, input_width, spec0),
                TileTensorLaunch::new(out, self.element, self.width, TileSpec::direct(&[M, N])),
                scalars,
                amax,
                valid_rows as u32,
                valid_cols as u32,
                launcher.partitioning_arg(),
                microkernel,
                self.rows,
                self.columns,
                shared,
                self.element,
            );
        }
        Ok(())
    }

    /// Launches [`CubeRegionNvfp4MapMicrokernel::map`] over `in0` and optional `scalar0`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4(
        &self,
        client: &Client,
        in0: TensorArg,
        scalar0: Option<f32>,
        bound: BoundScalarArgs,
        layout: Nvfp4OutputLayoutArgs,
        out_words: BufferArg,
        out_scales: BufferArg,
        valid_rows: usize,
        valid_cols: usize,
    ) -> Result<(), Decline> {
        let (launcher, _, input_width, shared) = self.prepare_launcher(client)?;
        let spec0 = self.input0_spec();
        let microkernel = CubeRegionNvfp4MapMicrokernel::new(self.element, self.program);
        let scalars = opt_scalar_sequence(scalar0);
        // SAFETY: `in0` is bound through `launcher`, and `out_words`, `out_scales`, and `bound`
        // are sized for `layout` over `[0..valid_rows, 0..valid_cols)`.
        unsafe {
            cube_region_map_nvfp4_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(in0, self.element, input_width, spec0),
                scalars,
                bound,
                layout,
                out_words,
                out_scales,
                valid_rows as u32,
                valid_cols as u32,
                launcher.partitioning_arg(),
                microkernel,
                self.rows,
                self.columns,
                shared,
                self.element,
            );
        }
        Ok(())
    }
}

impl RegionMapLaunch {
    fn input0_spec(&self) -> TileSpec {
        match self.roles {
            Some(_) => TileSpec::direct(&[M, S, N]),
            None => TileSpec::direct(&[M, N]),
        }
    }

    fn prepare_launcher(
        &self,
        client: &Client,
    ) -> Result<(Launcher, CubeRegionMapMicrokernel, usize, bool), Decline> {
        let total_rows = self.total_rows();
        let total_cols = self.total_cols();
        let (space, partitioning) = match self.roles {
            Some(roles) => {
                let space = Space::new(&[(M, total_rows), (S, roles), (N, total_cols)]);
                let region = [(M, self.rows), (S, roles), (N, self.columns)];
                let partitioning =
                    Partitioning::new(space.clone(), Levels::leaf(&region).cubes(&[M, N]).build());
                (space, partitioning)
            }
            None => {
                let space = Space::new(&[(M, total_rows), (N, total_cols)]);
                let region = [(M, self.rows), (N, self.columns)];
                let partitioning =
                    Partitioning::new(space.clone(), Levels::leaf(&region).cubes(&[M, N]).build());
                (space, partitioning)
            }
        };
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.units as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let microkernel = CubeRegionMapMicrokernel::new(self.element, self.program);
        let (input_width, shared) = match self.input {
            RegionMapInput::Global { width } => (width, false),
            RegionMapInput::Shared => (1, true),
        };
        Ok((launcher, microkernel, input_width, shared))
    }
}

/// Component-test launch kernel for [`CubeRegionMapMicrokernel::map`].
///
/// - `in0`: primary region input tile tensor.
/// - `in1`: optional secondary region input tile tensor.
/// - `out`: output tile tensor.
/// - `scalar0`: optional runtime `f32` scalar.
/// - `partitioning`: cubes over `in0` and `out`.
/// - `microkernel`: region map microkernel.
/// - `shared`: whether each cube stages `in0` into a shared-memory box first.
/// - `_element`: element type the kernel is compiled for.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_region_map_kernel<E: Float>(
    in0: &TileTensor<'_>,
    in1: &ComptimeOption<TileTensor<'_>>,
    in2: &ComptimeOption<TileTensor<'_>>,
    in3: &ComptimeOption<TileTensor<'_>>,
    out: &mut TileTensor<'_>,
    scalars: Sequence<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRegionMapMicrokernel,
    #[comptime] shared: bool,
    #[define(E)] _element: ElemType,
) {
    let x0 = in0.tile(&partitioning);
    let x1 = opt_tile(in1, &partitioning);
    let x2 = opt_tile(in2, &partitioning);
    let x3 = opt_tile(in3, &partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let read0 = x0.at(&cube);
        let read1 = opt_at(&x1, &cube);
        let read2 = opt_at(&x2, &cube);
        let read3 = opt_at(&x3, &cube);
        if shared {
            let mut boxed = read0.smem_box();
            boxed.copy_from(&read0);
            sync_cube();
            let inputs = MapInputTiles {
                in0: ComptimeOption::new_Some(boxed),
                in1: read1,
                in2: read2,
                in3: read3,
                in4: ComptimeOption::new_None(),
                in5: ComptimeOption::new_None(),
            };
            microkernel.runtime().map(&inputs, &o.at(&cube), &scalars);
        } else {
            let inputs = MapInputTiles {
                in0: ComptimeOption::new_Some(read0),
                in1: read1,
                in2: read2,
                in3: read3,
                in4: ComptimeOption::new_None(),
                in5: ComptimeOption::new_None(),
            };
            microkernel.runtime().map(&inputs, &o.at(&cube), &scalars);
        }
    }
}

/// Component-test launch kernel for [`CubeRegionMapMicrokernel::map_with_amax`].
///
/// - `in0`: primary region input tile tensor.
/// - `out`: output tile tensor.
/// - `scalars`: runtime `f32` scalar sequence.
/// - `amax`: 1-word `Atomic<u32>` holding the non-negative `f32` bit-pattern of the running max.
/// - `valid_rows`, `valid_cols`: logical output extents past which cells are excluded from `amax`.
/// - `partitioning`: cubes over `in0` and `out`.
/// - `microkernel`: region map microkernel.
/// - `box_rows`, `box_cols`: rows and columns one cube's box covers.
/// - `shared`: whether each cube stages `in0` into a shared-memory box first.
/// - `_element`: element type the kernel is compiled for.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_region_map_with_amax_kernel<E: Float>(
    in0: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    scalars: Sequence<f32>,
    amax: &[Atomic<u32>],
    valid_rows: u32,
    valid_cols: u32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRegionMapMicrokernel,
    #[comptime] box_rows: usize,
    #[comptime] box_cols: usize,
    #[comptime] shared: bool,
    #[define(E)] _element: ElemType,
) {
    let x0 = in0.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let read0 = x0.at(&cube);
        let bounds = RegionBoxBounds {
            row_origin: cube.origin(M),
            col_origin: cube.origin(N),
            row_count: valid_rows as usize,
            col_count: valid_cols as usize,
            box_row_count: box_rows,
            box_col_count: box_cols,
        };
        if shared {
            let mut boxed = read0.smem_box();
            boxed.copy_from(&read0);
            sync_cube();
            let inputs = MapInputTiles {
                in0: ComptimeOption::new_Some(boxed),
                in1: ComptimeOption::new_None(),
                in2: ComptimeOption::new_None(),
                in3: ComptimeOption::new_None(),
                in4: ComptimeOption::new_None(),
                in5: ComptimeOption::new_None(),
            };
            microkernel
                .runtime()
                .map_with_amax(&inputs, &o.at(&cube), &scalars, amax, bounds);
        } else {
            let inputs = MapInputTiles {
                in0: ComptimeOption::new_Some(read0),
                in1: ComptimeOption::new_None(),
                in2: ComptimeOption::new_None(),
                in3: ComptimeOption::new_None(),
                in4: ComptimeOption::new_None(),
                in5: ComptimeOption::new_None(),
            };
            microkernel
                .runtime()
                .map_with_amax(&inputs, &o.at(&cube), &scalars, amax, bounds);
        }
    }
}

/// Component-test launch kernel for [`CubeRegionNvfp4MapMicrokernel::map`].
///
/// - `in0`: primary region input tile tensor.
/// - `scalars`: runtime `f32` scalar sequence.
/// - `bound`: 1-element calibration bound driving the NVFP4 coarse scale.
/// - `layout`: output word/scale index layout (`Rows` or `TileOrder`).
/// - `out_words`: packed `e2m1` output `u32` words.
/// - `out_scales`: packed `ue4m3` block-scale `u32` words.
/// - `valid_rows`, `valid_cols`: logical output extents past which cells are skipped.
/// - `partitioning`: cubes over `in0`.
/// - `microkernel`: region NVFP4 map microkernel.
/// - `box_rows`, `box_cols`: rows and columns one cube's box covers.
/// - `shared`: whether each cube stages `in0` into a shared-memory box first.
/// - `_element`: input element type the kernel is compiled for.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_region_map_nvfp4_kernel<E: Float>(
    in0: &TileTensor<'_>,
    scalars: Sequence<f32>,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
    valid_rows: u32,
    valid_cols: u32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRegionNvfp4MapMicrokernel,
    #[comptime] box_rows: usize,
    #[comptime] box_cols: usize,
    #[comptime] shared: bool,
    #[define(E)] _element: ElemType,
) {
    let x0 = in0.tile(&partitioning);
    for cube in &partitioning {
        let read0 = x0.at(&cube);
        let bounds = RegionBoxBounds {
            row_origin: cube.origin(M),
            col_origin: cube.origin(N),
            row_count: valid_rows as usize,
            col_count: valid_cols as usize,
            box_row_count: box_rows,
            box_col_count: box_cols,
        };
        if shared {
            run_nvfp4_staged(
                &read0,
                &scalars,
                bounds,
                bound,
                layout,
                out_words,
                out_scales,
                microkernel,
            );
        } else {
            let inputs = MapInputTiles {
                in0: ComptimeOption::new_Some(read0),
                in1: ComptimeOption::new_None(),
                in2: ComptimeOption::new_None(),
                in3: ComptimeOption::new_None(),
                in4: ComptimeOption::new_None(),
                in5: ComptimeOption::new_None(),
            };
            microkernel.runtime().map(
                &inputs, &scalars, bounds, bound, layout, out_words, out_scales,
            );
        }
    }
}

#[cube]
fn run_nvfp4_staged(
    read0: &cubecl::tile::Tile,
    scalars: &Sequence<f32>,
    bounds: RegionBoxBounds,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
    #[comptime] microkernel: CubeRegionNvfp4MapMicrokernel,
) {
    let mut boxed = read0.smem_box();
    boxed.copy_from(read0);
    sync_cube();
    let inputs = MapInputTiles {
        in0: ComptimeOption::new_Some(boxed),
        in1: ComptimeOption::new_None(),
        in2: ComptimeOption::new_None(),
        in3: ComptimeOption::new_None(),
        in4: ComptimeOption::new_None(),
        in5: ComptimeOption::new_None(),
    };
    microkernel.runtime().map(
        &inputs, scalars, bounds, bound, layout, out_words, out_scales,
    );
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
