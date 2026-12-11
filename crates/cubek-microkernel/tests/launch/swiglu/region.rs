//! The region SwiGLU microkernel on cubes' Regions: a product's box `[rows, 2, columns]` each, its
//! gate and its up along the roles, read where the input lies or copied into shared memory as a
//! product's planes drain it, and gated into a plain output.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::{Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::swiglu::cube::{
    BoundScalar, BoundScalarArgs, CubeRegionSwigluMicrokernel, CubeRegionSwigluNvfp4Microkernel,
    Nvfp4OutputLayout, Nvfp4OutputLayoutArgs, SwigluBoxBounds,
};
use cubek_std::matmul_dimensions::{M, N, S};

/// Where the cube reads its box's roles from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionSwigluInput {
    /// Restrictions of the input as it lies in global memory, bound `width` elements a line.
    Global { width: usize },
    /// Restrictions of a shared-memory box the cube copies its Region of the input into, as a
    /// product's planes drain theirs, one element a line.
    Shared,
}

/// Cubes of `units` units, `cubes` of them along the rows by along the columns, each gating a box
/// of `rows` by `columns` of each of its two roles, of `element`, read as `input` says, the output
/// written `width` elements a line.
#[derive(Debug, Clone, Copy)]
pub struct RegionSwigluLaunch {
    pub element: ElemType,
    pub rows: usize,
    pub columns: usize,
    pub cubes: (usize, usize),
    pub input: RegionSwigluInput,
    pub width: usize,
    pub units: usize,
}

impl RegionSwigluLaunch {
    /// The input's extents, `[rows, 2, columns]` over every cube.
    pub fn input_shape(&self) -> [usize; 3] {
        [self.rows * self.cubes.0, 2, self.columns * self.cubes.1]
    }

    /// `out[m, j] = silu(input[m, 0, j]) · input[m, 1, j]`, `input` `[rows, 2, columns]` and `out`
    /// `[rows, columns]` over every cube, both row-major.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    pub fn launch(&self, client: &Client, input: TensorArg, out: TensorArg) -> Result<(), Decline> {
        let (launcher, microkernel, input_width, shared) = self.prepare_launcher(client)?;
        // SAFETY: both operands are bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles and the shared box it copies into.
        unsafe {
            cube_region_swiglu_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(
                    input,
                    self.element,
                    input_width,
                    TileSpec::direct(&[M, S, N]),
                ),
                TileTensorLaunch::new(out, self.element, self.width, TileSpec::direct(&[M, N])),
                launcher.partitioning_arg(),
                microkernel,
                shared,
                self.element,
            );
        }
        Ok(())
    }

    /// As [`launch`](Self::launch), additionally recording the largest magnitude written inside
    /// `[0..valid_rows, 0..valid_cols)` into `amax[0]`.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    pub fn launch_with_amax(
        &self,
        client: &Client,
        input: TensorArg,
        out: TensorArg,
        amax: BufferArg,
        valid_rows: usize,
        valid_cols: usize,
    ) -> Result<(), Decline> {
        let (launcher, microkernel, input_width, shared) = self.prepare_launcher(client)?;
        // SAFETY: `input` and `out` are bound through `launcher`, and `amax` holds one 32-bit
        // atomic word.
        unsafe {
            cube_region_swiglu_with_amax_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(
                    input,
                    self.element,
                    input_width,
                    TileSpec::direct(&[M, S, N]),
                ),
                TileTensorLaunch::new(out, self.element, self.width, TileSpec::direct(&[M, N])),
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

    /// Gates `[rows, 2, columns]` and quantizes directly into packed NVFP4 words and block scales
    /// using [`CubeRegionSwigluNvfp4Microkernel`].
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4(
        &self,
        client: &Client,
        input: TensorArg,
        bound: BoundScalarArgs,
        layout: Nvfp4OutputLayoutArgs,
        out_words: BufferArg,
        out_scales: BufferArg,
        valid_rows: usize,
        valid_cols: usize,
    ) -> Result<(), Decline> {
        let (launcher, _, input_width, shared) = self.prepare_launcher(client)?;
        let microkernel = CubeRegionSwigluNvfp4Microkernel::new(self.element);
        // SAFETY: `input` is bound through `launcher`, and `out_words`, `out_scales`, and `bound`
        // are sized for `layout` over `[0..valid_rows, 0..valid_cols)`.
        unsafe {
            cube_region_swiglu_nvfp4_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(
                    input,
                    self.element,
                    input_width,
                    TileSpec::direct(&[M, S, N]),
                ),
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

impl RegionSwigluLaunch {
    fn prepare_launcher(
        &self,
        client: &Client,
    ) -> Result<(Launcher, CubeRegionSwigluMicrokernel, usize, bool), Decline> {
        let [rows, roles, columns] = self.input_shape();
        let space = Space::new(&[(M, rows), (S, roles), (N, columns)]);
        let region = [(M, self.rows), (S, roles), (N, self.columns)];
        let partitioning =
            Partitioning::new(space.clone(), Levels::leaf(&region).cubes(&[M, N]).build());
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.units as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let microkernel = CubeRegionSwigluMicrokernel::new(self.element);
        let (input_width, shared) = match self.input {
            RegionSwigluInput::Global { width } => (width, false),
            RegionSwigluInput::Shared => (1, true),
        };
        Ok((launcher, microkernel, input_width, shared))
    }
}

/// Each cube's Region of the input gated into the output, its roles read through their
/// Restrictions: of the input where it lies, or of a shared-memory box the cube copies the Region
/// into first, as a product's planes drain theirs, where `shared`.
///
/// `input` is the box `[rows, 2, columns]`, `out` the output `[rows, columns]`, `partitioning`
/// the cubes over both, and `_element` the element the kernel is compiled for.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_region_swiglu_kernel<E: Float>(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRegionSwigluMicrokernel,
    #[comptime] shared: bool,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let read = x.at(&cube);
        if shared {
            let mut boxed = read.smem_box();
            boxed.copy_from(&read);
            sync_cube();
            microkernel.runtime().swiglu(
                &boxed.restricted(S, 0usize),
                &boxed.restricted(S, 1usize),
                &o.at(&cube),
            );
        } else {
            microkernel.runtime().swiglu(
                &read.restricted(S, 0usize),
                &read.restricted(S, 1usize),
                &o.at(&cube),
            );
        }
    }
}

/// Each cube's Region of the input gated into the output while atomically raising `amax[0]` to
/// the largest magnitude written inside `[0..valid_rows, 0..valid_cols)`.
///
/// - `input`: the box `[rows, 2, columns]` of gate and up values.
/// - `out`: the output `[rows, columns]`.
/// - `amax`: 1-word `Atomic<u32>` holding the non-negative `f32` bit-pattern of the running max.
/// - `valid_rows`, `valid_cols`: logical output extents past which cells are excluded from `amax`.
/// - `partitioning`: the cubes over `input` and `out`.
/// - `microkernel`: the region SwiGLU microkernel.
/// - `box_rows`, `box_cols`: rows and columns one cube's box covers.
/// - `shared`: whether each cube stages `input` into a shared-memory box first.
/// - `_element`: the output element the kernel is compiled for.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_region_swiglu_with_amax_kernel<E: Float>(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    amax: &[Atomic<u32>],
    valid_rows: u32,
    valid_cols: u32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRegionSwigluMicrokernel,
    #[comptime] box_rows: usize,
    #[comptime] box_cols: usize,
    #[comptime] shared: bool,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let read = x.at(&cube);
        let bounds = SwigluBoxBounds {
            row_origin: cube.origin(M),
            col_origin: cube.origin(N),
            rows: valid_rows as usize,
            cols: valid_cols as usize,
            box_rows,
            box_cols,
        };
        if shared {
            let mut boxed = read.smem_box();
            boxed.copy_from(&read);
            sync_cube();
            microkernel.runtime().swiglu_with_amax(
                &boxed.restricted(S, 0usize),
                &boxed.restricted(S, 1usize),
                &o.at(&cube),
                amax,
                bounds,
            );
        } else {
            microkernel.runtime().swiglu_with_amax(
                &read.restricted(S, 0usize),
                &read.restricted(S, 1usize),
                &o.at(&cube),
                amax,
                bounds,
            );
        }
    }
}

/// Each cube's Region of the input gated and quantized directly into NVFP4 words and block scales.
///
/// - `input`: the box `[rows, 2, columns]` of gate and up values.
/// - `bound`: 1-element scalar bound used to derive the NVFP4 coarse scale.
/// - `layout`: output word/scale index layout (`Rows` or `TileOrder`).
/// - `out_words`: packed `e2m1` output `u32` words.
/// - `out_scales`: packed `ue4m3` block-scale `u32` words.
/// - `valid_rows`, `valid_cols`: logical output extents past which cells are skipped.
/// - `partitioning`: the cubes over `input`.
/// - `microkernel`: the region SwiGLU NVFP4 microkernel.
/// - `box_rows`, `box_cols`: rows and columns one cube's box covers.
/// - `shared`: whether each cube stages `input` into a shared-memory box first.
/// - `_element`: the input element the kernel is compiled for.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_region_swiglu_nvfp4_kernel<E: Float>(
    input: &TileTensor<'_>,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
    valid_rows: u32,
    valid_cols: u32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRegionSwigluNvfp4Microkernel,
    #[comptime] box_rows: usize,
    #[comptime] box_cols: usize,
    #[comptime] shared: bool,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    for cube in &partitioning {
        let read = x.at(&cube);
        let bounds = SwigluBoxBounds {
            row_origin: cube.origin(M),
            col_origin: cube.origin(N),
            rows: valid_rows as usize,
            cols: valid_cols as usize,
            box_rows,
            box_cols,
        };
        if shared {
            run_swiglu_nvfp4_staged(
                &read,
                bounds,
                bound,
                layout,
                out_words,
                out_scales,
                microkernel,
            );
        } else {
            microkernel.runtime().swiglu_nvfp4(
                &read.restricted(S, 0usize),
                &read.restricted(S, 1usize),
                bounds,
                bound,
                layout,
                out_words,
                out_scales,
            );
        }
    }
}

#[cube]
fn run_swiglu_nvfp4_staged(
    read: &cubecl::tile::Tile,
    bounds: SwigluBoxBounds,
    bound: &BoundScalar,
    layout: &Nvfp4OutputLayout,
    out_words: &mut Box<[u32]>,
    out_scales: &mut Box<[u32]>,
    #[comptime] microkernel: CubeRegionSwigluNvfp4Microkernel,
) {
    let mut boxed = read.smem_box();
    boxed.copy_from(read);
    sync_cube();
    microkernel.runtime().swiglu_nvfp4(
        &boxed.restricted(S, 0usize),
        &boxed.restricted(S, 1usize),
        bounds,
        bound,
        layout,
        out_words,
        out_scales,
    );
}
