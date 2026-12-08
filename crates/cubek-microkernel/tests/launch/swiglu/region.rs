//! The region SwiGLU microkernel on one cube's Region: a product's box `[rows, 2, columns]`, its
//! gate and its up along the roles, copied into shared memory as a product's planes drain it, and
//! gated into a plain output `[rows, columns]`.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::{Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::swiglu::cube::CubeRegionSwigluMicrokernel;
use cubek_std::matmul_dimensions::{M, N, S};

/// One cube of `units` units gating a box of `rows` by `columns`, each of its two roles, of
/// `element`, the output written `width` elements a line.
#[derive(Debug, Clone, Copy)]
pub struct RegionSwigluLaunch {
    pub element: ElemType,
    pub rows: usize,
    pub columns: usize,
    pub width: usize,
    pub units: usize,
}

impl RegionSwigluLaunch {
    /// `out[m, j] = silu(input[m, 0, j]) · input[m, 1, j]`, `input` `[rows, 2, columns]` and `out`
    /// `[rows, columns]`, both row-major, one cube covering both.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    pub fn launch(&self, client: &Client, input: TensorArg, out: TensorArg) -> Result<(), Decline> {
        let extents = [(M, self.rows), (S, 2), (N, self.columns)];
        let space = Space::new(&extents);
        let partitioning =
            Partitioning::new(space.clone(), Levels::leaf(&extents).cubes(&[M, N]).build());
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.units as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let microkernel = CubeRegionSwigluMicrokernel::new(self.units, self.element);
        // SAFETY: both operands are bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles and the shared box it copies into.
        unsafe {
            cube_region_swiglu_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                TileTensorLaunch::new(input, self.element, 1, TileSpec::direct(&[M, S, N])),
                TileTensorLaunch::new(out, self.element, self.width, TileSpec::direct(&[M, N])),
                launcher.partitioning_arg(),
                microkernel,
                self.element,
            );
        }
        Ok(())
    }
}

/// The cube's box copied into shared memory, as a product's planes drain theirs, then gated, its
/// roles read through their Restrictions.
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
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        let read = x.at(&cube);
        let mut boxed = read.smem_box();
        boxed.copy_from(&read);
        sync_cube();
        microkernel.runtime().swiglu(
            &boxed.restricted(S, 0usize),
            &boxed.restricted(S, 1usize),
            &o.at(&cube),
        );
    }
}
