//! The plane row-dot microkernel on its work item: one plane's rows, one row per unit,
//! each row's `out = Σ_d lhs · rhs`.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Launcher, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::row_reduce::plane::dot::{
    PlaneRowDotMicrokernel, PlaneRowDotMicrokernelSettings, RowDotWorkItem,
};
use cubek_microkernel::row_reduce::{B, D, R};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// A plane row-dot microkernel ready to launch over one plane's rows.
#[derive(Debug, Clone, Copy)]
pub struct PlaneRowDotLaunch {
    pub microkernel: PlaneRowDotMicrokernel,
    pub item: RowDotWorkItem,
    pub element: ElemType,
    pub sum: ElemType,
    pub plane_width: u32,
}

impl PlaneRowDotLaunch {
    /// Prepares a launch of `PlaneRowDotMicrokernel` on `hw` at `settings`.
    ///
    /// # Errors
    ///
    /// Returns why `hw` declines the microkernel or lacks a fixed plane width.
    pub fn new(
        hw: &Hardware,
        item: RowDotWorkItem,
        element: ElemType,
        sum: ElemType,
        settings: &PlaneRowDotMicrokernelSettings,
    ) -> Result<Self, Decline> {
        let microkernel = PlaneRowDotMicrokernel::best(hw, &item, settings)?;
        Ok(Self {
            microkernel,
            item,
            element,
            sum,
            plane_width: hw.plane_dim()?,
        })
    }

    /// Number of rows owned by one plane.
    pub fn rows(&self) -> usize {
        self.microkernel.row_count()
    }

    /// Launches the plane row-dot microkernel over `[1, rows, reduce_extent]` inputs and
    /// `[1, rows]` output.
    ///
    /// # Errors
    ///
    /// Returns why the tile DSL cannot bind the launch.
    pub fn launch(
        &self,
        client: &Client,
        lhs: TensorArg,
        rhs: TensorArg,
        out: TensorArg,
    ) -> Result<(), Decline> {
        let space = Space::new(&[(B, 1), (R, self.rows()), (D, self.item.reduce_extent_count)]);
        let partitioning = Partitioning::new(
            space.clone(),
            self.microkernel
                .tiling(&self.item)
                .launch_planes(&[R, B], PlaneOrder::new(&[(R, 1)], CubeOrder::RowMajor))
                .build(),
        );
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let bound = |arg, element, dimensions: &[_]| {
            TileTensorLaunch::new(arg, element, 1, TileSpec::direct(dimensions))
        };
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer except through its tiles.
        unsafe {
            plane_row_dot_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(lhs, self.element, &[B, R, D]),
                bound(rhs, self.element, &[B, R, D]),
                bound(out, self.sum, &[B, R]),
                launcher.partitioning_arg(),
                self.sum,
            );
        }
        Ok(())
    }
}

/// One plane writing each row's dot product of `lhs` and `rhs`.
///
/// # Operands
///
/// - `lhs`, `rhs` `[b, r, d]`: input row matrices, read.
/// - `out` `[b, r]`: per-row dot product `Σ_d lhs · rhs`, written.
/// - `partitioning`: test partitioning of the problem space.
#[cube(launch_unchecked)]
fn plane_row_dot_kernel<EA: Float>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[define(EA)] _sum: ElemType,
) {
    let (lhs_tile, rhs_tile) = (lhs.tile(&partitioning), rhs.tile(&partitioning));
    let out_tile = out.tile_mut(&partitioning);
    for plane in &partitioning {
        PlaneRowDotMicrokernel::row_dot::<EA>(
            &plane,
            &out_tile.at(&plane),
            &lhs_tile.at(&plane),
            &rhs_tile.at(&plane),
        );
    }
}
