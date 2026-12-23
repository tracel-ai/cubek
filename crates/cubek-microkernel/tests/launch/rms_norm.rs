//! The cube-groups RMS norm microkernel on its work item: `rows` rows of `dim`, each normalized
//! by its own root mean square and scaled by one weight row, `out = x / rms(x) · γ`. A cube of
//! groups takes one row a group; every output is written straight into a plain output.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid, Vectorization};
use cubecl::tile::{Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::rms_norm::cube::{
    CubeGroupsRmsNormMicrokernel, CubeGroupsRmsNormMicrokernelSettings,
};
use cubek_microkernel::rms_norm::{B, D, R, RmsNormOperand, RmsNormWorkItem};
use cubek_microkernel::row_store::{CubeStage, RowStore};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use super::{Lines, RowBatch};

/// Which RMS norm microkernel normalizes the rows, at the settings it is picked at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormSettings {
    /// A cube of `groups` groups, a row each.
    CubeGroups {
        group: CubeGroupsRmsNormMicrokernelSettings,
        groups: usize,
    },
}

/// The microkernel a device picks for [`RmsNormSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormMicrokernel {
    CubeGroups {
        microkernel: CubeGroupsRmsNormMicrokernel,
        groups: usize,
    },
}

/// An RMS norm microkernel ready to launch over `rows` rows, its operands bound at `width`.
#[derive(Debug, Clone, Copy)]
pub struct RmsNormLaunch {
    pub microkernel: RmsNormMicrokernel,
    pub item: RmsNormWorkItem,
    pub rows: usize,
    pub width: usize,
}

impl RmsNormLaunch {
    /// The RMS norm microkernel `hw` runs at `settings` over `batch`'s rows of `element`, planned
    /// at the width `planned` says and its operands bound as `bound` says.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        element: ElemType,
        batch: RowBatch,
        settings: &RmsNormSettings,
        planned: Lines,
        bound: Lines,
    ) -> Result<Self, Decline> {
        let RowBatch { rows, dim } = batch;
        let ceiling = |_| hw.vector_ceiling(element);
        let mut vectorization = Vectorization::new();
        for requirement in RmsNormOperand::along_run(dim) {
            vectorization.require(requirement);
        }
        let item = RmsNormWorkItem {
            element,
            dim,
            store: RowStore::Plain,
            lane_count: planned.width(RmsNormOperand::Input, &vectorization, ceiling),
        };
        let microkernel = match settings {
            RmsNormSettings::CubeGroups { group, groups } => RmsNormMicrokernel::CubeGroups {
                microkernel: CubeGroupsRmsNormMicrokernel::best(hw, &item, group)?,
                groups: *groups,
            },
        };
        match microkernel {
            RmsNormMicrokernel::CubeGroups { microkernel, .. } => {
                microkernel.vectorize(&(), &mut vectorization)
            }
        }
        let width = bound.width(RmsNormOperand::Input, &vectorization, ceiling);
        Ok(Self {
            microkernel,
            item,
            rows,
            width,
        })
    }

    /// `out[r, d] = input[r, d] / sqrt(mean_d input[r, d]² + epsilon) · weight[d]`, `input` and
    /// `out` `[1, rows, dim]` and `weight` `[dim]`, all row-major.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    pub fn launch(
        &self,
        client: &Client,
        input: TensorArg,
        weight: TensorArg,
        out: TensorArg,
        epsilon: f32,
    ) -> Result<(), Decline> {
        let dim = self.item.dim;
        let space = Space::new(&[(B, 1), (R, self.rows), (D, dim)]);
        // A cube for every box of rows of the batch entry.
        let (levels, plane_width) = match self.microkernel {
            RmsNormMicrokernel::CubeGroups {
                microkernel,
                groups,
            } => (
                Levels::leaf(&[(R, 1), (D, dim)])
                    .planes(&[(R, groups)])
                    .cubes(&[R])
                    .batches(&[B]),
                microkernel.units(),
            ),
        };
        let partitioning = Partitioning::new(space.clone(), levels.build());
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(plane_width as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let (element, width) = (self.item.element, self.width);
        let bound = |arg, dimensions: &[_]| {
            TileTensorLaunch::new(arg, element, width, TileSpec::direct(dimensions))
        };
        let (input, weight, out) = (
            bound(input, &[B, R, D]),
            bound(weight, &[D]),
            bound(out, &[B, R, D]),
        );
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; a plain store stages nothing.
        unsafe {
            match self.microkernel {
                RmsNormMicrokernel::CubeGroups {
                    microkernel,
                    groups,
                } => cube_groups_rms_norm_kernel::launch_unchecked(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    input,
                    weight,
                    out,
                    epsilon,
                    launcher.partitioning_arg(),
                    microkernel,
                    groups,
                    element,
                ),
            }
        }
        Ok(())
    }
}

/// Every cube normalizing its groups' rows, written straight into the output.
///
/// - `input`: the rows, `[1, rows, dim]`, read once.
/// - `weight`: the scale each column takes, `[dim]`, broadcast over the rows.
/// - `out`: the normalized rows, `[1, rows, dim]`, written once.
/// - `epsilon`: what the mean square is offset by before its root.
/// - `partitioning`: the launch's cubes and the rows their `groups` groups own.
#[cube(launch_unchecked)]
fn cube_groups_rms_norm_kernel<E: Float>(
    input: &TileTensor<'_>,
    weight: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    epsilon: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeGroupsRmsNormMicrokernel,
    #[comptime] groups: usize,
    #[define(E)] _element: ElemType,
) {
    let (x, w, o) = (
        input.tile(&partitioning),
        weight.tile(&partitioning),
        out.tile_mut(&partitioning),
    );
    for cube in &partitioning {
        microkernel.runtime().rms_norm::<E>(
            &cube,
            &x.at(&cube),
            &w.at(&cube),
            &o.at(&cube),
            epsilon,
            groups,
            CubeStage::Direct,
        );
    }
}
