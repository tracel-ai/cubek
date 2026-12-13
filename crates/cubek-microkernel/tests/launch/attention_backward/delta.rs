//! The plane delta microkernel on its work item: one plane's queries of one head, one a unit,
//! each query's `delta = Σ_dv out_gradient · out`.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Launcher, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::attention::{B, DV, G, KV, Q};
use cubek_microkernel::attention_backward::AttentionBackwardWorkItem;
use cubek_microkernel::attention_backward::delta::plane::{
    PlaneDeltaMicrokernel, PlaneDeltaMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// A plane delta microkernel ready to launch over one plane's queries.
#[derive(Debug, Clone, Copy)]
pub struct PlaneDeltaLaunch {
    pub microkernel: PlaneDeltaMicrokernel,
    pub item: AttentionBackwardWorkItem,
    pub plane_width: u32,
}

impl PlaneDeltaLaunch {
    /// The plane delta microkernel `hw` runs at `settings` over `item`'s outputs.
    ///
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        item: AttentionBackwardWorkItem,
        settings: &PlaneDeltaMicrokernelSettings,
    ) -> Result<Self, Decline> {
        let microkernel = PlaneDeltaMicrokernel::best(hw, &item, settings)?;
        Ok(Self {
            microkernel,
            item,
            plane_width: hw.plane_dim()?,
        })
    }

    /// The queries one plane holds.
    pub fn queries(&self) -> usize {
        self.microkernel.seq_q()
    }

    /// `delta` `[1, 1, 1, queries]` in the sum's element, from `out` and `out_gradient`
    /// `[1, 1, 1, queries, val_dim]`, all row-major.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    pub fn launch(
        &self,
        client: &Client,
        out: TensorArg,
        out_gradient: TensorArg,
        delta: TensorArg,
    ) -> Result<(), Decline> {
        let space = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, 1),
            (Q, self.queries()),
            (DV, self.item.val_dim),
        ]);
        let partitioning = Partitioning::new(
            space.clone(),
            self.microkernel
                .tiling()
                .launch_planes(
                    &[Q, G, B, KV],
                    PlaneOrder::new(&[(Q, 1)], CubeOrder::RowMajor),
                )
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
        let (element, sum) = (self.item.element, self.item.sum);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles.
        unsafe {
            plane_delta_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(out, element, &[B, KV, G, Q, DV]),
                bound(out_gradient, element, &[B, KV, G, Q, DV]),
                bound(delta, sum, &[B, KV, G, Q]),
                launcher.partitioning_arg(),
                self.microkernel,
                sum,
            );
        }
        Ok(())
    }
}

/// The one plane writing its queries' dot products of the output with its gradient.
///
/// # Operands
///
/// - `out`, `out_gradient` `[b, kv, g, q, dv]`: the forward's output and its gradient, read.
/// - `delta` `[b, kv, g, q]`: each query's `Σ_dv out_gradient · out`, written.
/// - `partitioning`: the test's partitioning of the problem's space.
#[cube(launch_unchecked)]
fn plane_delta_kernel<EA: Float>(
    out: &TileTensor<'_>,
    out_gradient: &TileTensor<'_>,
    delta: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneDeltaMicrokernel,
    #[define(EA)] _sum: ElemType,
) {
    let (o, d_o) = (out.tile(&partitioning), out_gradient.tile(&partitioning));
    let delta = delta.tile_mut(&partitioning);
    for plane in &partitioning {
        microkernel.runtime().delta::<EA>(
            &plane,
            &delta.at(&plane),
            &d_o.at(&plane),
            &o.at(&plane),
        );
    }
}
