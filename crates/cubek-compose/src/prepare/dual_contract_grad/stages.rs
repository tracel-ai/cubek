//! Shared-memory ring sizing and launch grid validation ([`WalkStages`]) for staged adjoint
//! dual-contraction walks.

use cubecl::tile::launch::Decline;
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{Partitioning, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::{OperandSource, RingLayout, StagedOperand};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::sink::SinkContract;

use crate::prepare::extract::StageExtractor;

/// Shared-memory ring layout parameters for a plane- or cube-staged adjoint dual-contraction walk.
pub struct WalkStages {
    /// Pair of operands staged along the walked axis (`[Rhs0, Rhs1]` or `[Lhs, OutGrad]`).
    pub stage: [StagedOperand; 2],
    /// Requested ring pipelining depth.
    pub pipelining: Pipelining,
    /// Number of independent ring copies per cube (`planes` for plane scope, `1` for cube scope).
    pub copy_count: usize,
    /// Per-copy shared-memory window bytes beside the ring.
    pub window_bytes: usize,
    /// Per-copy shared-memory bytes declared inside each expanded ring body.
    pub body_bytes: usize,
}

impl WalkStages {
    /// Computes cube resources and validates the launch [`Grid`] on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `hw` lacks a committed plane width or the cube resources or grid
    /// exceed `hw` limits.
    pub fn grid(
        &self,
        hw: &Hardware,
        partitioning: &Partitioning,
        contract: Option<&SinkContract>,
    ) -> Result<(Grid, CubeResources, Pipelining), Decline> {
        let plane_width = hw.plane_dim()?;
        let stage = self.stage.clone().map(|operand| operand.moved_on(hw));
        let room = RingRoom {
            stage_bytes: stage
                .iter()
                .map(|operand| operand.bytes(hw, OperandSource::Direct, &StageStorage::STRIDED))
                .sum(),
            budget_bytes: hw.properties.hardware.max_shared_memory_size,
        };
        let ring = RingLayout::new(room, self.pipelining, StagedOperand::ring_fill(&stage));
        let resources = CubeResources {
            plane_width,
            shared_memory: self.copy_count
                * (ring.bytes() + self.window_bytes + ring.body_count() * self.body_bytes),
        };
        let grid = StageExtractor::grid_for_contract(hw, partitioning, resources, contract)?;
        Ok((grid, resources, self.pipelining))
    }
}
