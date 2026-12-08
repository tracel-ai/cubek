//! What a walk stages in shared memory, and the grid that holds it.

use cubecl::tile::launch::Decline;
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{Partitioning, StageStorage};
use cubek_std::Hardware;
use cubek_std::microkernel::{OperandSource, RingLayout, StagedOperand};
use cubek_std::routine::{CubeResources, Grid};

/// The stages one walk holds in shared memory: `stage`, `pipelining` of them in flight, laid out
/// as the tile lays its ring ([`RingRoom`]), `copies` times a cube, each copy with `window_bytes`
/// beside it and `body_bytes` declared in the walk's body, held once a body the ring expands
/// ([`RingLayout::body_count`](cubek_std::microkernel::RingLayout::body_count)).
///
/// A plane that walks its own stages fills them alone and its cube holds one copy a plane; a cube
/// that walks them above its planes fills them with all of them and holds one.
pub(crate) struct WalkStages {
    pub stage: [StagedOperand; 2],
    pub pipelining: Pipelining,
    pub copies: usize,
    pub window_bytes: usize,
    pub body_bytes: usize,
}

impl WalkStages {
    /// The grid of the walk `partitioning` places, and the stages in flight its kernel walks.
    ///
    /// # Errors
    ///
    /// A device that commits to no plane width, or a cube the grid declines.
    pub(crate) fn grid(
        &self,
        hw: &Hardware,
        partitioning: &Partitioning,
    ) -> Result<(Grid, Pipelining), Decline> {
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
        let cube = CubeResources {
            plane_width,
            shared_memory: self.copies
                * (ring.bytes() + self.window_bytes + ring.body_count() * self.body_bytes),
        };
        Ok((Grid::new(hw, partitioning, cube)?, self.pipelining))
    }
}
