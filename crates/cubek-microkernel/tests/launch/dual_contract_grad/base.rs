//! What every microkernel of attention's backward launched alone shares: one batch, one key head
//! of `group` query heads, every key attended, and every operand as a launch argument.

use core::fmt::Debug;
use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{
    Dimension, Launcher, Level, Partitioning, Space, StageStorage, TileSpec, TileTensorLaunch,
};
use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
use cubek_microkernel::dual_contract_grad::{DualContractGradOperand, DualContractGradWorkItem};
use cubek_std::Hardware;
use cubek_std::band::BandVisibility;
use cubek_std::microkernel::{OperandSource, RingLayout, StagedOperand};

/// Every operand of attention's backward as a launch argument, each laid out as
/// [`DualContractGradOperand::dimensions`](cubek_microkernel::dual_contract_grad::DualContractGradOperand::dimensions)
/// says: the forward's query, keys, values, output and logsumexp, the output's gradient, the dot
/// products of the output with it, and the three gradients. A launch reads and writes the ones its
/// microkernel does.
pub struct AttentionBackwardOperandArgs {
    pub query: TensorArg,
    pub key: TensorArg,
    pub value: TensorArg,
    pub out: TensorArg,
    pub out_gradient: TensorArg,
    pub logsumexp: TensorArg,
    pub delta: TensorArg,
    pub query_gradient: TensorArg,
    pub key_gradient: TensorArg,
    pub value_gradient: TensorArg,
}

/// Which gradients a microkernel writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionBackwardWrites {
    /// The queries' gradient, and the dot products it reads beside it.
    Queries,
    /// The keys' and the values' gradients.
    Keys,
    /// The keys' and the values' gradients, and the queries' added into an `f32` sum that
    /// arrives holding zero.
    KeysAndQuerySum,
}

/// A gradient microkernel of attention's backward ready to launch alone over one sequence.
pub trait AttentionBackwardLaunch: Debug {
    /// The queries and the keys.
    fn seq(&self) -> [usize; 2];

    /// The gradients it writes.
    fn writes(&self) -> AttentionBackwardWrites;

    /// Its gradients from `args` at `scale`, each query over the keys `visibility` lets it see.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    fn launch(
        &self,
        client: &Client,
        args: AttentionBackwardOperandArgs,
        scale: f32,
        visibility: BandVisibility,
    ) -> Result<(), Decline>;
}

/// A launch over one sequence of `seq` queries and keys of one head.
pub(crate) struct OneSequence {
    pub item: DualContractGradWorkItem,
    pub seq: [usize; 2],
}

impl OneSequence {
    /// The launcher of `levels` over the sequence, its planes `plane_width` units wide.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot place it.
    pub(crate) fn launcher(
        &self,
        client: &Client,
        levels: Vec<Level>,
        plane_width: u32,
    ) -> Result<Launcher, Decline> {
        let [queries, keys] = self.seq;
        let space = Space::new(&[
            (B, 1),
            (KV, 1),
            (G, self.item.group),
            (Q, queries),
            (S, keys),
            (D, self.item.head_dim),
            (DV, self.item.val_dim),
        ]);
        let partitioning = Partitioning::new(space.clone(), levels);
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(plane_width),
        };
        Launcher::new(client, partitioning, &space, grid)
    }

    /// The single stage ring of a walk along `walked`, `extent` of it a stage, its keys and values
    /// (or queries and output gradients) a row of `D` and of `DV` each, filled by its units.
    ///
    /// # Errors
    ///
    /// Where the stage, the microkernel's `window_bytes` and its bodies pass the device's shared
    /// memory.
    pub(crate) fn ring(
        &self,
        hw: &Hardware,
        walked: Dimension,
        extent: usize,
        window_bytes: usize,
        body_bytes: usize,
    ) -> Result<Pipelining, Decline> {
        let operand = |row: Dimension, width: usize| {
            StagedOperand::new(
                self.item.element,
                Space::new(&[(walked, extent), (row, width)]),
                row,
            )
        };
        let stage = [
            operand(D, self.item.head_dim),
            operand(DV, self.item.val_dim),
        ];
        let ring = Pipelining::SINGLE;
        let stage_bytes = stage
            .iter()
            .map(|operand| operand.bytes(hw, OperandSource::Direct, &StageStorage::STRIDED))
            .sum();
        let room = RingRoom {
            stage_bytes,
            budget_bytes: hw.properties.hardware.max_shared_memory_size,
        };
        let layout = RingLayout::new(room, ring, StagedOperand::ring_fill(&stage));
        if layout.bytes() + window_bytes + layout.body_count() * body_bytes
            > hw.shared_memory_budget()
        {
            return Err(Decline::Unserved {
                why: "the walk's stage holds more shared memory than the device has",
            });
        }
        Ok(ring)
    }

    /// `arg` bound along `operand`'s dimensions, one element a line.
    pub(crate) fn bound(
        &self,
        arg: TensorArg,
        operand: DualContractGradOperand,
    ) -> TileTensorLaunch {
        use DualContractGradOperand as Operand;
        let element = match operand {
            Operand::Logsumexp | Operand::RowDot => self.item.sum,
            _ => self.item.element,
        };
        TileTensorLaunch::new(arg, element, 1, TileSpec::direct(operand.dimensions()))
    }
}
