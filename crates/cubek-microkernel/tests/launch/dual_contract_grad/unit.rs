//! The unit gradient microkernels on one work item: one unit's queries of one head walked over
//! every key into their gradient, or one unit's keys walked over every query into theirs and their
//! values'. The cube's only unit runs it.

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::dual_contract::{B, G, KV, Q, S, VisibleSteps};
use cubek_microkernel::dual_contract_grad::col_grad::unit::{
    UnitColGradMicrokernel, UnitColGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::row_grad::unit::{
    UnitRowGradMicrokernel, UnitRowGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::{DualContractGradOperand, DualContractGradWorkItem};
use cubek_std::Hardware;
use cubek_std::band::BandVisibility;
use cubek_std::microkernel::Microkernel;

use super::{
    AttentionBackwardLaunch, AttentionBackwardOperandArgs, AttentionBackwardWrites, OneSequence,
};

/// The one unit a launch here holds.
const ONE_UNIT: UnitCube = UnitCube {
    plane_unit_count: 1,
    plane_count: 1,
};

/// One unit query gradient microkernel ready to launch on one unit's queries over `steps` of its
/// steps of keys.
#[derive(Debug, Clone, Copy)]
pub struct UnitQueryGradientLaunch {
    pub microkernel: UnitRowGradMicrokernel,
    pub item: DualContractGradWorkItem,
    pub seq: [usize; 2],
}

impl UnitQueryGradientLaunch {
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        item: DualContractGradWorkItem,
        settings: &UnitRowGradMicrokernelSettings,
        steps: usize,
    ) -> Result<Self, Decline> {
        let microkernel = UnitRowGradMicrokernel::best(hw, &item, settings)?;
        Ok(Self {
            seq: [microkernel.seq_q(), microkernel.seq_kv() * steps],
            microkernel,
            item,
        })
    }
}

impl AttentionBackwardLaunch for UnitQueryGradientLaunch {
    fn seq(&self) -> [usize; 2] {
        self.seq
    }

    fn writes(&self) -> AttentionBackwardWrites {
        AttentionBackwardWrites::Queries
    }

    fn launch(
        &self,
        client: &Client,
        args: AttentionBackwardOperandArgs,
        scale: f32,
        visibility: BandVisibility,
    ) -> Result<(), Decline> {
        use DualContractGradOperand as Operand;
        let sequence = OneSequence {
            item: self.item,
            seq: self.seq,
        };
        let levels = self
            .microkernel
            .tiling()
            .launch_units(&[Q, G, B, KV], ONE_UNIT)
            .build();
        let launcher = sequence.launcher(client, levels, 1)?;
        let [queries, keys] = self.seq;
        let bound = |arg, operand| sequence.bound(arg, operand);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles.
        unsafe {
            unit_query_gradient_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(args.query, Operand::Lhs),
                bound(args.key, Operand::Rhs0),
                bound(args.value, Operand::Rhs1),
                bound(args.out, Operand::Out),
                bound(args.out_gradient, Operand::OutGrad),
                bound(args.logsumexp, Operand::Logsumexp),
                bound(args.delta, Operand::RowDot),
                bound(args.query_gradient, Operand::LhsGrad),
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                self.microkernel,
                visibility,
                self.item.sum,
            );
        }
        Ok(())
    }
}

/// One unit key gradient microkernel ready to launch on one unit's keys over `steps` of its steps
/// of queries.
#[derive(Debug, Clone, Copy)]
pub struct UnitKeyGradientLaunch {
    pub microkernel: UnitColGradMicrokernel,
    pub item: DualContractGradWorkItem,
    pub seq: [usize; 2],
}

impl UnitKeyGradientLaunch {
    /// # Errors
    ///
    /// Why the device runs none.
    pub fn new(
        hw: &Hardware,
        item: DualContractGradWorkItem,
        settings: &UnitColGradMicrokernelSettings,
        steps: usize,
    ) -> Result<Self, Decline> {
        let microkernel = UnitColGradMicrokernel::best(hw, &item, settings)?;
        Ok(Self {
            seq: [microkernel.seq_q() * steps, microkernel.seq_kv()],
            microkernel,
            item,
        })
    }
}

impl AttentionBackwardLaunch for UnitKeyGradientLaunch {
    fn seq(&self) -> [usize; 2] {
        self.seq
    }

    fn writes(&self) -> AttentionBackwardWrites {
        AttentionBackwardWrites::Keys
    }

    fn launch(
        &self,
        client: &Client,
        args: AttentionBackwardOperandArgs,
        scale: f32,
        visibility: BandVisibility,
    ) -> Result<(), Decline> {
        use DualContractGradOperand as Operand;
        let sequence = OneSequence {
            item: self.item,
            seq: self.seq,
        };
        let levels = self
            .microkernel
            .tiling()
            .launch_units(&[S, B, KV], ONE_UNIT)
            .build();
        let launcher = sequence.launcher(client, levels, 1)?;
        let [queries, keys] = self.seq;
        let bound = |arg, operand| sequence.bound(arg, operand);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles.
        unsafe {
            unit_key_gradient_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                bound(args.query, Operand::Lhs),
                bound(args.key, Operand::Rhs0),
                bound(args.value, Operand::Rhs1),
                bound(args.out_gradient, Operand::OutGrad),
                bound(args.logsumexp, Operand::Logsumexp),
                bound(args.delta, Operand::RowDot),
                bound(args.key_gradient, Operand::Rhs0Grad),
                bound(args.value_gradient, Operand::Rhs1Grad),
                queries as u32,
                keys as u32,
                scale,
                launcher.partitioning_arg(),
                self.microkernel,
                visibility,
                self.item.sum,
            );
        }
        Ok(())
    }
}

/// The one unit's queries: their dot products, then their gradient over every key.
///
/// # Operands
///
/// - `query` `[b, kv, g, q, d]`, `key` `[b, kv, s, d]`, `value` `[b, kv, s, dv]`: the forward's
///   operands, read.
/// - `out`, `out_gradient` `[b, kv, g, q, dv]`: the forward's output and its gradient, read.
/// - `logsumexp` `[b, kv, g, q]`: each query's logsumexp the forward left, read.
/// - `delta` `[b, kv, g, q]`: each query's `Σ_dv out_gradient · out`, written.
/// - `query_gradient` `[b, kv, g, q, d]`: written.
/// - `queries`, `keys`: the problem's extents along `Q` and `S`, which the visibility reads.
/// - `scale`: the scale the forward multiplied the scores by.
/// - `partitioning`: the test's partitioning of the problem's space.
#[cube(launch_unchecked)]
fn unit_query_gradient_kernel<EA: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &TileTensor<'_>,
    out_gradient: &TileTensor<'_>,
    logsumexp: &TileTensor<'_>,
    delta: &mut TileTensor<'_>,
    query_gradient: &mut TileTensor<'_>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitRowGradMicrokernel,
    #[comptime] visibility: BandVisibility,
    #[define(EA)] _sum: ElemType,
) {
    let (q, k, v) = (
        query.tile(&partitioning),
        key.tile(&partitioning),
        value.tile(&partitioning),
    );
    let (o, d_o) = (out.tile(&partitioning), out_gradient.tile(&partitioning));
    let (lse, delta) = (logsumexp.tile(&partitioning), delta.tile_mut(&partitioning));
    let d_q = query_gradient.tile_mut(&partitioning);
    let visible = VisibleSteps::of_keys(keys, queries, visibility);
    let bias = visible.bias::<EA>(&partitioning);
    for unit in &partitioning {
        let steps = visible.key_steps(&unit, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().row_grad::<EA>(
            &unit,
            &d_q.at(&unit),
            &delta.at(&unit),
            &q.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &o.at(&unit),
            &d_o.at(&unit),
            &lse.at(&unit),
            &bias.at(&unit),
            steps,
            EA::cast_from(scale),
        );
    }
}

/// The one unit's keys: their gradient and their values' over every query.
///
/// # Operands
///
/// - `query` `[b, kv, g, q, d]`, `key` `[b, kv, s, d]`, `value` `[b, kv, s, dv]`: the forward's
///   operands, read.
/// - `out_gradient` `[b, kv, g, q, dv]`: the output's gradient, read.
/// - `logsumexp`, `delta` `[b, kv, g, q]`: each query's logsumexp and dot product, read.
/// - `key_gradient` `[b, kv, s, d]`, `value_gradient` `[b, kv, s, dv]`: written.
/// - `queries`, `keys`: the problem's extents along `Q` and `S`, which the visibility reads.
/// - `scale`: the scale the forward multiplied the scores by.
/// - `partitioning`: the test's partitioning of the problem's space.
#[cube(launch_unchecked)]
fn unit_key_gradient_kernel<EA: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out_gradient: &TileTensor<'_>,
    logsumexp: &TileTensor<'_>,
    delta: &TileTensor<'_>,
    key_gradient: &mut TileTensor<'_>,
    value_gradient: &mut TileTensor<'_>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitColGradMicrokernel,
    #[comptime] visibility: BandVisibility,
    #[define(EA)] _sum: ElemType,
) {
    let (q, k, v) = (
        query.tile(&partitioning),
        key.tile(&partitioning),
        value.tile(&partitioning),
    );
    let d_o = out_gradient.tile(&partitioning);
    let (lse, delta) = (logsumexp.tile(&partitioning), delta.tile(&partitioning));
    let (d_k, d_v) = (
        key_gradient.tile_mut(&partitioning),
        value_gradient.tile_mut(&partitioning),
    );
    let visible = VisibleSteps::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<EA>(&partitioning);
    for unit in &partitioning {
        let steps = visible.query_steps(&unit, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().col_grad::<EA>(
            &unit,
            &d_k.at(&unit),
            &d_v.at(&unit),
            &q.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &d_o.at(&unit),
            &lse.at(&unit),
            &delta.at(&unit),
            &bias.at(&unit),
            steps,
            EA::cast_from(scale),
        );
    }
}
