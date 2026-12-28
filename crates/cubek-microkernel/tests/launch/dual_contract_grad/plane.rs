//! The plane gradient microkernels on one work item: one plane's queries of one head walked over
//! every key, a stage of keys at a time, into their gradient; or one plane's keys walked over every
//! query into theirs and their values'.

use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::dual_contract::{B, G, KV, Q, S, VisibleSteps};
use cubek_microkernel::dual_contract_grad::col_grad::plane::{
    PlaneColGradMicrokernel, PlaneColGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::row_grad::plane::{
    PlaneRowGradMicrokernel, PlaneRowGradMicrokernelSettings,
};
use cubek_microkernel::dual_contract_grad::{DualContractGradOperand, DualContractGradWorkItem};
use cubek_std::Hardware;
use cubek_std::band::BandVisibility;
use cubek_std::microkernel::Microkernel;

use super::{
    AttentionBackwardLaunch, AttentionBackwardOperandArgs, AttentionBackwardWrites, OneSequence,
};

/// One plane query gradient microkernel ready to launch on one plane's queries over `steps` of
/// its stages of keys.
#[derive(Debug, Clone, Copy)]
pub struct PlaneQueryGradientLaunch {
    pub microkernel: PlaneRowGradMicrokernel,
    pub item: DualContractGradWorkItem,
    pub seq: [usize; 2],
    ring: Pipelining,
    plane_width: u32,
}

impl PlaneQueryGradientLaunch {
    /// # Errors
    ///
    /// Why the device runs none, or cannot hold its stage.
    pub fn new(
        hw: &Hardware,
        item: DualContractGradWorkItem,
        settings: &PlaneRowGradMicrokernelSettings,
        steps: usize,
    ) -> Result<Self, Decline> {
        let microkernel = PlaneRowGradMicrokernel::best(hw, &item, settings)?;
        let plane_width = hw.plane_dim()?;
        let seq = [microkernel.seq_q(), microkernel.seq_kv() * steps];
        let ring = OneSequence { item, seq }.ring(
            hw,
            S,
            microkernel.seq_kv(),
            microkernel.window_bytes(&item),
            0,
        )?;
        Ok(Self {
            microkernel,
            item,
            seq,
            ring,
            plane_width,
        })
    }
}

impl AttentionBackwardLaunch for PlaneQueryGradientLaunch {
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
            .launch_planes(
                &[Q, G, B, KV],
                PlaneOrder::new(&[(Q, 1)], CubeOrder::RowMajor),
            )
            .build();
        let launcher = sequence.launcher(client, levels, self.plane_width)?;
        let [queries, keys] = self.seq;
        let bound = |arg, operand| sequence.bound(arg, operand);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is its stage.
        unsafe {
            plane_query_gradient_kernel::launch_unchecked(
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
                self.ring,
                visibility,
                [self.item.sum, self.item.element],
            );
        }
        Ok(())
    }
}

/// One plane key gradient microkernel ready to launch on one plane's keys over `steps` of its
/// stages of queries.
#[derive(Debug, Clone, Copy)]
pub struct PlaneKeyGradientLaunch {
    pub microkernel: PlaneColGradMicrokernel,
    pub item: DualContractGradWorkItem,
    pub seq: [usize; 2],
    ring: Pipelining,
    plane_width: u32,
}

impl PlaneKeyGradientLaunch {
    /// # Errors
    ///
    /// Why the device runs none, or cannot hold its stage.
    pub fn new(
        hw: &Hardware,
        item: DualContractGradWorkItem,
        settings: &PlaneColGradMicrokernelSettings,
        steps: usize,
    ) -> Result<Self, Decline> {
        let microkernel = PlaneColGradMicrokernel::best(hw, &item, settings)?;
        let plane_width = hw.plane_dim()?;
        let seq = [microkernel.seq_q() * steps, microkernel.seq_kv()];
        let ring = OneSequence { item, seq }.ring(
            hw,
            Q,
            microkernel.seq_q(),
            microkernel.window_bytes(&item),
            0,
        )?;
        Ok(Self {
            microkernel,
            item,
            seq,
            ring,
            plane_width,
        })
    }
}

impl AttentionBackwardLaunch for PlaneKeyGradientLaunch {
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
            .launch_planes(&[S, B, KV], PlaneOrder::new(&[(S, 1)], CubeOrder::RowMajor))
            .build();
        let launcher = sequence.launcher(client, levels, self.plane_width)?;
        let [queries, keys] = self.seq;
        let bound = |arg, operand| sequence.bound(arg, operand);
        // SAFETY: every operand is bound through the launcher at the problem's own extents, and
        // the kernel indexes no buffer but through its tiles; its shared memory is its stage.
        unsafe {
            plane_key_gradient_kernel::launch_unchecked(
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
                self.ring,
                visibility,
                [self.item.sum, self.item.element],
            );
        }
        Ok(())
    }
}

/// The one plane's queries: their dot products, then their gradient over every key.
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
fn plane_query_gradient_kernel<EA: Float, ES: Float>(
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
    #[comptime] microkernel: PlaneRowGradMicrokernel,
    #[comptime] ring: Pipelining,
    #[comptime] visibility: BandVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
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
    for plane in &partitioning {
        let steps = visible.key_steps(&plane, microkernel.seq_q(), microkernel.seq_kv());
        microkernel.runtime().row_grad::<EA, ES>(
            &plane,
            &d_q.at(&plane),
            &delta.at(&plane),
            &q.at(&plane),
            &k.at(&plane),
            &v.at(&plane),
            &o.at(&plane),
            &d_o.at(&plane),
            &lse.at(&plane),
            &bias.at(&plane),
            steps,
            EA::cast_from(scale),
            ring,
            1usize,
        );
    }
}

/// The one plane's keys: their gradient and their values' over every query.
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
fn plane_key_gradient_kernel<EA: Float, ES: Float>(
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
    #[comptime] microkernel: PlaneColGradMicrokernel,
    #[comptime] ring: Pipelining,
    #[comptime] visibility: BandVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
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
    for plane in &partitioning {
        let steps = visible.query_steps(&plane, microkernel.seq_kv(), microkernel.seq_q());
        microkernel.runtime().col_grad::<EA, ES>(
            &plane,
            &d_k.at(&plane),
            &d_v.at(&plane),
            &q.at(&plane),
            &k.at(&plane),
            &v.at(&plane),
            &d_o.at(&plane),
            &lse.at(&plane),
            &delta.at(&plane),
            &bias.at(&plane),
            steps,
            EA::cast_from(scale),
            ring,
            1usize,
        );
    }
}
