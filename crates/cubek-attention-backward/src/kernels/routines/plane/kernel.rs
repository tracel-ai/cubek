use cubecl::ir::ElemType;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::{AttentionVisibility, VisibleKeys};
use cubek_microkernel::attention_backward::delta::plane::PlaneDeltaMicrokernel;
use cubek_microkernel::attention_backward::key_gradient::plane::PlaneKeyGradientMicrokernel;
use cubek_microkernel::attention_backward::query_gradient::plane::PlaneQueryGradientMicrokernel;

/// Every plane of the launch running its queries through stages of its own: their dot product of
/// the output with its gradient, and their gradient, over the keys they see.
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
/// - `partitioning`: the routine's partitioning of the problem's space.
#[cube(launch_unchecked)]
pub fn plane_fragment_query_gradient_kernel<EA: Float, ES: Float>(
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
    #[comptime] microkernel: PlaneQueryGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
    #[comptime] visibility: AttentionVisibility,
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

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.bias::<EA>(&partitioning);

    for plane in &partitioning {
        let steps = visible.steps(&plane, microkernel.seq_q(), microkernel.seq_kv(), 1usize);

        microkernel.runtime().query_gradient::<EA, ES>(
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
            pipelining,
            planes,
        );
    }
}

/// Every plane of the launch running its keys through stages of its own: their gradient and
/// their values', over every query of the group's heads that sees them.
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
/// - `partitioning`: the routine's partitioning of the problem's space.
#[cube(launch_unchecked)]
pub fn plane_fragment_key_gradient_kernel<EA: Float, ES: Float>(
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
    #[comptime] microkernel: PlaneKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] planes: usize,
    #[comptime] visibility: AttentionVisibility,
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

    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<EA>(&partitioning);

    for plane in &partitioning {
        let first_step = visible.first_query_step(&plane, microkernel.seq_q());
        microkernel.runtime().key_gradient::<EA, ES>(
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
            first_step,
            EA::cast_from(scale),
            pipelining,
            planes,
        );
    }
}

/// Every plane of the launch writing its queries' dot product of the output with its gradient.
///
/// # Operands
///
/// - `out`, `out_gradient` `[b, kv, g, q, dv]`: the forward's output and its gradient, read.
/// - `delta` `[b, kv, g, q]`: each query's `Σ_dv out_gradient · out`, written.
/// - `partitioning`: the routine's partitioning of the problem's space.
#[cube(launch_unchecked)]
pub fn plane_delta_kernel<EA: Float>(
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
