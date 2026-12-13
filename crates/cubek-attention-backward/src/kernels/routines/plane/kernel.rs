use cubecl::ir::ElemType;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::{AttentionVisibility, VisibleKeys};
use cubek_microkernel::attention_backward::delta::plane::plane_delta_microkernel;
use cubek_microkernel::attention_backward::key_gradient::plane::{
    PlaneKeyGradientMicrokernel, plane_fragment_key_gradient_microkernel,
};
use cubek_microkernel::attention_backward::query_gradient::plane::{
    PlaneQueryGradientMicrokernel, plane_fragment_query_gradient_microkernel,
};

/// Every plane of the launch running its queries through stages of its own: their dot product of
/// the output with its gradient, and their gradient, over the keys they see.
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
        let steps = visible.key_steps(&plane, microkernel.seq_q(), microkernel.seq_kv());

        plane_fragment_query_gradient_microkernel::<EA, ES>(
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
            microkernel,
            pipelining,
            planes,
        );
    }
}

/// Every plane of the launch running its keys through stages of its own: their gradient and
/// their values', over every query of the group's heads that sees them.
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
        let steps = visible.query_steps(&plane, microkernel.seq_kv(), microkernel.seq_q());
        plane_fragment_key_gradient_microkernel::<EA, ES>(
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
            microkernel,
            pipelining,
            planes,
        );
    }
}

/// Every plane of the launch writing its queries' dot product of the output with its gradient.
#[cube(launch_unchecked)]
pub fn plane_delta_kernel<EA: Float>(
    out: &TileTensor<'_>,
    out_gradient: &TileTensor<'_>,
    delta: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[define(EA)] _sum: ElemType,
) {
    let (o, d_o) = (out.tile(&partitioning), out_gradient.tile(&partitioning));
    let delta = delta.tile_mut(&partitioning);

    for plane in &partitioning {
        plane_delta_microkernel::<EA>(&plane, &delta.at(&plane), &d_o.at(&plane), &o.at(&plane));
    }
}
