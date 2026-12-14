use cubecl::ir::ElemType;
use cubecl::tile::launch::Output;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::{AttentionVisibility, VisibleKeys};
use cubek_microkernel::attention_backward::key_gradient::hypercube::HypercubeKeyGradientMicrokernel;

/// Every cube of the launch running its keys through stages of its own: their gradient and their
/// values', and its share of the query's gradient added into `query_gradient`, which every cube
/// that sees those queries adds into.
///
/// # Operands
///
/// - `query` `[b, kv, g, q, d]`, `key` `[b, kv, s, d]`, `value` `[b, kv, s, dv]`: the forward's
///   operands, read.
/// - `out_gradient` `[b, kv, g, q, dv]`: the output's gradient, read.
/// - `logsumexp`, `delta` `[b, kv, g, q]`: each query's logsumexp and dot product, read.
/// - `key_gradient` `[b, kv, s, d]`, `value_gradient` `[b, kv, s, dv]`: written.
/// - `query_gradient` `[b, kv, g, q, d]`: an `f32` sum every cube that sees the queries adds into.
/// - `queries`, `keys`: the problem's extents along `Q` and `S`, which the visibility reads.
/// - `scale`: the scale the forward multiplied the scores by.
/// - `partitioning`: the routine's partitioning of the problem's space.
#[cube(launch_unchecked)]
pub fn hypercube_key_gradient_query_sum_kernel<EA: Float, ES: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out_gradient: &TileTensor<'_>,
    logsumexp: &TileTensor<'_>,
    delta: &TileTensor<'_>,
    key_gradient: &mut TileTensor<'_>,
    value_gradient: &mut TileTensor<'_>,
    query_gradient: &mut Output<'_, f32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, ES)] _elements: [ElemType; 2],
) {
    hypercube_key_gradient_walks::<EA, ES>(
        &query.tile(&partitioning),
        &key.tile(&partitioning),
        &value.tile(&partitioning),
        &out_gradient.tile(&partitioning),
        &logsumexp.tile(&partitioning),
        &delta.tile(&partitioning),
        &key_gradient.tile_mut(&partitioning),
        &value_gradient.tile_mut(&partitioning),
        &query_gradient.tile_mut(&partitioning),
        queries,
        keys,
        scale,
        &partitioning,
        microkernel,
        pipelining,
        visibility,
    );
}

/// [`hypercube_key_gradient_query_sum_kernel`] with the group's heads split over cubes: every cube also adds
/// its heads' part of the keys' and values' gradients into `key_gradient` and `value_gradient`,
/// which every cube of the key head's group adds into.
///
/// # Operands
///
/// - `query` `[b, kv, g, q, d]`, `key` `[b, kv, s, d]`, `value` `[b, kv, s, dv]`: the forward's
///   operands, read.
/// - `out_gradient` `[b, kv, g, q, dv]`: the output's gradient, read.
/// - `logsumexp`, `delta` `[b, kv, g, q]`: each query's logsumexp and dot product, read.
/// - `key_gradient` `[b, kv, s, d]`, `value_gradient` `[b, kv, s, dv]`: `f32` sums every cube
///   of the key head's group adds into.
/// - `query_gradient` `[b, kv, g, q, d]`: an `f32` sum every cube that sees the queries adds into.
/// - `queries`, `keys`: the problem's extents along `Q` and `S`, which the visibility reads.
/// - `scale`: the scale the forward multiplied the scores by.
/// - `partitioning`: the routine's partitioning of the problem's space.
#[cube(launch_unchecked)]
pub fn hypercube_gradient_sum_kernel<ES: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out_gradient: &TileTensor<'_>,
    logsumexp: &TileTensor<'_>,
    delta: &TileTensor<'_>,
    key_gradient: &mut Output<'_, f32>,
    value_gradient: &mut Output<'_, f32>,
    query_gradient: &mut Output<'_, f32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
    #[define(ES)] _element: ElemType,
) {
    hypercube_key_gradient_walks::<f32, ES>(
        &query.tile(&partitioning),
        &key.tile(&partitioning),
        &value.tile(&partitioning),
        &out_gradient.tile(&partitioning),
        &logsumexp.tile(&partitioning),
        &delta.tile(&partitioning),
        &key_gradient.tile_mut(&partitioning),
        &value_gradient.tile_mut(&partitioning),
        &query_gradient.tile_mut(&partitioning),
        queries,
        keys,
        scale,
        &partitioning,
        microkernel,
        pipelining,
        visibility,
    );
}

/// Every cube's walk of its keys, the gradients written into `key_gradient` and
/// `value_gradient`, and its share of the query's added into `query_gradient`.
#[cube]
fn hypercube_key_gradient_walks<EA: Float, ES: Float>(
    q: &Tile,
    k: &Tile,
    v: &Tile,
    d_o: &Tile,
    lse: &Tile,
    delta: &Tile,
    key_gradient: &Tile,
    value_gradient: &Tile,
    query_gradient: &Tile,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: &Partitioning,
    #[comptime] microkernel: HypercubeKeyGradientMicrokernel,
    #[comptime] pipelining: Pipelining,
    #[comptime] visibility: AttentionVisibility,
) {
    let visible = VisibleKeys::of_keys(keys, queries, visibility);
    let bias = visible.keys_first_bias::<EA>(partitioning);

    for cube in partitioning {
        let steps = visible.query_steps(&cube, microkernel.seq_kv(), microkernel.seq_q());

        microkernel.runtime().key_gradient::<EA, ES>(
            &cube,
            &key_gradient.at(&cube),
            &value_gradient.at(&cube),
            &query_gradient.at(&cube),
            &q.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &d_o.at(&cube),
            &lse.at(&cube),
            &delta.at(&cube),
            &bias.at(&cube),
            steps,
            EA::cast_from(scale),
            pipelining,
        );
    }
}
