use crate::kernels::ScoreTables;
use cubecl::ir::ElemType;
use cubecl::tile::{Partitioning, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::unit::UnitAttentionMicrokernel;
use cubek_microkernel::attention::{AttentionVisibility, S};

/// Every unit of the launch running its rows, and writing each row's logsumexp where the launch
/// binds one.
///
/// - `query`: the query, `[b, kv, g, q, d]`.
/// - `key`, `value`: the keys and the values, read no further than each sequence's attended length.
/// - `out`: the output, `[b, kv, g, q, dv]`.
/// - `logsumexp`: each query's logsumexp, `[b, kv, g, q]`, where the launch binds one.
/// - `sinks`: the logit each query takes in once with no value, `[b, kv, g, q]`, where the launch
///   binds them.
/// - `mask`: which keys each query does not see, `[b, kv, g, q, s]`, where the launch binds one.
/// - `distance_bias`: what each seen score takes by its key's distance before its query,
///   `[b, kv, g, q, extent]`, where the launch binds one.
/// - `len`: each sequence's attended length, `[b]`, read by stride.
/// - `queries`, `keys`: queries and keys a sequence; a length past `keys` attends as `keys`.
/// - `scale`: what each dot product is scaled by before the softmax.
#[cube(launch_unchecked)]
pub fn unit_attention_kernel<EA: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    sinks: ComptimeOption<&TileTensor<'static>>,
    tables: &ScoreTables,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitAttentionMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA)] _sum: ElemType,
) {
    let tables = tables.tile(&partitioning);

    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);

    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let sinks: ComptimeOption<Tile> = sinks.map(|sinks| sinks.tile(&partitioning));

    for unit in &partitioning {
        let visible = tables.visible_keys(
            len,
            &ComptimeOption::new_None(),
            &unit,
            queries,
            keys,
            visibility,
        );
        let k = key.within(S, 0, visible.attended() as usize);
        let v = value.within(S, 0, visible.attended() as usize);
        let bias = visible.bias::<EA>(&partitioning);
        let steps = visible.key_steps(&unit, microkernel.seq_q(), microkernel.seq_kv());

        microkernel.runtime().attention::<EA>(
            &unit,
            &o.at(&unit),
            &lse.clone().map(|lse| lse.at(&unit)),
            &sinks.clone().map(|sinks| sinks.at(&unit)),
            &q.at(&unit),
            &k.at(&unit),
            &v.at(&unit),
            &bias.at(&unit),
            steps,
            EA::cast_from(scale),
        );
    }
}
