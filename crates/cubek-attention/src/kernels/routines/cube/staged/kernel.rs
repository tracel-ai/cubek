use crate::kernels::routines::cube::packed::route_packed_tile;
use cubecl::tile::{Partitioning, Region, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::cube::{
    CubeAttentionMicrokernel, cube_staged_attention_microkernel,
};
use cubek_microkernel::attention::{AttentionVisibility, B, G, KV, Q, S, VisibleKeys};

/// Every cube running the cube microkernel on its box with planes that read its stage, laid out
/// as `storage`, over the keys its rows see, and writing each row's logsumexp where the launch binds
/// one.
///
/// - `query`, `key`, `value`, `out`, `logsumexp`, `mask`, `len`, `keys`, `scale`: as
///   `unit_attention_kernel`'s.
/// - `query_ends`: the cumulative counts of the sequences' queries, `[b]`, where they lie end to
///   end.
/// - `queries`: the queries a sequence has, or, where they lie end to end, all of them, which caps
///   their ends.
/// - `longest`: the longest single sequence's query count (`problem.seq_q`), bounding each
///   sequence's tiles along `Q`.
/// - `compact`: when `true` (and `query_ends` is `Some`), `CUBE_POS_X` indexes the compacted
///   `(sequence, q_block)` tiles routed via `query_ends`, `CUBE_POS_Y` indexes head-group tiles,
///   and `CUBE_POS_Z` indexes key/value heads.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::clone_on_copy,
    reason = "the query and keys' stage element is defined from them at launch, which the kernel \
              is compiled for; cube macro expands ComptimeOption clone"
)]
#[cube(launch_unchecked)]
pub fn cube_staged_attention_kernel<EA: Float, ES: Float, EV: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    mask: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    query_ends: ComptimeOption<&Tensor<u32>>,
    queries: u32,
    max_q_blocks: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
    #[define(EA, ES, EV)] _elements: [ElemType; 3],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));

    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);

    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));

    #[comptime]
    if compact {
        run_compact_staged::<EA, EV>(
            &partitioning,
            &q,
            &key,
            &value,
            &o,
            &lse,
            &mask,
            len,
            &query_ends,
            queries,
            max_q_blocks,
            keys,
            scale,
            microkernel,
            storage,
            visibility,
        );
    } else {
        for sequence in &partitioning {
            for cube in sequence {
                run_cube_staged::<EA, EV>(
                    &cube,
                    &partitioning,
                    &q,
                    &key,
                    &value,
                    &o,
                    &lse,
                    &mask,
                    len,
                    &query_ends,
                    queries,
                    keys,
                    scale,
                    microkernel,
                    storage.clone(),
                    visibility,
                    comptime!(query_ends.is_some()),
                );
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments, clippy::clone_on_copy)]
fn run_compact_staged<EA: Float, EV: Float>(
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    len: &Tensor<u32>,
    query_ends: &ComptimeOption<&Tensor<u32>>,
    queries: u32,
    max_q_blocks: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
) {
    #[comptime]
    let ends = match query_ends.clone() {
        ComptimeOption::Some(ends) => ends,
        ComptimeOption::None => {
            comptime!(panic!("compact packed-query launch requires query_ends"))
        }
    };
    let last_first = comptime!(
        partitioning
            .levels()
            .iter()
            .any(|level| level.is_reversed(Q))
    );
    let route = route_packed_tile(ends, queries, max_q_blocks, microkernel.seq_q(), last_first);
    if route.valid {
        let g_block = CUBE_POS_Y as usize;
        let kv_head = CUBE_POS_Z as usize;
        for sequence in partitioning
            .walk()
            .routed(B, route.sequence)
            .routed(KV, kv_head)
        {
            for cube in sequence.walk().routed(Q, route.q_block).routed(G, g_block) {
                run_cube_staged::<EA, EV>(
                    &cube,
                    partitioning,
                    q,
                    key,
                    value,
                    o,
                    lse,
                    mask,
                    len,
                    query_ends,
                    queries,
                    keys,
                    scale,
                    microkernel,
                    storage.clone(),
                    visibility,
                    false,
                );
            }
        }
    }
}

/// Runs one staged attention cube, skipping empty boxes when `check_box_in_bounds` is set.
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_cube_staged<EA: Float, EV: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    len: &Tensor<u32>,
    query_ends: &ComptimeOption<&Tensor<u32>>,
    queries: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = VisibleKeys::new(len, query_ends, cube, queries, keys, mask, visibility);
    #[comptime]
    if check_box_in_bounds {
        if u32::cast_from(cube.origin(Q)) < visible.seq_q {
            run_cube_staged_active::<EA, EV>(
                cube,
                partitioning,
                q,
                key,
                value,
                o,
                lse,
                &visible,
                scale,
                microkernel,
                storage,
            );
        }
    } else {
        run_cube_staged_active::<EA, EV>(
            cube,
            partitioning,
            q,
            key,
            value,
            o,
            lse,
            &visible,
            scale,
            microkernel,
            storage,
        );
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn run_cube_staged_active<EA: Float, EV: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    visible: &VisibleKeys,
    scale: f32,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] storage: StageStorage,
) {
    let k = key.within(S, 0, visible.attended as usize);
    let v = value.within(S, 0, visible.attended as usize);
    let bias = visible.step_bias::<EA>(partitioning, cube);
    let steps = visible.steps(cube, microkernel.seq_q(), microkernel.seq_kv(), 1usize);

    cube_staged_attention_microkernel::<EA, EV>(
        cube,
        &o.at(cube),
        &lse.clone().map(|lse| lse.at(cube)),
        &q.at(cube),
        &k.at(cube),
        &v.at(cube),
        &bias.at(cube),
        steps,
        EA::cast_from(scale),
        microkernel,
        storage,
    );
}
