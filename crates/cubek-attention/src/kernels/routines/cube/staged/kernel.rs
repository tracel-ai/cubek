use crate::kernels::routines::cube::packed::PackedTileRoute;
use cubecl::tile::{Partitioning, Region, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::cube::CubeStagedAttentionMicrokernel;
use cubek_microkernel::attention::{AttentionVisibility, B, Q, S, VisibleKeys};

/// Every cube running the cube microkernel on its box with planes that read its stage, laid out
/// as `storage`, over the keys its rows see, and writing each row's logsumexp where the launch binds
/// one.
///
/// - `query`, `key`, `value`, `out`, `logsumexp`, `sinks`, `mask`, `distance_bias`, `len`, `keys`,
///   `scale`: as `unit_attention_kernel`'s.
/// - `query_ends`: the cumulative counts of the sequences' queries, `[b]`, where they lie end to
///   end.
/// - `queries`: the queries a sequence has, or, where they lie end to end, all of them, which caps
///   their ends.
/// - `max_q_blocks`: host-computed cap on the `Q`-blocks any single sequence can occupy.
/// - `compact`: when `true` (and `query_ends` is `Some`), the X grid axis indexes compacted
///   `(sequence, q_block)` tiles routed via `query_ends` while `Partitioning` owns `G` and `KV`.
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
    sinks: ComptimeOption<&TileTensor<'static>>,
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    query_ends: ComptimeOption<&Tensor<u32>>,
    queries: u32,
    max_q_blocks: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
    #[define(EA, ES, EV)] _elements: [ElemType; 3],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));

    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);

    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let sinks: ComptimeOption<Tile> = sinks.map(|sinks| sinks.tile(&partitioning));

    #[comptime]
    if compact {
        run_compact_staged::<EA, EV>(
            &partitioning,
            &q,
            &key,
            &value,
            &o,
            &lse,
            &sinks,
            &mask,
            &distance_bias,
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
                    &sinks,
                    &mask,
                    &distance_bias,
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
fn run_compact_staged<EA: Float, EV: Float>(
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    distance_bias: &ComptimeOption<Tile>,
    len: &Tensor<u32>,
    query_ends: &ComptimeOption<&Tensor<u32>>,
    queries: u32,
    max_q_blocks: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
) {
    let route = PackedTileRoute::from_partitioning(
        partitioning,
        query_ends,
        queries,
        max_q_blocks,
        microkernel.seq_q(),
    );
    if route.valid {
        run_routed_staged::<EA, EV>(
            partitioning,
            route,
            q,
            key,
            value,
            o,
            lse,
            sinks,
            mask,
            distance_bias,
            len,
            query_ends,
            queries,
            keys,
            scale,
            microkernel,
            storage,
            visibility,
        );
    }
}

#[cube]
fn run_routed_staged<EA: Float, EV: Float>(
    partitioning: &Partitioning,
    route: PackedTileRoute,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    distance_bias: &ComptimeOption<Tile>,
    len: &Tensor<u32>,
    query_ends: &ComptimeOption<&Tensor<u32>>,
    queries: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
) {
    for sequence in partitioning.walk().routed(B, route.sequence) {
        for head in sequence {
            for cube in head.walk().routed(Q, route.q_block) {
                run_cube_staged::<EA, EV>(
                    &cube,
                    partitioning,
                    q,
                    key,
                    value,
                    o,
                    lse,
                    sinks,
                    mask,
                    distance_bias,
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
fn run_cube_staged<EA: Float, EV: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    mask: &ComptimeOption<Tile>,
    distance_bias: &ComptimeOption<Tile>,
    len: &Tensor<u32>,
    query_ends: &ComptimeOption<&Tensor<u32>>,
    queries: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = VisibleKeys::new(len, query_ends, cube, queries, keys, mask, visibility)
        .with_distance_bias(distance_bias);
    #[comptime]
    if check_box_in_bounds {
        run_cube_staged_if_in_bounds::<EA, EV>(
            cube,
            partitioning,
            q,
            key,
            value,
            o,
            lse,
            sinks,
            &visible,
            scale,
            microkernel,
            storage,
        );
    } else {
        run_cube_staged_active::<EA, EV>(
            cube,
            partitioning,
            q,
            key,
            value,
            o,
            lse,
            sinks,
            &visible,
            scale,
            microkernel,
            storage,
        );
    }
}

#[cube]
fn run_cube_staged_if_in_bounds<EA: Float, EV: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    visible: &VisibleKeys,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
) {
    if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
        run_cube_staged_active::<EA, EV>(
            cube,
            partitioning,
            q,
            key,
            value,
            o,
            lse,
            sinks,
            visible,
            scale,
            microkernel,
            storage,
        );
    }
}

#[cube]
fn run_cube_staged_active<EA: Float, EV: Float>(
    cube: &Region,
    partitioning: &Partitioning,
    q: &Tile,
    key: &Tile,
    value: &Tile,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    visible: &VisibleKeys,
    scale: f32,
    #[comptime] microkernel: CubeStagedAttentionMicrokernel,
    #[comptime] storage: StageStorage,
) {
    let k = key.within(S, 0, visible.attended() as usize);
    let v = value.within(S, 0, visible.attended() as usize);
    let bias = visible.step_bias::<EA>(
        partitioning,
        cube,
        microkernel.seq_q(),
        microkernel.seq_kv(),
    );
    let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.seq_kv());

    microkernel.runtime().attention::<EA, EV>(
        cube,
        &o.at(cube),
        &lse.clone().map(|lse| lse.at(cube)),
        &sinks.clone().map(|sinks| sinks.at(cube)),
        &q.at(cube),
        &k.at(cube),
        &v.at(cube),
        &bias.at(cube),
        steps,
        EA::cast_from(scale),
        storage,
    );
}
