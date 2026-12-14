use crate::kernels::routines::cube::packed::PackedTileRoute;
use cubecl::tile::{Partitioning, Region, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::cube::CubeUnstagedAttentionMicrokernel;
use cubek_microkernel::attention::plane::TileStepReads;
use cubek_microkernel::attention::{AttentionVisibility, B, Q, VisibleKeys};

/// Every cube running the cube microkernel on its box with planes of shuffles, each reading its
/// keys where they lie, over the keys its rows see, and writing each row's logsumexp where the
/// launch binds one. Each operand is read in its own element and widened into the sum, `EA`:
/// the query in `EQ`, the keys in `EK`, the values in `EV`; the output is written in `EO`.
///
/// - `query`, `key`, `value`, `out`, `logsumexp`, `sinks`, `mask`, `distance_bias`, `len`,
///   `query_ends`, `queries`, `max_q_blocks`, `keys`, `scale`, `compact`: as
///   `cube_staged_attention_kernel`'s.
#[allow(
    clippy::clone_on_copy,
    reason = "cube macro expands ComptimeOption clone"
)]
#[cube(launch_unchecked)]
pub fn cube_shuffle_attention_kernel<
    EA: Float,
    EQ: Float,
    EK: Float,
    EV: Float,
    EO: Float,
    N: Size,
>(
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
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
    #[define(EA, EQ, EK, EV, EO)] _elements: [ElemType; 5],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));

    let q = query.tile(&partitioning);
    let k = TileStepReads::<EK>::from_tile(&key.tile(&partitioning));
    let v = TileStepReads::<EV>::from_tile(&value.tile(&partitioning));

    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let sinks: ComptimeOption<Tile> = sinks.map(|sinks| sinks.tile(&partitioning));

    #[comptime]
    if compact {
        run_compact_shuffle::<EA, EQ, EK, EV, EO, N>(
            &partitioning,
            &q,
            &k,
            &v,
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
            value_dim,
            visibility,
        );
    } else {
        for sequence in &partitioning {
            for cube in sequence {
                run_cube_shuffle::<EA, EQ, EK, EV, EO, N>(
                    &cube,
                    &q,
                    &k,
                    &v,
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
                    value_dim,
                    visibility,
                    comptime!(query_ends.is_some()),
                );
            }
        }
    }
}

#[cube]
fn run_compact_shuffle<EA: Float, EQ: Float, EK: Float, EV: Float, EO: Float, N: Size>(
    partitioning: &Partitioning,
    q: &Tile,
    k: &TileStepReads<EK>,
    v: &TileStepReads<EV>,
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
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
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
        run_routed_shuffle::<EA, EQ, EK, EV, EO, N>(
            partitioning,
            route,
            q,
            k,
            v,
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
            value_dim,
            visibility,
        );
    }
}

#[cube]
fn run_routed_shuffle<EA: Float, EQ: Float, EK: Float, EV: Float, EO: Float, N: Size>(
    partitioning: &Partitioning,
    route: PackedTileRoute,
    q: &Tile,
    k: &TileStepReads<EK>,
    v: &TileStepReads<EV>,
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
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
) {
    for sequence in partitioning.walk().routed(B, route.sequence) {
        for head in sequence {
            for cube in head.walk().routed(Q, route.q_block) {
                run_cube_shuffle::<EA, EQ, EK, EV, EO, N>(
                    &cube,
                    q,
                    k,
                    v,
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
                    value_dim,
                    visibility,
                    false,
                );
            }
        }
    }
}

/// Runs one shuffle attention cube, skipping empty boxes when `check_box_in_bounds` is set.
#[cube]
fn run_cube_shuffle<EA: Float, EQ: Float, EK: Float, EV: Float, EO: Float, N: Size>(
    cube: &Region,
    q: &Tile,
    k: &TileStepReads<EK>,
    v: &TileStepReads<EV>,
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
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] check_box_in_bounds: bool,
) {
    let visible = VisibleKeys::new(len, query_ends, cube, queries, keys, mask, visibility)
        .with_distance_bias(distance_bias);
    #[comptime]
    if check_box_in_bounds {
        run_cube_shuffle_if_in_bounds::<EA, EQ, EK, EV, EO, N>(
            cube,
            q,
            k,
            v,
            o,
            lse,
            sinks,
            &visible,
            scale,
            microkernel,
            value_dim,
        );
    } else {
        run_cube_shuffle_active::<EA, EQ, EK, EV, EO, N>(
            cube,
            q,
            k,
            v,
            o,
            lse,
            sinks,
            &visible,
            scale,
            microkernel,
            value_dim,
        );
    }
}

#[cube]
fn run_cube_shuffle_if_in_bounds<EA: Float, EQ: Float, EK: Float, EV: Float, EO: Float, N: Size>(
    cube: &Region,
    q: &Tile,
    k: &TileStepReads<EK>,
    v: &TileStepReads<EV>,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    visible: &VisibleKeys,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
) {
    if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
        run_cube_shuffle_active::<EA, EQ, EK, EV, EO, N>(
            cube,
            q,
            k,
            v,
            o,
            lse,
            sinks,
            visible,
            scale,
            microkernel,
            value_dim,
        );
    }
}

#[cube]
fn run_cube_shuffle_active<EA: Float, EQ: Float, EK: Float, EV: Float, EO: Float, N: Size>(
    cube: &Region,
    q: &Tile,
    k: &TileStepReads<EK>,
    v: &TileStepReads<EV>,
    o: &Tile,
    lse: &ComptimeOption<Tile>,
    sinks: &ComptimeOption<Tile>,
    visible: &VisibleKeys,
    scale: f32,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] value_dim: usize,
) {
    let steps = visible.steps(cube, microkernel.seq_q(), microkernel.region_keys(), 1usize);

    microkernel
        .runtime()
        .attention::<EA, EQ, EO, N, TileStepReads<EK>, TileStepReads<EV>>(
            cube,
            &o.at(cube),
            &lse.clone().map(|lse| lse.at(cube)),
            &sinks.clone().map(|sinks| sinks.at(cube)),
            &q.at(cube),
            k,
            v,
            visible,
            steps,
            EA::cast_from(scale),
            value_dim,
        );
}
