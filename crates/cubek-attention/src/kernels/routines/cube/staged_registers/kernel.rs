use crate::kernels::{ScoreTables, ScoreTiles};
use cubecl::tile::{Partitioning, Region, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_compose::PackedTileRoute;
use cubek_microkernel::attention::cube::CubeStagedRegistersAttentionMicrokernel;
use cubek_microkernel::attention::{AttentionVisibility, B, Q, S};

/// The operands of one launch as its cubes read them, windowed to no box yet.
#[derive(CubeType)]
struct CubeOperands {
    query: Tile,
    key: Tile,
    value: Tile,
    out: Tile,
    logsumexp: ComptimeOption<Tile>,
    tables: ScoreTiles,
}

/// Every cube running the cube microkernel on its box, its units contracting the stages they fill,
/// laid out as `storage`, over the keys its rows see, and writing each row's logsumexp where the
/// launch binds one.
///
/// - `query`, `key`, `value`, `out`, `logsumexp`, `tables`, `len`, `keys`,
///   `scale`: as `unit_attention_kernel`'s.
/// - `query_ends`, `queries`, `max_q_blocks`, `compact`: as `cube_staged_attention_kernel`'s.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::clone_on_copy,
    reason = "the elements the operands are read in are defined at launch, which the kernel is \
              compiled for; cube macro expands ComptimeOption clone"
)]
#[cube(launch_unchecked)]
pub fn cube_staged_registers_attention_kernel<EA: Float, EQ: Float, EK: Float, EV: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    tables: &ScoreTables,
    len: &Tensor<u32>,
    query_ends: ComptimeOption<&Tensor<u32>>,
    queries: u32,
    max_q_blocks: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeStagedRegistersAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] compact: bool,
    #[define(EA, EQ, EK, EV)] _elements: [ElemType; 4],
) {
    let operands = CubeOperands {
        query: query.tile(&partitioning),
        key: key.tile(&partitioning),
        value: value.tile(&partitioning),
        out: out.tile_mut(&partitioning),
        logsumexp: logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning)),
        tables: tables.tile(&partitioning),
    };

    #[comptime]
    if compact {
        let route = PackedTileRoute::from_partitioning(
            &partitioning,
            &query_ends,
            queries,
            max_q_blocks,
            microkernel.seq_q(),
        );
        if route.valid {
            for sequence in partitioning.walk().routed(B, route.sequence) {
                for head in sequence {
                    for cube in head.walk().routed(Q, route.q_block) {
                        run_cube::<EA>(
                            &cube,
                            &operands,
                            len,
                            &query_ends,
                            queries,
                            keys,
                            scale,
                            microkernel,
                            storage.clone(),
                            visibility,
                        );
                    }
                }
            }
        }
    } else {
        for sequence in &partitioning {
            for cube in sequence {
                run_cube::<EA>(
                    &cube,
                    &operands,
                    len,
                    &query_ends,
                    queries,
                    keys,
                    scale,
                    microkernel,
                    storage.clone(),
                    visibility,
                );
            }
        }
    }
}

/// One cube's box, where it holds a query: queries end to end leave the boxes past a sequence's run
/// empty.
#[cube]
fn run_cube<EA: Float>(
    cube: &Region,
    operands: &CubeOperands,
    len: &Tensor<u32>,
    query_ends: &ComptimeOption<&Tensor<u32>>,
    queries: u32,
    keys: u32,
    scale: f32,
    #[comptime] microkernel: CubeStagedRegistersAttentionMicrokernel,
    #[comptime] storage: StageStorage,
    #[comptime] visibility: AttentionVisibility,
) {
    let visible = operands
        .tables
        .visible_keys(len, query_ends, cube, queries, keys, visibility);

    if u32::cast_from(cube.origin(Q)) < visible.seq_q() {
        let attended = visible.attended() as usize;
        let steps = visible.key_steps(cube, microkernel.seq_q(), microkernel.seq_kv());

        microkernel.runtime().attention::<EA>(
            cube,
            &operands.out.at(cube),
            &operands
                .logsumexp
                .clone()
                .map(|logsumexp| logsumexp.at(cube)),
            &operands.query.at(cube),
            &operands.key.within(S, 0, attended).at(cube),
            &operands.value.within(S, 0, attended).at(cube),
            &visible,
            steps,
            EA::cast_from(scale),
            storage,
        );
    }
}
