use crate::kernels::ScoreTables;
use cubecl::tile::{Partitioning, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::dual_contract::S;
use cubek_microkernel::dual_contract::hypercube::HypercubeStagedDualContractMicrokernel;
use cubek_std::band::BandVisibility as AttentionVisibility;

/// Every cube walking its interleaved run of its box with plane fragments that read its stage,
/// over the keys its queries see, then writing directly to `out` when a single active cube owns
/// the box or merging on the last arrival
/// ([`HypercubeStagedDualContractMicrokernel::attention_last_arrival`]). Inactive cubes past the
/// box's active cube count terminate immediately.
///
/// - `query`, `key`, `value`, `out`, `logsumexp`, `tables`, `len`, `queries`, `keys`, `scale`: as
///   `unit_attention_kernel`'s.
/// - `slot_out`, `slot_max`, `slot_sum`, `arrivals`: as
///   `hypercube_last_arrival_shuffle_attention_kernel`'s.
/// - `cubes`: the cubes that split each box's keys, a slot each.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the query and keys' stage element is defined from them at launch, which the kernel \
              is compiled for"
)]
#[cube(launch_unchecked)]
pub fn hypercube_last_arrival_fragment_attention_kernel<
    EA: Float,
    E: Float,
    ES: Float,
    EV: Float,
    N: Size,
>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    tables: &ScoreTables,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeStagedDualContractMicrokernel,
    #[comptime] cubes: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
    #[define(EA, E, ES, EV)] _elements: [ElemType; 4],
) {
    let tables = tables.tile(&partitioning);

    let run = partitioning.walk();
    let first_step = run.region(0);
    let visible = tables.visible_keys(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        visibility,
    );

    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
        cubes,
    );
    if turn.cube_slot >= turn.active_cube_count {
        terminate!();
    }

    let q = query.tile(&partitioning);
    let k = key
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let v = value
        .tile(&partitioning)
        .within(S, 0, visible.attended() as usize);
    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let bias = visible.step_bias::<EA>(
        &partitioning,
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().seq_kv(),
    );

    // The query, output, and logsumexp span no key: their box is the first step's.
    microkernel
        .runtime()
        .dual_contract_last_arrival::<EA, EV, E, N>(
            &partitioning,
            &o.at(&first_step),
            &lse.map(|lse| lse.at(&first_step)),
            &q.at(&first_step),
            &k,
            &v,
            &bias,
            turn,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            cubes,
            storage,
        );
}
