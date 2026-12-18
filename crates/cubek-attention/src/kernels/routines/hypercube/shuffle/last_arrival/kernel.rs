use crate::kernels::ScoreTables;
use cubecl::tile::{Partitioning, Region, TileTensor, Walk};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernel;
use cubek_microkernel::attention::plane::{PackedStepReads, TileStepReads};
use cubek_microkernel::attention::{AttentionVisibility, InterleavedStepTurn, Q, VisibleKeys};
use cubek_microkernel::split_keys_merge::SlotBox;
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;

/// Every cube walking its run of its box over the keys its queries see, its planes reading the
/// keys and values from tiles, leaving its partial in its slot, then counting itself in at the
/// box, the last merging it ([`HypercubeSplitKeysMergeMicrokernel::merge`]), with each query's
/// logsumexp where the launch binds one. Each operand is read in its own element and widened into
/// the sum, `EA`: the query in `EQ`, the keys in `EK`, the values in `EV`; the output is written in
/// `EO`.
///
/// - `query`, `key`, `value`, `logsumexp`, `tables`, `len`, `queries`, `keys`,
///   `scale`: as `unit_attention_kernel`'s.
/// - `out`: the output, `[b, kv, g, q, dv]`, written by each box's last arrival.
/// - `slot_out`, `slot_max`, `slot_sum`: each cube's partial output, running max and running sum, a
///   slot for every cube sharing its box, carved from the caller's workspace
///   ([`AttentionPartialSlots`](crate::kernels::AttentionPartialSlots)).
/// - `arrivals`: a `u32` counter a box, at zero, where its cubes count themselves in.
/// - `query_ends`: when queries lie end to end, each sequence's cumulative end `[b]` in `u32`.
#[cube(launch_unchecked)]
pub fn hypercube_last_arrival_shuffle_attention_kernel<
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
    out: &mut Tensor<Vector<EO, Const<1>>>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    tables: &ScoreTables,
    len: &Tensor<u32>,
    query_ends: ComptimeOption<&Tensor<u32>>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, EQ, EK, EV, EO)] _elements: [ElemType; 5],
) {
    let tables = tables.tile(&partitioning);
    let key = TileStepReads::<EK>::from_tile(&key.tile(&partitioning));
    let value = TileStepReads::<EV>::from_tile(&value.tile(&partitioning));
    let q = query.tile(&partitioning);

    let packed_queries = comptime!(query_ends.is_some());
    let run = query_run_walk(&partitioning, packed_queries);
    let first_step = run.region(0);

    let visible = tables.visible_keys(len, &query_ends, &first_step, queries, keys, visibility);
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    if cube_is_idle(&first_step, &visible, &turn, packed_queries) {
        terminate!();
    }

    let slot_box = microkernel
        .runtime()
        .attention_partial::<EA, EQ, N, TileStepReads<EK>, TileStepReads<EV>>(
            run.range(turn.walk_start, turn.step_count),
            turn.cube_slot,
            // The query spans no key: its box is the first step's.
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            merge.plane().splits(),
            merge.plane().val_dim(),
        );
    let slot_box = output_slot_box(slot_box, &visible, packed_queries);

    merge.runtime().merge::<EA, EO, N, Const<1>>(
        &slot_box,
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        arrivals,
        turn.active_cube_count,
    );
}

/// [`hypercube_last_arrival_shuffle_attention_kernel`] over a packed cache, its planes decoding the keys and
/// values as they read them ([`PackedStepReads`]).
///
/// - `query`, `key`, `value`, `out`, `slot_out`, `slot_max`, `slot_sum`, `arrivals`,
///   `tables`, `len`, `query_ends`, `queries`, `keys`, `scale`: as [`hypercube_last_arrival_shuffle_attention_kernel`]'s, the keys and values
///   packed.
/// - `key_fixup`: the keys' QJL fix-up, where the cache carries one.
#[cube(launch_unchecked)]
pub fn hypercube_last_arrival_shuffle_attention_packed_kernel<EA: Float, E: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    key_fixup: ComptimeOption<&TileTensor<'static>>,
    out: &mut Tensor<Vector<E, Const<1>>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    tables: &ScoreTables,
    len: &Tensor<u32>,
    query_ends: ComptimeOption<&Tensor<u32>>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let tables = tables.tile(&partitioning);
    let key = PackedStepReads {
        tile: key.tile(&partitioning),
        fixup: key_fixup.map(|fixup| fixup.tile(&partitioning)),
    };
    let value = PackedStepReads {
        tile: value.tile(&partitioning),
        fixup: ComptimeOption::new_None(),
    };
    let q = query.tile(&partitioning);

    let packed_queries = comptime!(query_ends.is_some());
    let run = query_run_walk(&partitioning, packed_queries);
    let first_step = run.region(0);

    let visible = tables.visible_keys(len, &query_ends, &first_step, queries, keys, visibility);
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    if cube_is_idle(&first_step, &visible, &turn, packed_queries) {
        terminate!();
    }

    let slot_box = microkernel
        .runtime()
        .attention_partial::<EA, E, N, PackedStepReads, PackedStepReads>(
            run.range(turn.walk_start, turn.step_count),
            turn.cube_slot,
            // The query spans no key: its box is the first step's.
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            merge.plane().splits(),
            merge.plane().val_dim(),
        );
    let slot_box = output_slot_box(slot_box, &visible, packed_queries);

    // A packed cache is read for inference: no backward pass reads its logsumexp.
    merge.runtime().merge::<EA, E, N, Const<1>>(
        &slot_box,
        slot_out,
        slot_max,
        slot_sum,
        out,
        ComptimeOption::new_None(),
        arrivals,
        turn.active_cube_count,
    );
}

/// The cube's walk along `S`: one level deeper when end-to-end queries place `[B, KV, G]` in its
/// own outer cube level above `[Q, S]`.
#[cube]
fn query_run_walk(partitioning: &Partitioning, #[comptime] packed_queries: bool) -> Walk {
    if comptime!(packed_queries) {
        partitioning.walk().region(0).walk()
    } else {
        partitioning.walk()
    }
}

/// Whether this cube has no work to contribute: either its query box starts past a packed
/// sequence's run, or its split-key turn is past the active cubes for this box.
#[cube]
fn cube_is_idle(
    first_step: &Region,
    visible: &VisibleKeys,
    turn: &InterleavedStepTurn,
    #[comptime] packed_queries: bool,
) -> bool {
    let turn_idle = turn.cube_slot >= turn.active_cube_count;
    if comptime!(packed_queries) {
        first_step.origin(Q) >= visible.seq_q() as usize || turn_idle
    } else {
        turn_idle
    }
}

/// Relocates `slot_box` into the packed sequence's output run when queries lie end to end.
#[cube]
fn output_slot_box(
    slot_box: SlotBox,
    visible: &VisibleKeys,
    #[comptime] packed_queries: bool,
) -> SlotBox {
    if comptime!(packed_queries) {
        slot_box.in_output_run(visible.first_query() as usize, visible.seq_q() as usize)
    } else {
        slot_box
    }
}
