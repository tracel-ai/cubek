use crate::kernels::ScoreTables;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernel;
use cubek_microkernel::attention::plane::{PackedStepReads, TileStepReads};
use cubek_microkernel::attention::{AttentionVisibility, Q};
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
    out: &mut Tensor<EO>,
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

    let run = if comptime!(query_ends.is_some()) {
        partitioning.walk().region(0).walk()
    } else {
        partitioning.walk()
    };
    let first_step = run.region(0);

    let visible = tables.visible_keys(len, &query_ends, &first_step, queries, keys, visibility);
    #[allow(clippy::collapsible_if)]
    #[comptime]
    if query_ends.is_some() {
        if first_step.origin(Q) >= visible.seq_q() as usize {
            terminate!();
        }
    }
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    if turn.cube_slot >= turn.active_cube_count {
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
    let slot_box = if comptime!(query_ends.is_some()) {
        slot_box.in_output_run(visible.first_query() as usize, visible.seq_q() as usize)
    } else {
        slot_box
    };

    merge.runtime().merge::<EA, EO, N>(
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
///   `tables`, `len`, `queries`, `keys`, `scale`: as [`hypercube_last_arrival_shuffle_attention_kernel`]'s, the keys and values
///   packed.
/// - `key_fixup`: the keys' QJL fix-up, where the cache carries one.
#[cube(launch_unchecked)]
pub fn hypercube_last_arrival_shuffle_attention_packed_kernel<EA: Float, E: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    key_fixup: ComptimeOption<&TileTensor<'static>>,
    out: &mut Tensor<E>,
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

    let run = if comptime!(query_ends.is_some()) {
        partitioning.walk().region(0).walk()
    } else {
        partitioning.walk()
    };
    let first_step = run.region(0);

    let visible = tables.visible_keys(len, &query_ends, &first_step, queries, keys, visibility);
    #[allow(clippy::collapsible_if)]
    #[comptime]
    if query_ends.is_some() {
        if first_step.origin(Q) >= visible.seq_q() as usize {
            terminate!();
        }
    }
    let turn = visible.interleaved_key_turn(
        &first_step,
        &run,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    if turn.cube_slot >= turn.active_cube_count {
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
    let slot_box = if comptime!(query_ends.is_some()) {
        slot_box.in_output_run(visible.first_query() as usize, visible.seq_q() as usize)
    } else {
        slot_box
    };

    // A packed cache is read for inference: no backward pass reads its logsumexp.
    merge.runtime().merge::<EA, E, N>(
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
