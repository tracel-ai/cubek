use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::hypercube::HypercubeUnstagedAttentionMicrokernel;
use cubek_microkernel::attention::plane::{PackedStepReads, TileStepReads};
use cubek_microkernel::attention::{AttentionVisibility, S, VisibleKeys};
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;

/// Every cube walking its run of its box over the keys its queries see, its planes reading the
/// keys and values from tiles, leaving its partial in its slot, then counting itself in at the
/// box, the last merging it ([`HypercubeSplitKeysMergeMicrokernel::merge`]), with each query's
/// logsumexp where the launch binds one, and its logit taken in once where the launch binds
/// sinks, which no partial takes. Each operand is read in its own element and widened into
/// the sum, `EA`: the query in `EQ`, the keys in `EK`, the values in `EV`; the output is written in
/// `EO`.
///
/// - `query`, `key`, `value`, `logsumexp`, `sinks`, `mask`, `distance_bias`, `len`, `queries`,
///   `keys`, `scale`: as `unit_attention_kernel`'s.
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
    sinks: ComptimeOption<&Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, EQ, EK, EV, EO)] _elements: [ElemType; 5],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let key = TileStepReads::<EK>::from_tile(&key.tile(&partitioning));
    let value = TileStepReads::<EV>::from_tile(&value.tile(&partitioning));

    // The cube level's walk: this cube's run of the steps, or pages, of keys.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let q = query.tile(&partitioning);

    let visible = VisibleKeys::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &mask,
        visibility,
    )
    .with_distance_bias(&distance_bias);
    let active_cubes = visible.active_cubes(
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    let cube_slot = first_step.origin(S) / microkernel.cube().region_keys();
    if cube_slot >= active_cubes {
        terminate!();
    }

    let steps = visible.steps(
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );

    let slot_box = microkernel
        .runtime()
        .attention_partial::<EA, EQ, N, TileStepReads<EK>, TileStepReads<EV>>(
            run,
            // The query spans no key: its box is the first step's.
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            steps,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            merge.plane().splits(),
            merge.plane().val_dim(),
        );

    merge.runtime().merge::<EA, EO, N>(
        &slot_box,
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        &sinks,
        arrivals,
        active_cubes,
    );
}

/// [`hypercube_last_arrival_shuffle_attention_kernel`] over a packed cache, its planes decoding the keys and
/// values as they read them ([`PackedStepReads`]).
///
/// - `query`, `key`, `value`, `out`, `sinks`, `slot_out`, `slot_max`, `slot_sum`, `arrivals`,
///   `mask`, `distance_bias`, `len`, `queries`, `keys`, `scale`: as
///   [`hypercube_last_arrival_shuffle_attention_kernel`]'s, the keys and values packed.
/// - `key_fixup`: the keys' QJL fix-up, where the cache carries one.
#[cube(launch_unchecked)]
pub fn hypercube_last_arrival_shuffle_attention_packed_kernel<EA: Float, E: Float, N: Size>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    key_fixup: ComptimeOption<&TileTensor<'static>>,
    out: &mut Tensor<E>,
    sinks: ComptimeOption<&Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    mask: ComptimeOption<&TileTensor<'static>>,
    distance_bias: ComptimeOption<&TileTensor<'static>>,
    len: &Tensor<u32>,
    queries: u32,
    keys: u32,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeUnstagedAttentionMicrokernel,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
    #[comptime] visibility: AttentionVisibility,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));
    let key = PackedStepReads {
        tile: key.tile(&partitioning),
        fixup: key_fixup.map(|fixup| fixup.tile(&partitioning)),
    };
    let value = PackedStepReads {
        tile: value.tile(&partitioning),
        fixup: ComptimeOption::new_None(),
    };

    // The cube level's walk: this cube's run of the steps, or pages, of keys.
    let run = partitioning.walk();
    let first_step = run.region(0);
    let q = query.tile(&partitioning);

    let visible = VisibleKeys::new(
        len,
        &ComptimeOption::new_None(),
        &first_step,
        queries,
        keys,
        &mask,
        visibility,
    )
    .with_distance_bias(&distance_bias);
    let active_cubes = visible.active_cubes(
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );
    let cube_slot = first_step.origin(S) / microkernel.cube().region_keys();
    if cube_slot >= active_cubes {
        terminate!();
    }

    let steps = visible.steps(
        &first_step,
        microkernel.cube().seq_q(),
        microkernel.cube().region_keys(),
        merge.plane().splits(),
    );

    let slot_box = microkernel
        .runtime()
        .attention_partial::<EA, E, N, PackedStepReads, PackedStepReads>(
            run,
            // The query spans no key: its box is the first step's.
            &q.at(&first_step),
            &key,
            &value,
            &visible,
            steps,
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            merge.plane().splits(),
            merge.plane().val_dim(),
        );

    // A packed cache is read for inference: no backward pass reads its logsumexp.
    merge.runtime().merge::<EA, E, N>(
        &slot_box,
        slot_out,
        slot_max,
        slot_sum,
        out,
        ComptimeOption::new_None(),
        &sinks,
        arrivals,
        active_cubes,
    );
}
