use cubecl::tile::{Partitioning, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::hypercube::HypercubeStagedAttentionMicrokernel;
use cubek_microkernel::attention::{AttentionVisibility, S, VisibleKeys};

/// Every cube walking its run of the line every box's steps lie on, end to end: for each box the
/// run touches, its part of the box's keys, with plane fragments that read its stage. A box the
/// run holds whole is written into the output as the cube routine writes one; a part of a box
/// several runs share is left in the slot of the run's place among them, and the box's last run
/// to count itself in merges them into the output
/// ([`HypercubeStagedAttentionMicrokernel::attention_shared`]). Each row's logsumexp is written where the
/// launch binds one.
///
/// The line holds every box's visible steps, each box's share capped by the maximum visible key
/// steps under the visibility ([`VisibleKeys::max_key_steps`]) across the longest sequence: the
/// steps a box's rows do not see, past a shorter sequence's keys or outside a causal or sliding
/// window, are walked by no one, so every run but the last holds the same steps whatever the keys.
/// A cube whose run is empty touches no box and leaves at once.
///
/// - `query`, `key`, `value`, `out`, `logsumexp`, `sinks`, `mask`, `distance_bias`, `len`,
///   `queries`, `keys`, `scale`: as `unit_attention_kernel`'s.
/// - `slot_out`, `slot_max`, `slot_sum`, `arrivals`: as `hypercube_last_arrival_shuffle_attention_kernel`'s.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the query and keys' stage element is defined from them at launch, which the kernel \
              is compiled for"
)]
#[cube(launch_unchecked)]
pub fn hypercube_stream_fragment_attention_kernel<EA: Float, E: Float, ES: Float, EV: Float>(
    query: &TileTensor<'_>,
    key: &TileTensor<'_>,
    value: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    logsumexp: ComptimeOption<&mut TileTensor<'static>>,
    sinks: ComptimeOption<&TileTensor<'static>>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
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
    #[comptime] microkernel: HypercubeStagedAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] visibility: AttentionVisibility,
    #[comptime] storage: StageStorage,
    #[define(EA, E, ES, EV)] _elements: [ElemType; 4],
) {
    let mask = mask.map(|mask| mask.tile(&partitioning));
    let distance_bias = distance_bias.map(|table| table.tile(&partitioning));

    let q = query.tile(&partitioning);
    let key = key.tile(&partitioning);
    let value = value.tile(&partitioning);

    let o = out.tile_mut(&partitioning);
    let lse: ComptimeOption<Tile> = logsumexp.map(|logsumexp| logsumexp.tile_mut(&partitioning));
    let sinks: ComptimeOption<Tile> = sinks.map(|sinks| sinks.tile(&partitioning));

    let keys_per_step = microkernel.cube().seq_kv();

    // The longest sequence's attended steps, a box's share of the line; one at least, so a box of
    // no key is still some run's, which leaves it empty.
    let mut longest = 1usize;

    for b in 0..len.shape(0) {
        let attended = VisibleKeys::attended_length(len, b, keys) as usize;
        longest = longest.max(VisibleKeys::max_key_steps(
            attended,
            microkernel.cube().seq_q(),
            keys_per_step,
            visibility,
        ));
    }

    let portion = partitioning.walk().portion_of(longest);

    for i in 0..portion.touched() {
        let cube = portion.region(i);
        let (from, steps) = portion.nth_steps(i);
        let (first, holders) = portion.nth_holders(i);

        let visible = VisibleKeys::new(
            len,
            &ComptimeOption::new_None(),
            &cube,
            queries,
            keys,
            &mask,
            visibility,
        )
        .with_distance_bias(&distance_bias);
        let k = key.within(S, 0, visible.attended() as usize);
        let v = value.within(S, 0, visible.attended() as usize);
        let bias = visible.step_bias::<EA>(
            &partitioning,
            &cube,
            microkernel.cube().seq_q(),
            keys_per_step,
        );

        // The run's steps of the box its rows see: none outside the window is walked.
        let taken = visible
            .key_steps(&cube, microkernel.cube().seq_q(), keys_per_step)
            .slice(from, steps);

        microkernel.runtime().attention_shared::<EA, EV, E>(
            &cube,
            taken,
            &o.at(&cube),
            &lse.clone().map(|lse| lse.at(&cube)),
            &sinks.clone().map(|sinks| sinks.at(&cube)),
            &q.at(&cube),
            &k.at(&cube),
            &v.at(&cube),
            &bias.at(&cube),
            EA::cast_from(scale),
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            portion.nth_index(i),
            portion.run() - first,
            holders,
            splits,
            storage.clone(),
        );
    }
}
