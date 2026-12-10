use crate::split_keys_merge::SlotBox;
use crate::split_keys_merge::hypercube::HypercubeMergeShape;
use crate::split_keys_merge::plane::plane_strided_split_keys_merge_microkernel;
use cubecl::{self as cubecl, cube, prelude::*};

/// The cube that stored its partial of `slot_box`'s queries counting itself in at the box, and the
/// last of the box's cubes to count merging the box into `out`, and into `logsumexp` where the
/// caller asks for it, across its planes.
///
/// # Assumptions
///
/// - `1 <= active_cubes <= merge.cubes` and `active_cubes <= merge.slots.splits`.
/// - Exactly `active_cubes` cubes of `slot_box`'s box call this microkernel after writing slots
///   `0..active_cubes`, with the same `active_cubes` value across every cube of the box.
/// - `arrivals` holds one counter per box, indexed by `slot_box.head_index * boxes_along_q +
///   slot_box.first_query / merge.seq_q`, initialized to zero before the launch.
/// - `CUBE_DIM >= merge.slots.units`, where `merge.slots.units` equals the hardware plane width
///   (`PLANE_DIM`); the `CUBE_DIM / merge.slots.units` full planes participate uniformly in the
///   merge and any trailing partial-plane units remain idle.
/// - `sinks`, when present, is laid out `[b, kv, g, q]` like `logsumexp`.
///
/// # Guarantees
///
/// - When `active_cubes == 1`, `arrivals` is untouched and the calling cube merges slot `0` into
///   `out` (and `logsumexp` if present) across its planes.
/// - When `active_cubes > 1`, the last cube to arrive merges slots `0..active_cubes` across its
///   planes (each plane handling its strided share of queries) and resets its `arrivals` counter
///   to zero.
/// - Where there are `sinks`, one logit a query with no value, each query's logit is taken in
///   once, and a query that saw nothing writes zero with its logit as its logsumexp.
#[cube]
pub fn hypercube_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    slot_box: &SlotBox,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    arrivals: &[Atomic<u32>],
    active_cubes: usize,
    #[comptime] merge: HypercubeMergeShape,
) {
    // The partial lands at device scope before the cube counts itself in or merges alone.
    sync_storage();

    let box_queries = merge.seq_q;
    let counter = slot_box.head_index * slot_max.shape(3).div_ceil(box_queries)
        + slot_box.first_query / box_queries;

    let should_merge = is_last_arrival(arrivals, counter, active_cubes);

    if should_merge {
        merge_and_reset::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            sinks,
            slot_box,
            arrivals,
            counter,
            active_cubes,
            merge,
        );
    }
}

/// Whether this cube is the sole active cube or the `active_cubes`-th cube to arrive at `counter`.
#[cube]
fn is_last_arrival(arrivals: &[Atomic<u32>], counter: usize, active_cubes: usize) -> bool {
    if active_cubes == 1usize {
        true
    } else {
        arrives_last(arrivals, counter, active_cubes)
    }
}

/// Merge the box across the cube's planes and reset the arrival counter when more than one cube
/// participated.
#[cube]
fn merge_and_reset<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    arrivals: &[Atomic<u32>],
    counter: usize,
    active_cubes: usize,
    #[comptime] merge: HypercubeMergeShape,
) {
    merge_slot_box::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        sinks,
        slot_box,
        active_cubes,
        merge,
    );
    reset_arrival_counter(arrivals, counter, active_cubes);
}

/// Count this cube in at `arrivals[counter]`, returning whether it is the `active_cubes`-th cube
/// to arrive and acquiring all prior cubes' global slot writes when so.
#[cube]
fn arrives_last(arrivals: &[Atomic<u32>], counter: usize, active_cubes: usize) -> bool {
    let mut arrived = Shared::<[u32]>::new_slice(1usize);
    record_arrival(arrivals, counter, &mut arrived);
    sync_cube();

    let is_last = arrived[0] as usize + 1 == active_cubes;
    if is_last {
        // What every other active cube of the box stored is acquired before it is read.
        sync_storage();
    }
    is_last
}

/// Atomically increment `arrivals[counter]` on unit 0 and broadcast the prior count via `arrived`.
#[cube]
fn record_arrival(arrivals: &[Atomic<u32>], counter: usize, arrived: &mut Shared<[u32]>) {
    if UNIT_POS == 0 {
        arrived[0] = arrivals[counter].fetch_add(1u32);
    }
}

/// Merge `slot_box`'s `active_cubes` slots across all planes of the last-arriving cube, each
/// plane handling its strided share of the box's queries.
#[cube]
fn merge_slot_box<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: &ComptimeOption<&Tensor<EA>>,
    slot_box: &SlotBox,
    active_cubes: usize,
    #[comptime] merge: HypercubeMergeShape,
) {
    let plane_index = (UNIT_POS as usize) / merge.slots.units;
    let plane_count = (CUBE_DIM as usize) / merge.slots.units;
    if plane_index < plane_count && plane_index < merge.seq_q {
        plane_strided_split_keys_merge_microkernel::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            sinks,
            slot_box,
            active_cubes,
            plane_index,
            plane_count,
            merge.slots,
            merge.seq_q,
        );
    }
}

/// Reset `arrivals[counter]` to zero on unit 0 when more than one cube participated.
#[cube]
fn reset_arrival_counter(arrivals: &[Atomic<u32>], counter: usize, active_cubes: usize) {
    if active_cubes > 1 && UNIT_POS == 0 {
        arrivals[counter].store(0u32);
    }
}
