use super::HypercubeSplitKeysMergeMicrokernel;
use crate::arrival::HypercubeArrivalGate;
use crate::split_keys_merge::SlotBox;
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`HypercubeSplitKeysMergeMicrokernel::merge`].
#[cube]
pub fn hypercube_split_keys_merge_microkernel<EA: Float, E: Float, N: Size, NO: Size>(
    slot_box: &SlotBox,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<Vector<E, NO>>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    arrivals: &[Atomic<u32>],
    active_cubes: usize,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
) {
    // When a single cube merges alone, its planes still read the partial slots written by other
    // planes of the same cube; the multi-cube path synchronizes inside `HypercubeArrivalGate`.
    if active_cubes == 1usize {
        sync_storage();
    }

    let box_queries = merge.plane.queries();
    let counter = slot_box.head_index * slot_max.shape(3).div_ceil(box_queries)
        + slot_box.first_query / box_queries;

    let gate = HypercubeArrivalGate {};
    let mut scratch = Shared::<[u32]>::new_slice(1usize);
    let should_merge = gate.arrive(arrivals, counter, active_cubes, &mut scratch);

    if should_merge {
        merge_and_reset::<EA, E, N, NO>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            slot_box,
            arrivals,
            counter,
            active_cubes,
            &gate,
            merge,
        );
    }
}

/// Merge the box across the cube's planes and reset the arrival counter when more than one cube
/// participated.
#[cube]
#[allow(
    clippy::too_many_arguments,
    reason = "forwards slot tensors, arrival gate, and comptime merge config into the merge step"
)]
fn merge_and_reset<EA: Float, E: Float, N: Size, NO: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<Vector<E, NO>>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    arrivals: &[Atomic<u32>],
    counter: usize,
    active_cubes: usize,
    gate: &HypercubeArrivalGate,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
) {
    merge_slot_box::<EA, E, N, NO>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        slot_box,
        active_cubes,
        merge,
    );
    gate.reset(arrivals, counter, active_cubes);
}

/// Merge `slot_box`'s `active_cubes` slots across all planes of the last-arriving cube, each
/// plane handling its strided share of the box's queries.
#[cube]
fn merge_slot_box<EA: Float, E: Float, N: Size, NO: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<Vector<E, NO>>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    active_cubes: usize,
    #[comptime] merge: HypercubeSplitKeysMergeMicrokernel,
) {
    let plane_index = (UNIT_POS as usize) / merge.plane.units();
    let plane_count = (CUBE_DIM as usize) / merge.plane.units();
    if plane_index < plane_count && plane_index < merge.plane.queries() {
        merge.plane.runtime().merge_strided::<EA, E, N, NO>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            slot_box,
            active_cubes,
            plane_index,
            plane_count,
        );
    }
}
