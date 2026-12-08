use crate::split_keys_merge::SlotBox;
use crate::split_keys_merge::hypercube::HypercubeMergeShape;
use crate::split_keys_merge::plane::plane_split_keys_merge_microkernel;
use cubecl::{self as cubecl, cube, prelude::*};

/// The cube that stored its partial of `slot_box`'s queries counting itself in at the box, and the
/// last of the box's cubes to count merging the box into `out`, and into `logsumexp` where the
/// caller asks for it, by one plane ([`plane_split_keys_merge_microkernel()`]).
///
/// `arrivals` holds a counter for every box, the head's index times the boxes along the queries
/// plus the box's, at zero; the box's last cube leaves it at zero again. The cube meets on
/// `sync_storage` before it counts, and on one `sync_cube`.
#[cube]
pub fn hypercube_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    slot_box: &SlotBox,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    arrivals: &[Atomic<u32>],
    active_cubes: usize,
    #[comptime] merge: HypercubeMergeShape,
) {
    // The partial lands at device scope before the cube counts itself in or merges alone.
    sync_storage();

    let box_queries = merge.seq_q;
    let counter = slot_box.head_index * slot_max.shape(3).div_ceil(box_queries)
        + slot_box.first_query / box_queries;

    let mut should_merge = active_cubes == 1usize;
    let mut arrived = Shared::<[u32]>::new_slice(1usize);
    if !should_merge {
        if UNIT_POS == 0 {
            arrived[0] = arrivals[counter].fetch_add(1u32);
        }

        sync_cube();

        // Uniform across the cube: only the box's last active cube merges.
        if arrived[0] as usize + 1 == active_cubes {
            // What every other active cube of the box stored is acquired before it is read.
            sync_storage();
            should_merge = true;
        }
    }

    if should_merge {
        if (UNIT_POS as usize) < merge.slots.units {
            plane_split_keys_merge_microkernel::<EA, E, N>(
                slot_out,
                slot_max,
                slot_sum,
                out,
                logsumexp,
                slot_box,
                active_cubes,
                merge.slots,
                merge.seq_q,
            );
        }

        if active_cubes > 1 && UNIT_POS == 0 {
            arrivals[counter].store(0u32);
        }
    }
}
