use cubecl::tile::Partitioning;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::{B, G, KV, Q};
use cubek_microkernel::split_keys_merge::SlotBox;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;

/// A plane for every query merging the query's slots into the output, and into the query's
/// logsumexp where the launch binds one, taking in its logit where the launch binds sinks: the
/// query, head of the group, key head and batch are the origin of the cube's region of
/// `partitioning`.
///
/// - `out`: the attention's output `[b, kv, g, q, dv]`, written.
/// - `logsumexp`: each query's logsumexp `[b, kv, g, q]`, written where bound.
/// - `sinks`: the logit each query takes in once with no value, `[b, kv, g, q]`, read where bound.
/// - `slot_out`: every slot's unnormalized output `[b, kv, g, q, splits, dv]`, read.
/// - `slot_max`: every slot's running max `[b, kv, g, q, splits]`, read.
/// - `slot_sum`: every slot's running sum, beside the max, read.
#[cube(launch_unchecked)]
pub fn plane_split_keys_merge_attention_kernel<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    sinks: ComptimeOption<&Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    partitioning: Partitioning,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    // The cube level's walk holds one region a cube: its query of one head, key head and batch.
    let cube = partitioning.walk().region(0);
    let slot_box = SlotBox::new::<EA>(
        slot_max,
        cube.origin(B),
        cube.origin(KV),
        cube.origin(G),
        cube.origin(Q),
        merge.queries(),
    );

    merge.runtime().merge::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        &sinks,
        &slot_box,
        merge.splits(),
    );
}
