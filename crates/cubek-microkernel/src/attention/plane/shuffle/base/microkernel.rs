use crate::attention::VisibleKeys;
use crate::attention::plane::{PlaneShuffleAttentionMicrokernel, StepReads, StepReadsExpand};
use crate::attention::walkers::{PlaneShuffleAttention, walk_reading_ahead};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`PlaneShuffleAttentionMicrokernel::attention`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn plane_shuffle_attention_microkernel<
    EA: Float,
    E: Float,
    EO: Float,
    N: Size,
    K: StepReads<N>,
    L: StepReads<N>,
>(
    rows: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    steps: usize,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: PlaneShuffleAttentionMicrokernel,
) {
    let walk = rows.walk();
    let mut plane = PlaneShuffleAttention::<EA, N>::open::<E>(
        &walk,
        query,
        scale,
        key.per_tensor_scale(),
        value_dim,
        microkernel,
    );
    let seen_by_all = visible.seen_by_all(&walk.region(0));
    walk_reading_ahead::<EA, N, K, L>(
        &mut plane,
        &walk,
        steps,
        key,
        value,
        visible,
        seen_by_all,
        microkernel.seq_kv(),
    );
    plane.store_normalized::<EO>(rows, out);

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => plane.store_logsumexp(rows, logsumexp),
        ComptimeOption::None => {}
    }
}
