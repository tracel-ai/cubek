use super::CubeUnstagedAttentionMicrokernel;
use crate::attention::plane::{StepReads, StepReadsExpand};
use crate::attention::walkers::{
    PlaneShuffleAttention, row_group, split_planes_in_slots, store_plane_partials, walk_pages,
    walk_reading_ahead,
};
use crate::attention::{S, VisibleKeys};
use crate::split_keys_merge::SlotBox;
use cubecl::tile::{Region, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`CubeUnstagedAttentionMicrokernel::attention`].
#[cube]
pub fn cube_unstaged_attention_microkernel<
    EA: Float,
    E: Float,
    EO: Float,
    N: Size,
    K: StepReads<N>,
    L: StepReads<N>,
>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    steps: usize,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
) {
    let mut planes = unstaged_walk::<EA, E, N, K, L>(
        &cube.walk(),
        steps,
        query,
        key,
        value,
        visible,
        scale,
        value_dim,
        microkernel,
    );

    if microkernel.layout.planes_along_keys == 1 {
        store_plane_rows::<EA, EO, N>(&mut planes, cube, out, logsumexp);
    } else {
        merge_plane_rows::<EA, EO, N>(&mut planes, cube, out, logsumexp, value_dim, microkernel);
    }
}

/// The body of [`CubeUnstagedAttentionMicrokernel::attention_partial`]: the cube's run walked
/// with planes that read their keys where they lie (`unstaged_walk`), then each plane's partial left
/// in its slot.
#[cube]
pub fn cube_unstaged_attention_partial_microkernel<
    EA: Float,
    E: Float,
    N: Size,
    K: StepReads<N>,
    L: StepReads<N>,
>(
    run: Walk,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    steps: usize,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) -> SlotBox {
    let mut planes = unstaged_walk::<EA, E, N, K, L>(
        &run,
        steps,
        query,
        key,
        value,
        visible,
        scale,
        value_dim,
        microkernel,
    );

    // The cube's run starts at its step, or page, of the first `splits`: the cubes take them in
    // turns.
    let cube_slot = run.region(0).origin(S) / microkernel.region_keys();
    store_plane_partials::<EA, N, PlaneShuffleAttention<EA, N>>(
        &mut planes,
        &run,
        cube_slot,
        slot_out,
        slot_max,
        slot_sum,
        microkernel.layout,
        comptime!(microkernel.planes_merge_over(value_dim)),
        splits,
    )
}

/// A cube's planes over the first `steps` regions of `walk`, its steps or its pages
/// (`over_pages`), each plane reading its part of every step's keys
/// and values where they lie into its rows of one head with the plane shuffle. Returns the
/// planes' rows as the walk leaves them, for the level above to end.
///
/// `query`, which spans no key, is windowed to the cube's box; `key` and `value` are where each
/// step's lines come from ([`StepReads`]), `value_dim` elements of a value, each row seeing the
/// keys `visible` admits. The planes meet nowhere.
#[cube]
#[allow(clippy::too_many_arguments)]
fn unstaged_walk<EA: Float, E: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    walk: &Walk,
    steps: usize,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
) -> PlaneShuffleAttention<EA, N> {
    let mut planes = PlaneShuffleAttention::<EA, N>::open::<E>(
        walk,
        query,
        scale,
        key.per_tensor_scale(),
        value_dim,
        microkernel.plane,
    );

    let first_step = walk.region(0);
    let seen_by_all = visible.seen_by_all(&first_step);
    let keys = microkernel.seq_kv();

    if microkernel.page_steps.is_some() {
        walk_pages::<EA, N, K, L>(
            &mut planes,
            walk,
            steps,
            key,
            value,
            visible,
            seen_by_all,
            microkernel.seq_q(),
            keys,
        );
    } else {
        walk_reading_ahead::<EA, N, K, L>(
            &mut planes,
            walk,
            steps,
            key,
            value,
            visible,
            seen_by_all,
            keys,
        );
    }

    planes
}

/// Each plane's rows of `cube` written normalized into `out`, and each row's logsumexp where the
/// caller asks for it: one plane along the keys.
#[cube]
fn store_plane_rows<EA: Float, EO: Float, N: Size>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
) {
    planes.store_normalized::<EO>(cube, out);

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => planes.store_logsumexp(cube, logsumexp),
        ComptimeOption::None => {}
    }
}

/// The planes that split the same rows' keys meeting in slots of shared memory, each merging its
/// share of them into `out`, and into `logsumexp` where the caller asks for it.
#[cube]
fn merge_plane_rows<EA: Float, EO: Float, N: Size>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedAttentionMicrokernel,
) {
    let merge = comptime!(microkernel.planes_merge_over(value_dim));
    let layout = microkernel.layout;
    let (mut slot_out, mut slot_max, mut slot_sum) = split_planes_in_slots::<
        EA,
        N,
        PlaneShuffleAttention<EA, N>,
    >(planes, &cube.walk(), layout, merge);

    let queries = merge.queries();

    for plane in cube.planes() {
        merge.runtime().merge_rows::<EA, EO, N>(
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            &out.at(&plane),
            &logsumexp.clone().map(|logsumexp| logsumexp.at(&plane)),
            row_group(&plane, layout) * queries,
            plane.coord(S),
        );
    }
}
