use super::CubeUnstagedAttentionMicrokernel;
use crate::attention::plane::{StepReads, StepReadsExpand};
use crate::attention::walkers::{
    PlaneShuffleAttention, split_planes_in_slots, store_plane_partials,
};
use crate::attention::{G, Q, S, VisibleKeys};
use crate::split_keys_merge::SlotBox;
use cubecl::tile::layout::PageEntry;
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
        planes.store_normalized::<EO>(cube, out);

        #[comptime]
        match logsumexp {
            ComptimeOption::Some(logsumexp) => planes.store_logsumexp(cube, logsumexp),
            ComptimeOption::None => {}
        }
    } else {
        let merge = comptime!(microkernel.planes_merge_over(value_dim));
        let layout = microkernel.layout;
        let (mut slot_out, mut slot_max, mut slot_sum) = split_planes_in_slots::<
            EA,
            N,
            PlaneShuffleAttention<EA, N>,
        >(
            &mut planes, &cube.walk(), layout, merge
        );

        let queries = merge.queries();

        for plane in cube.planes() {
            let group = plane.coord(G) * layout.planes_along_queries + plane.coord(Q);
            merge.runtime().merge_rows::<EA, EO, N>(
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                &out.at(&plane),
                &logsumexp.clone().map(|logsumexp| logsumexp.at(&plane)),
                group * queries,
                plane.coord(S),
            );
        }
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

/// Walk `steps` pages of `walk`, cutting each page's keys and values once.
#[cube]
#[allow(clippy::too_many_arguments)]
fn walk_pages<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    walk: &Walk,
    steps: usize,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    seen_by_all: usize,
    #[comptime] rows: usize,
    #[comptime] keys: usize,
) {
    for p in 0..steps.min(walk.total()) {
        let page = walk.region(p);
        let (page_keys, page_values) = (key.at(&page), value.at(&page));
        step_page::<EA, N, K, L>(
            planes,
            &page,
            &page_keys,
            &page_values,
            visible,
            seen_by_all,
            rows,
            keys,
        );
    }
}

/// Walk all visible steps inside `page`, skipping per-key bounds and visibility checks when the
/// entire page lies below `seen_by_all`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn step_page<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    page: &Region,
    page_keys: &K,
    page_values: &L,
    visible: &VisibleKeys,
    seen_by_all: usize,
    #[comptime] rows: usize,
    #[comptime] keys: usize,
) {
    let in_page = page.walk();
    let page_len = in_page.total() * keys;

    if page.origin(S) + page_len <= seen_by_all {
        step_in_page::<EA, N, K, L>(
            planes,
            &in_page,
            page_keys,
            page_values,
            visible,
            in_page.total(),
            false,
        );
    } else {
        step_in_page::<EA, N, K, L>(
            planes,
            &in_page,
            page_keys,
            page_values,
            visible,
            visible.steps(page, rows, keys, 1usize).min(in_page.total()),
            true,
        );
    }
}

/// Execute `count` steps of `in_page` with `checked` bounds/visibility handling.
#[cube]
#[allow(clippy::too_many_arguments)]
fn step_in_page<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    in_page: &Walk,
    page_keys: &K,
    page_values: &L,
    visible: &VisibleKeys,
    count: usize,
    #[comptime] checked: bool,
) {
    for i in 0..count {
        step_region::<EA, N, K, L>(
            planes,
            &in_page.region(i),
            page_keys,
            page_values,
            visible,
            checked,
        );
    }
}

/// `steps` of `walk` run by `planes`, each cut with the page table entry read during the step
/// before it, so the table load overlaps that step's compute. Keys and values read one page
/// table, so the key's entry serves both.
#[cube]
#[allow(clippy::too_many_arguments)]
fn walk_reading_ahead<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    walk: &Walk,
    steps: usize,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    seen_by_all: usize,
    #[comptime] step_keys: usize,
) {
    let count = steps.min(walk.total());
    if count > 0 {
        walk_reading_ahead_nonempty::<EA, N, K, L>(
            planes,
            walk,
            count,
            key,
            value,
            visible,
            seen_by_all,
            step_keys,
        );
    }
}

/// `walk_reading_ahead` for `count > 0`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn walk_reading_ahead_nonempty<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    walk: &Walk,
    count: usize,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
    seen_by_all: usize,
    #[comptime] step_keys: usize,
) {
    let last = walk.total() - 1;
    let mut entry = plane_page_entry::<N, K>(walk, key, 0);

    for i in 0..count {
        let next = plane_page_entry::<N, K>(walk, key, (i + 1).min(last));
        let (keys, values) = (key.with_page_entry(&entry), value.with_page_entry(&entry));
        let step = walk.region(i);
        walk_step::<EA, N, K, L>(
            planes,
            &step,
            &keys,
            &values,
            visible,
            seen_by_all,
            step_keys,
        );
        entry = next;
    }
}

/// Execute one step of `walk_reading_ahead`, unchecked when all keys of `step` lie below
/// `seen_by_all`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn walk_step<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    step: &Region,
    keys: &K,
    values: &L,
    visible: &VisibleKeys,
    seen_by_all: usize,
    #[comptime] step_keys: usize,
) {
    if step.origin(S) + step_keys <= seen_by_all {
        step_region::<EA, N, K, L>(planes, step, keys, values, visible, false);
    } else {
        step_region::<EA, N, K, L>(planes, step, keys, values, visible, true);
    }
}

/// Advance `planes` across every plane region of `step`.
#[cube]
fn step_region<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
    planes: &mut PlaneShuffleAttention<EA, N>,
    step: &Region,
    keys: &K,
    values: &L,
    visible: &VisibleKeys,
    #[comptime] checked: bool,
) {
    for plane in step {
        planes.step::<K, L>(&plane, keys, values, visible, checked);
    }
}

/// The entry `key` is cut with at step `index` of `walk`, for the plane this worker runs there.
#[cube]
fn plane_page_entry<N: Size, K: StepReads<N>>(walk: &Walk, key: &K, index: usize) -> PageEntry {
    let mut entry = PageEntry::unlisted();
    for plane in walk.region(index) {
        entry = key.read_page_entry(&plane);
    }

    entry
}
