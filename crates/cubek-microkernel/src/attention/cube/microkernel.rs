use super::base::CubeAttentionMicrokernel;
use super::plane::{CubeAttentionPlane, CubePlaneLayout};
use crate::attention::plane::{
    FragmentPartialScratch, PlaneFragmentAttention, PlaneShuffleAttention, StepReads,
    StepReadsExpand, query_for_planes,
};
use crate::attention::{B, DV, G, KV, Q, S, StepBias, VisibleKeys};
use crate::split_keys_merge::plane::{
    plane_merge_rows_microkernel, plane_merge_rows_partial_microkernel,
    plane_merge_slot_rows_microkernel,
};
use crate::split_keys_merge::{SlotBox, SlotShape};
use cubecl::tile::layout::PageEntry;
use cubecl::tile::stage::OperandPair;
use cubecl::tile::{Partitioning, Region, StageStorage, Stages, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The single slot reused by the unpipelined trailing masked walk.
const TAIL_SLOT: usize = 0;

/// A cube's slice of a staged walk over keys: which steps of the walk it takes and how those steps
/// map back to global key steps for unmasked-prefix accounting.
#[derive(CubeType, Clone, Copy)]
struct StepRun {
    pub walk_start: usize,
    pub first_step: usize,
    pub step_count: usize,
    #[cube(comptime)]
    pub region_key_count: usize,
    #[cube(comptime)]
    pub turn_count: usize,
}

#[cube]
impl StepRun {
    /// One cube walking the first `step_count` consecutive steps of its box.
    fn cube(step_count: usize, #[comptime] region_key_count: usize) -> Self {
        StepRun {
            walk_start: 0usize.runtime(),
            first_step: 0usize.runtime(),
            step_count,
            region_key_count,
            turn_count: 1usize,
        }
    }

    /// One cube of `turn_count` cubes taking steps in turns starting at global step `first_step`.
    fn interleaved(
        first_step: usize,
        step_count: usize,
        #[comptime] region_key_count: usize,
        #[comptime] turn_count: usize,
    ) -> Self {
        StepRun {
            walk_start: 0usize.runtime(),
            first_step,
            step_count,
            region_key_count,
            turn_count,
        }
    }

    /// One cube walking `step_count` consecutive steps starting at step `first_step`.
    fn slice(first_step: usize, step_count: usize, #[comptime] region_key_count: usize) -> Self {
        StepRun {
            walk_start: first_step,
            first_step,
            step_count,
            region_key_count,
            turn_count: 1usize,
        }
    }
}

/// One cube's box: its keys and values walked with planes that read its stage
/// (`staged_walk`), then each plane's rows normalized and drained into the cube's
/// output, which sums the planes that split the same rows' keys, and each row's logsumexp written
/// where the caller asks for it.
///
/// `cube` is the region the cube owns, its walk the stages of keys, of which it takes the first
/// `steps`, each held as `storage`; `out`, `logsumexp`, `query`, `key`, `value` and `bias` are
/// windowed to it.
///
/// # Assumptions
///
/// `microkernel.plane` is [`CubeAttentionPlane::Fragment`], all units in the cube execute
/// uniformly, and `steps <= cube.walk().total()`.
///
/// # Guarantees
///
/// Writes every plane's normalized output rows into `out` and, when `logsumexp` is `Some`, each
/// row's logsumexp into `logsumexp`.
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Shuffle`].
#[cube]
pub fn cube_staged_attention_microkernel<EA: Float, EV: Float>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    steps: usize,
    scale: EA,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] storage: StageStorage,
) {
    // The keys and values are cut to the attended keys from the first: every stage but the walk's
    // last lies inside them, and fills unchecked.
    let mut planes = CubeAttentionMicrokernel::staged_walk::<EA, EV>(
        || cube.walk().over_run(S),
        StepRun::cube(steps, microkernel.seq_kv()),
        out,
        query,
        key,
        value,
        bias,
        scale,
        microkernel,
        storage,
    );

    store_box_rows(&mut planes, cube, out, logsumexp);
}

/// One cube's box, its planes reading their keys and values where they lie
/// (`unstaged_walk`), then each plane's rows normalized and written into the cube's output.
/// Planes that split the same rows' keys leave their rows in slots of shared memory instead
/// (`split_planes_in_slots`), and each merges its share of them into the output
/// (`plane_merge_rows_microkernel`).
///
/// Each row's logsumexp is written where the caller asks for it, by the plane that writes the row.
///
/// `cube` is the region the cube owns, its walk the steps of keys or the pages of them, of which
/// it takes the first `steps`; `out`, `logsumexp` and `query` are windowed to it. The query is
/// read in `E` and the output written in `EO`, the keys and values in what `key` and `value`
/// read them in.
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
    #[comptime] microkernel: CubeAttentionMicrokernel,
) {
    let mut planes = CubeAttentionMicrokernel::unstaged_walk::<EA, E, N, K, L>(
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

    if microkernel.settings.planes_along_keys.get() == 1 {
        planes.store_normalized::<EO>(cube, out);

        #[comptime]
        match logsumexp {
            ComptimeOption::Some(logsumexp) => planes.store_logsumexp(cube, logsumexp),
            ComptimeOption::None => {}
        }
    } else {
        let shape = microkernel.merge_shape(value_dim);
        let (mut slot_out, mut slot_max, mut slot_sum) =
            CubeAttentionMicrokernel::split_planes_in_slots::<EA, N>(
                &mut planes,
                &cube.walk(),
                microkernel,
                shape,
            );

        let queries = microkernel.plane.seq_q();
        let layout = microkernel.layout();

        for plane in cube.planes() {
            let group =
                CubeAttentionMicrokernel::plane_row_group(&plane, layout.planes_along_queries);
            plane_merge_rows_microkernel::<EA, EO, N>(
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                &out.at(&plane),
                &logsumexp.clone().map(|logsumexp| logsumexp.at(&plane)),
                group * queries,
                plane.coord(S),
                shape,
                queries,
            );
        }
    }
}

/// One cube's part of its box: its run of the keys walked with planes that read their keys where
/// they lie (`unstaged_walk`), then each plane's partial left in its slot
/// (`store_shuffle_plane_partials`): what a cube sharing its box with other cubes runs. Returns
/// the box as the slots hold it.
///
/// `run` is the cube level's walk, this cube's run of the steps of keys or the pages of them, of
/// which it takes the first `steps`. `query`, which spans no key, is windowed to the box; `key`
/// and `value` are where each step's lines come from ([`StepReads`]), `value_dim` elements of a
/// value.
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
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) -> SlotBox {
    let mut planes = CubeAttentionMicrokernel::unstaged_walk::<EA, E, N, K, L>(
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
    CubeAttentionMicrokernel::store_shuffle_plane_partials::<EA, N>(
        &mut planes,
        &run,
        cube_slot,
        slot_out,
        slot_max,
        slot_sum,
        microkernel,
        splits,
        value_dim,
    )
}

/// One cube's part of its box: its run of the keys walked with planes that read the cube's stage
/// (`staged_walk`), then each plane's partial left in its slot (`store_fragment_plane_partials`):
/// what a cube sharing its box with other cubes runs. Returns the box as the slots hold it.
///
/// `partitioning`'s walk is the cube level's, this cube's run of the steps of keys, of which the
/// ring takes the first `steps`: its unmasked steps first, then the rest, each a walk of its own,
/// and once more read for where the slots lie. `out` and `query`, which span no key, are
/// windowed to the box; `key`, `value` and `bias` are read at the walk's regions, each stage of
/// them held as `storage`.
///
/// # Assumptions
///
/// - `microkernel.plane` is [`CubeAttentionPlane::Fragment`] and
///   `microkernel.settings.planes_along_keys.get() == 1`.
/// - `partitioning.walk()`'s immediate child level is
///   [`ComputeScope::Plane`](cubecl::tile::space::ComputeScope::Plane).
/// - All units in the cube execute uniformly.
/// - `splits > 0`, `first < splits` (where
///   `first = partitioning.walk().region(0).origin(S) / microkernel.region_keys()`), and
///   `steps <= partitioning.walk().total()`.
/// - `out` spans a static [`DV`] dimension.
/// - `slot_out`, `slot_max`, and `slot_sum` are sized for `[B, KV, G, Q, splits, DV]` and
///   `[B, KV, G, Q, splits]` respectively.
///
/// # Guarantees
///
/// Writes each plane's unnormalized partial into its slot of `slot_out`, `slot_max`, and
/// `slot_sum`, returning the box's [`SlotBox`].
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Shuffle`],
/// `microkernel.settings.planes_along_keys.get() != 1`, or `out` does not span a static [`DV`]
/// dimension.
#[cube]
pub fn cube_staged_attention_partial_microkernel<EA: Float, EV: Float>(
    partitioning: &Partitioning,
    out: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    steps: usize,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] storage: StageStorage,
) -> SlotBox {
    // The cubes take the steps in turns, this one every `splits` from its first. Its steps rise,
    // and only a box's last are masked, so the ones every row sees whole come first and take no
    // bias. A step of the walk is a region of the keys, a page of steps where the keys are paged.
    let run = partitioning.walk();
    let first = run.region(0).origin(S) / microkernel.region_keys();
    let mut planes = CubeAttentionMicrokernel::staged_walk::<EA, EV>(
        || partitioning.walk(),
        StepRun::interleaved(first, steps, microkernel.region_keys(), splits),
        out,
        query,
        key,
        value,
        bias,
        scale,
        microkernel,
        storage,
    );

    // The cube's run starts at its step of the first `splits`, the cubes taking them in turns:
    // that step is its slot.
    CubeAttentionMicrokernel::store_fragment_plane_partials::<EA, EV>(
        &mut planes,
        &run,
        first,
        slot_out,
        slot_max,
        slot_sum,
        microkernel,
        splits,
    )
}

/// One cube's run of a box whose keys several cubes may walk in runs that follow each other: the
/// cube walks its run with planes that read its stage (`staged_walk`), then, where it is the box's
/// only holder, normalizes its planes' rows into the box's output, and each row's logsumexp where
/// the caller asks for it, as [`cube_staged_attention_microkernel()`] does. Otherwise each plane
/// leaves its partial in the box's slot `holder`, the cube's place among the box's `holders`
/// (`store_fragment_plane_partials`), and the cube counts itself in at the box's counter of `arrivals`;
/// the last to count merges every holder's slots into the box's output, normalized, with the
/// logsumexp where asked, then leaves the counter at zero.
///
/// The cube takes `steps` steps of `cube`'s walk from step `first`, and `run` is that run, read
/// for where the slots lie. `out`, `logsumexp` and `query`, which span no key, are
/// windowed to `cube`, the box; `key`, `value` and `bias` are read at the walk's regions, each
/// stage of them held as `storage`. A run of no step leaves an empty partial, which merges to
/// nothing. No cube waits on another: the merge does not depend on how the device schedules them.
/// The walk is one, whichever end it takes, so the cube holds its stages once.
///
/// # Assumptions
///
/// - `microkernel.plane` is [`CubeAttentionPlane::Fragment`] and
///   `microkernel.settings.planes_along_keys.get() == 1`.
/// - `run`'s immediate child level is
///   [`ComputeScope::Plane`](cubecl::tile::space::ComputeScope::Plane).
/// - All units in the cube execute uniformly.
/// - `holders >= 1`, `holder < holders`, `holders <= splits`, and
///   `first + steps <= cube.walk().total()`.
/// - `counter < arrivals.len()` and `arrivals[counter]` starts at `0`.
/// - `out` spans a static [`DV`] dimension.
/// - `slot_out`, `slot_max`, and `slot_sum` are sized for `[B, KV, G, Q, splits, DV]` and
///   `[B, KV, G, Q, splits]` respectively.
///
/// # Guarantees
///
/// Once all `holders` cubes complete, `out` (and `logsumexp` when `Some`) holds the merged
/// normalized rows for the box and `arrivals[counter]` is reset to `0`.
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Shuffle`],
/// `microkernel.settings.planes_along_keys.get() != 1`, or `out` does not span a static [`DV`]
/// dimension.
#[cube]
pub fn cube_staged_attention_shared_microkernel<EA: Float, EV: Float, E: Float>(
    cube: &Region,
    first: usize,
    steps: usize,
    run: &Walk,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    holder: usize,
    holders: usize,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] storage: StageStorage,
) {
    let value_dim = comptime!(out.space().extent(DV));

    // Every stage but the box's last lies inside the attended keys, and fills unchecked.
    let mut planes = CubeAttentionMicrokernel::staged_walk::<EA, EV>(
        || cube.walk().over_run(S),
        StepRun::slice(first, steps, microkernel.seq_kv()),
        out,
        query,
        key,
        value,
        bias,
        scale,
        microkernel,
        storage,
    );

    if holders == 1 {
        store_box_rows(&mut planes, cube, out, logsumexp);
    } else {
        record_shared_holder_partial::<EA, EV, E>(
            &mut planes,
            cube,
            run,
            out,
            logsumexp,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            counter,
            holder,
            holders,
            microkernel,
            splits,
            value_dim,
        );
    }
}

/// Stage `query` once for every plane and open the cube's fragment planes over `walk`.
#[cube]
fn open_fragment_planes<EA: Float, EV: Float>(
    walk: &Walk,
    query: &Tile,
    out: &Tile,
    key: &Tile,
    value: &Tile,
    #[comptime] plane: crate::attention::plane::PlaneFragmentAttentionMicrokernel,
    #[comptime] microkernel: CubeAttentionMicrokernel,
) -> PlaneFragmentAttention<EA, EV> {
    // Staged once for every plane, laid out as the stages of keys and values are.
    let storage = comptime!(microkernel.query_storage(&query.space()));
    let query = query_for_planes(query, walk, plane, storage);
    PlaneFragmentAttention::<EA, EV>::open(
        walk,
        &query,
        out,
        key,
        value,
        plane,
        microkernel.planes(),
        microkernel.settings.pipelining.fragments,
    )
}

/// Run the pipelined unmasked prefix followed by the single-stage masked boundary tail.
#[cube]
fn walk_unmasked_then_tail<EA: Float, EV: Float>(
    stages: &mut Stages<OperandPair>,
    unmasked_walk: Walk,
    tail_walk: Walk,
    run: StepRun,
    planes: &mut PlaneFragmentAttention<EA, EV>,
    unmasked_bias: &Tile,
    bias: &StepBias,
    scale: EA,
) {
    let unmasked = bias.unmasked_steps(
        run.first_step,
        run.step_count,
        run.region_key_count,
        run.turn_count,
    );
    walk_pipelined::<EA, EV>(
        stages,
        unmasked_walk.range(run.walk_start, unmasked),
        planes,
        unmasked_bias,
        scale,
    );
    walk_tail::<EA, EV>(
        stages,
        tail_walk.range(run.walk_start + unmasked, run.step_count - unmasked),
        planes,
        &bias.masked,
        scale,
    );
}

/// Walk `walk` through the pipelined ring, summing each stage's scores with `bias`.
#[cube]
fn walk_pipelined<EA: Float, EV: Float>(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    planes: &mut PlaneFragmentAttention<EA, EV>,
    bias: &Tile,
    scale: EA,
) {
    stages.walk(walk, |slot, stage| {
        slot.consume(|key, value| {
            for plane in stage {
                planes.step(&plane, key, value, bias, scale);
            }
        });
    });
}

/// Walk the short trailing masked steps one stage at a time through [`TAIL_SLOT`], so the
/// boundary tail emits a single step body and allocates no second set of prefetch buffers.
#[cube]
fn walk_tail<EA: Float, EV: Float>(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    planes: &mut PlaneFragmentAttention<EA, EV>,
    bias: &Tile,
    scale: EA,
) {
    for stage in walk {
        stages.fill(TAIL_SLOT, &stage);
        stages.slot_mut(TAIL_SLOT).publish();
        stages.consume(TAIL_SLOT, &stage, |key, value| {
            for plane in &stage {
                planes.step(&plane, key, value, bias, scale);
            }
        });
    }
}

/// Normalize and write `cube`'s rows into `out` and, when present, its row logsumexp.
#[cube]
fn store_box_rows<EA: Float, EV: Float>(
    planes: &mut PlaneFragmentAttention<EA, EV>,
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
) {
    CubeAttentionMicrokernel::store_fragment_rows(planes, cube, out);

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => planes.store_logsumexp(cube, logsumexp),
        ComptimeOption::None => {}
    }
}

/// Write this holder's partial, count arrival, and merge every holder's slots when last.
#[cube]
fn record_shared_holder_partial<EA: Float, EV: Float, E: Float>(
    planes: &mut PlaneFragmentAttention<EA, EV>,
    cube: &Region,
    run: &Walk,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    holder: usize,
    holders: usize,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) {
    CubeAttentionMicrokernel::store_fragment_plane_partials::<EA, EV>(
        planes,
        run,
        holder,
        slot_out,
        slot_max,
        slot_sum,
        microkernel,
        splits,
    );

    // The partial lands at device scope before the cube counts itself in.
    sync_storage();

    let arrived = count_shared_arrival(arrivals, counter);

    // Uniform across the cube: only the box's last cube merges.
    if arrived as usize + 1 == holders {
        merge_shared_holder_slots::<EA, E>(
            cube,
            out,
            logsumexp,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            counter,
            holders,
            microkernel,
            splits,
            value_dim,
        );
    }
}

/// Atomically increment `arrivals[counter]` from unit 0 and broadcast the prior count to the cube.
#[cube]
fn count_shared_arrival(arrivals: &[Atomic<u32>], counter: usize) -> u32 {
    let mut arrived = Shared::<[u32]>::new_slice(1usize);
    if UNIT_POS == 0 {
        arrived[0] = arrivals[counter].fetch_add(1u32);
    }
    sync_cube();
    arrived[0]
}

/// Acquire every holder's partials, merge them into `out` and `logsumexp`, and reset the box's
/// arrival counter.
#[cube]
fn merge_shared_holder_slots<EA: Float, E: Float>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    holders: usize,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) {
    // What every other holder stored is acquired before it is read.
    sync_storage();

    let shape = comptime!(SlotShape {
        units: microkernel.units,
        val_dim: value_dim,
        splits,
    });
    let queries = microkernel.plane.seq_q();

    for plane in cube.planes() {
        let plane_box =
            CubeAttentionMicrokernel::slot_box_for_region::<EA>(slot_max, &plane, queries);

        plane_merge_slot_rows_microkernel::<EA, E, Const<1>>(
            slot_out,
            slot_max,
            slot_sum,
            &out.at(&plane),
            &logsumexp.clone().map(|logsumexp| logsumexp.at(&plane)),
            plane_box.first_row,
            plane_box.seq_q,
            holders,
            shape,
            queries,
        );
    }

    if UNIT_POS == 0 {
        arrivals[counter].store(0u32);
    }
}

/// The steps a cube microkernel takes on its way: its walks over the keys, and the slots its
/// planes leave their rows in.
#[cube]
impl CubeAttentionMicrokernel {
    /// A cube's planes over `run` of `make_walk()`: its query staged once, its keys and values a
    /// stage at a time through the ring for every plane, as they are stored, each plane taking its
    /// part of every stage into its rows of one head with the plane fragment microkernel. Returns
    /// the planes' rows as the walk leaves them, the keys' per-tensor scale on the score the
    /// softmax reads ([`StagedCache`](crate::attention::plane::StagedCache)), for the level above
    /// to end.
    ///
    /// When `bias.unmasked` is present, the unmasked prefix runs pipelined through `stages.walk`
    /// and the short boundary tail runs one stage at a time through [`TAIL_SLOT`], avoiding a
    /// second pipelined schedule and its duplicate step body and register buffers. When absent
    /// (under a window or per-cell mask), the whole walk carries `bias.masked` and runs pipelined.
    ///
    /// `out` and `query`, which span no key, are windowed to the cube's box; `key`, `value` and
    /// `bias` are read at the walk's regions, each stage of them held as `storage`, the unmasked
    /// steps summed with no bias ([`StepBias`]). The cube meets on the ring's `sync_cube`, its
    /// planes each on their own `sync_plane`.
    #[allow(clippy::too_many_arguments)]
    fn staged_walk<EA: Float, EV: Float>(
        make_walk: impl Fn() -> Walk,
        run: StepRun,
        out: &Tile,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        bias: &StepBias,
        scale: EA,
        #[comptime] microkernel: Self,
        #[comptime] storage: StageStorage,
    ) -> PlaneFragmentAttention<EA, EV> {
        let walk = make_walk();
        let mut planes = match microkernel.plane {
            CubeAttentionPlane::Fragment(plane) => {
                open_fragment_planes::<EA, EV>(&walk, query, out, key, value, plane, microkernel)
            }
            CubeAttentionPlane::Shuffle(_) => {
                unreachable!("a cube whose planes read their keys where they lie stages nothing")
            }
        };

        sync_cube();

        let decoded = microkernel.plane.decoded_stage();
        let cache = planes.cache();
        // The stages hold the keys and values as stored, without the scales the planes' sums take
        // out of them.
        let mut stages = Stages::smem(
            &walk,
            &cache.key,
            &cache.value,
            storage,
            microkernel.settings.pipelining,
            decoded,
        );

        #[comptime]
        match &bias.unmasked {
            ComptimeOption::Some(unmasked) => walk_unmasked_then_tail::<EA, EV>(
                &mut stages,
                walk,
                make_walk(),
                run,
                &mut planes,
                unmasked,
                bias,
                scale,
            ),
            ComptimeOption::None => walk_pipelined::<EA, EV>(
                &mut stages,
                walk.range(run.walk_start, run.step_count),
                &mut planes,
                &bias.masked,
                scale,
            ),
        }

        // Nothing reads a stage once the walk is over: what the cube declares after it takes their
        // bytes, once every unit is past its last read
        // ([`walk_then_shared_memory`](Self::walk_then_shared_memory)).
        stages.free();
        sync_cube();

        planes
    }

    /// Every plane's rows of `cube` normalized and written into `out`, `cube`'s window of the
    /// output. The softmax and the output read how many planes share a plane's rows off the
    /// plane's region of the walk's first step, whether or not the walk took one. Planes that split
    /// the same rows' keys meet here: the softmax merges their rows' state
    /// ([`OnlineSoftmax::normalizer`](cubecl::tile::ops::softmax::OnlineSoftmax::normalizer)), and
    /// the output sums their products
    /// ([`PlanesOutput`](cubecl::tile::kind::PlanesOutput)).
    fn store_fragment_rows<EA: Float, EV: Float>(
        planes: &mut PlaneFragmentAttention<EA, EV>,
        cube: &Region,
        out: &Tile,
    ) {
        let mut output = out.planes_output::<EA>(cube);

        for plane in cube.planes() {
            let sum = planes.normalized_sum_at(&plane);
            output.drain(&sum, &plane);
        }

        output.write();
    }

    /// A cube's planes over the first `steps` regions of `walk`, its steps or its pages
    /// ([`Self::over_pages`]), each plane reading its part of every step's keys
    /// and values where they lie into its rows of one head with the plane shuffle. Returns the
    /// planes' rows as the walk leaves them, for the level above to end.
    ///
    /// `query`, which spans no key, is windowed to the cube's box; `key` and `value` are where each
    /// step's lines come from ([`StepReads`]), `value_dim` elements of a value, each row seeing the
    /// keys `visible` admits. The planes meet nowhere.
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
        #[comptime] microkernel: Self,
    ) -> PlaneShuffleAttention<EA, N> {
        let mut planes = match microkernel.plane {
            CubeAttentionPlane::Shuffle(plane) => PlaneShuffleAttention::<EA, N>::open::<E>(
                walk,
                query,
                scale,
                key.per_tensor_scale(),
                value_dim,
                plane,
            ),
            CubeAttentionPlane::Fragment(_) => {
                unreachable!("a cube whose planes read its stage walks it staged")
            }
        };

        let first_step = walk.region(0);
        let seen_by_all = visible.seen_by_all(&first_step);
        let keys = microkernel.seq_kv();

        if microkernel.page_steps.is_some() {
            Self::walk_pages::<EA, N, K, L>(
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
            Self::walk_reading_ahead::<EA, N, K, L>(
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
            Self::step_page::<EA, N, K, L>(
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
            Self::step_in_page::<EA, N, K, L>(
                planes,
                &in_page,
                page_keys,
                page_values,
                visible,
                in_page.total(),
                false,
            );
        } else {
            Self::step_in_page::<EA, N, K, L>(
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
            Self::step_region::<EA, N, K, L>(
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
            Self::walk_reading_ahead_nonempty::<EA, N, K, L>(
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

    /// [`walk_reading_ahead`] for `count > 0`.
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
        let mut entry = Self::plane_page_entry::<N, K>(walk, key, 0);

        for i in 0..count {
            let next = Self::plane_page_entry::<N, K>(walk, key, (i + 1).min(last));
            let (keys, values) = (key.with_page_entry(&entry), value.with_page_entry(&entry));
            let step = walk.region(i);
            Self::walk_step::<EA, N, K, L>(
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
            Self::step_region::<EA, N, K, L>(planes, step, keys, values, visible, false);
        } else {
            Self::step_region::<EA, N, K, L>(planes, step, keys, values, visible, true);
        }
    }

    /// Advance `planes` across every plane region of `step`.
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
    fn plane_page_entry<N: Size, K: StepReads<N>>(walk: &Walk, key: &K, index: usize) -> PageEntry {
        let mut entry = PageEntry::unlisted();
        for plane in walk.region(index) {
            entry = key.read_page_entry(&plane);
        }

        entry
    }

    /// Row-group index of `plane` within its cube's `[G, Q]` plane grid.
    ///
    /// # Assumptions
    ///
    /// - `plane` is a plane region with `G` and `Q` coordinates matching `planes_along_queries`.
    fn plane_row_group(plane: &Region, #[comptime] planes_along_queries: usize) -> usize {
        plane.coord(G) * planes_along_queries + plane.coord(Q)
    }

    /// Slot coordinates for `region`'s `[B, KV, G, Q]` origin and `queries` rows within `slot_max`.
    ///
    /// # Assumptions
    ///
    /// - `region` carries `B`, `KV`, `G`, and `Q` origins valid for `slot_max`'s shape.
    fn slot_box_for_region<EA: Float>(
        slot_max: &mut Tensor<EA>,
        region: &Region,
        #[comptime] queries: usize,
    ) -> SlotBox {
        SlotBox::new::<EA>(
            slot_max,
            region.origin(B),
            region.origin(KV),
            region.origin(G),
            region.origin(Q),
            queries,
        )
    }

    /// Every fragment plane of a cube leaving its queries' partial in the cube's slot, `cube_slot`
    /// of `splits`, draining in turns through one cube-owned single-plane scratch so shared memory
    /// stays independent of the cube's head and query plane counts.
    ///
    /// # Assumptions
    ///
    /// - `cube.settings.planes_along_keys.get() == 1`.
    /// - `run`'s immediate child level is
    ///   [`ComputeScope::Plane`](cubecl::tile::space::ComputeScope::Plane).
    /// - All units in the cube execute uniformly.
    /// - `cube_slot < splits`, and `slot_out`, `slot_max`, and `slot_sum` are sized for
    ///   `[B, KV, G, Q, splits, DV]` and `[B, KV, G, Q, splits]`.
    #[allow(clippy::too_many_arguments)]
    fn store_fragment_plane_partials<EA: Float, EV: Float>(
        planes: &mut PlaneFragmentAttention<EA, EV>,
        run: &Walk,
        cube_slot: usize,
        slot_out: &mut Tensor<Vector<EA, Const<1>>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] cube: Self,
        #[comptime] splits: usize,
    ) -> SlotBox {
        comptime!(assert_eq!(
            cube.settings.planes_along_keys.get(),
            1,
            "store_fragment_plane_partials requires planes_along_keys == 1"
        ));

        let first = run.region(0);
        let slot_box = Self::slot_box_for_region::<EA>(slot_max, &first, cube.seq_q());

        let queries = cube.plane.seq_q();
        let layout = cube.layout();
        let row_groups = comptime!(layout.row_groups());
        let out_scratch = planes.sum_at(&first.walk().region(0)).smem_box();
        let max_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q]), StageStorage::STRIDED);
        let sum_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q]), StageStorage::STRIDED);

        for turn in 0..row_groups {
            for plane in run.planes() {
                let scratch = FragmentPartialScratch {
                    out: out_scratch.clone(),
                    max: max_scratch.at(&plane),
                    sum: sum_scratch.at(&plane),
                };
                Self::store_fragment_plane_turn::<EA, EV>(
                    planes,
                    &plane,
                    &scratch,
                    slot_out,
                    slot_max,
                    slot_sum,
                    cube_slot,
                    turn,
                    layout.planes_along_queries,
                    queries,
                    splits,
                );
            }
            Self::sync_partial_window(layout);
        }

        slot_box
    }

    /// Drain `plane`'s partial through `scratch` when `plane`'s row group matches `turn`.
    ///
    /// # Assumptions
    ///
    /// - `plane` is a plane region of the walk `planes` was opened over.
    /// - The single plane whose row group equals `turn` has exclusive access to `scratch` during
    ///   this call, and all units of `plane` execute uniformly.
    /// - `cube_slot < splits`, and `slot_out`, `slot_max`, and `slot_sum` are sized for
    ///   `[B, KV, G, Q, splits, DV]` and `[B, KV, G, Q, splits]`.
    #[allow(clippy::too_many_arguments)]
    fn store_fragment_plane_turn<EA: Float, EV: Float>(
        planes: &mut PlaneFragmentAttention<EA, EV>,
        plane: &Region,
        scratch: &FragmentPartialScratch,
        slot_out: &mut Tensor<Vector<EA, Const<1>>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        cube_slot: usize,
        turn: usize,
        #[comptime] planes_along_queries: usize,
        #[comptime] queries: usize,
        #[comptime] splits: usize,
    ) {
        let group = Self::plane_row_group(plane, planes_along_queries);
        if group == turn {
            Self::drain_fragment_plane_partial::<EA, EV>(
                planes, plane, scratch, slot_out, slot_max, slot_sum, cube_slot, queries, splits,
            );
        }
    }

    /// Compute `plane`'s slot box and write its unnormalized partial through `scratch`.
    ///
    /// # Assumptions
    ///
    /// - `plane` has exclusive access to `scratch`, all units of `plane` execute uniformly, and
    ///   `cube_slot < splits` with slot tensors sized for `[B, KV, G, Q, splits, DV]` and
    ///   `[B, KV, G, Q, splits]`.
    #[allow(clippy::too_many_arguments)]
    fn drain_fragment_plane_partial<EA: Float, EV: Float>(
        planes: &mut PlaneFragmentAttention<EA, EV>,
        plane: &Region,
        scratch: &FragmentPartialScratch,
        slot_out: &mut Tensor<Vector<EA, Const<1>>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        cube_slot: usize,
        #[comptime] queries: usize,
        #[comptime] splits: usize,
    ) {
        let plane_box = Self::slot_box_for_region::<EA>(slot_max, plane, queries);

        planes.store_partial(
            plane,
            scratch,
            slot_out,
            slot_max,
            slot_sum,
            plane_box.first_row * splits + cube_slot,
            splits,
            plane_box.seq_q,
        );
    }

    /// Synchronize the cube between partial-drain turns when `layout` has more than one row group
    /// sharing the single-plane scratch window.
    ///
    /// # Assumptions
    ///
    /// - Called uniformly by every unit in the cube outside any plane loop.
    fn sync_partial_window(#[comptime] layout: CubePlaneLayout) {
        if comptime!(layout.row_groups() > 1) {
            sync_cube();
        }
    }

    /// Every shuffle plane of a cube leaving its queries' partial in the cube's slot, `cube_slot`
    /// of `splits`: planes splitting the same queries' keys merge into it first. Returns the box as
    /// the slots hold it, `run`'s first step's. The slots lie as [`SlotBox`] states.
    ///
    /// # Assumptions
    ///
    /// - `cube_slot < splits`, and `slot_out`, `slot_max`, and `slot_sum` are sized for
    ///   `[B, KV, G, Q, splits, DV]` and `[B, KV, G, Q, splits]`.
    /// - All units of the cube execute uniformly when `cube.settings.planes_along_keys.get() > 1`.
    #[allow(clippy::too_many_arguments)]
    fn store_shuffle_plane_partials<EA: Float, N: Size>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        run: &Walk,
        cube_slot: usize,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] cube: Self,
        #[comptime] splits: usize,
        #[comptime] value: usize,
    ) -> SlotBox {
        let first = run.region(0);
        let slot_box = Self::slot_box_for_region::<EA>(slot_max, &first, cube.seq_q());

        let queries = cube.plane.seq_q();

        if cube.settings.planes_along_keys.get() == 1 {
            Self::store_unsplit_shuffle_partials::<EA, N>(
                planes, run, cube_slot, slot_out, slot_max, slot_sum, queries, splits,
            );
        } else {
            Self::store_merged_shuffle_partials::<EA, N>(
                planes, run, cube_slot, slot_out, slot_max, slot_sum, cube, queries, splits, value,
            );
        }

        slot_box
    }

    /// Store every shuffle plane's partial directly when each plane owns all keys of its rows.
    ///
    /// # Assumptions
    ///
    /// - `cube_slot < splits`, `planes_along_keys == 1`, and slot tensors are sized for
    ///   `[B, KV, G, Q, splits, DV]` and `[B, KV, G, Q, splits]`.
    #[allow(clippy::too_many_arguments)]
    fn store_unsplit_shuffle_partials<EA: Float, N: Size>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        run: &Walk,
        cube_slot: usize,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] queries: usize,
        #[comptime] splits: usize,
    ) {
        for plane in run.planes() {
            let plane_box = Self::slot_box_for_region::<EA>(slot_max, &plane, queries);

            planes.store_partial(
                run,
                &plane,
                slot_out,
                slot_max,
                slot_sum,
                plane_box.first_row * splits + cube_slot,
                splits,
                plane_box.seq_q,
            );
        }
    }

    /// Merge shuffle planes that split the same rows' keys in shared memory and write the merged
    /// partial into `cube_slot`.
    ///
    /// # Assumptions
    ///
    /// - `cube.settings.planes_along_keys.get() > 1`, all units in the cube execute uniformly, and
    ///   `cube_slot < splits` with slot tensors sized for `[B, KV, G, Q, splits, DV]` and
    ///   `[B, KV, G, Q, splits]`.
    #[allow(clippy::too_many_arguments)]
    fn store_merged_shuffle_partials<EA: Float, N: Size>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        run: &Walk,
        cube_slot: usize,
        slot_out: &mut Tensor<Vector<EA, N>>,
        slot_max: &mut Tensor<EA>,
        slot_sum: &mut Tensor<EA>,
        #[comptime] cube: Self,
        #[comptime] queries: usize,
        #[comptime] splits: usize,
        #[comptime] value: usize,
    ) {
        let shape = cube.merge_shape(value);
        let (mut shared_out, mut shared_max, mut shared_sum) =
            Self::split_planes_in_slots::<EA, N>(planes, run, cube, shape);

        let layout = cube.layout();
        for plane in run.planes() {
            let plane_box = Self::slot_box_for_region::<EA>(slot_max, &plane, queries);
            let group = Self::plane_row_group(&plane, layout.planes_along_queries);

            plane_merge_rows_partial_microkernel::<EA, N>(
                &mut shared_out,
                &mut shared_max,
                &mut shared_sum,
                slot_out,
                slot_max,
                slot_sum,
                group * queries,
                plane.coord(S),
                plane_box.first_row * splits + cube_slot,
                splits,
                plane_box.seq_q,
                shape,
                queries,
            );
        }
    }

    /// Every shuffle plane's own rows of `walk` left undivided in slots of shared memory, laid out
    /// as `shape` states, its planes laid out as the cube microkernel lays them: the slots of a
    /// group of planes holding the same rows side by side, one for each plane splitting their keys.
    /// Returns the slots, once every plane's partial has landed, for the planes to merge. A meeting
    /// of the cube.
    #[allow(
        clippy::type_complexity,
        reason = "the slots' output, maxima and sums, as every reader of slots takes them"
    )]
    fn split_planes_in_slots<EA: Float, N: Size>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        walk: &Walk,
        #[comptime] microkernel: Self,
        #[comptime] shape: SlotShape,
    ) -> (Shared<[Vector<EA, N>]>, Shared<[EA]>, Shared<[EA]>) {
        let queries = microkernel.plane.seq_q();
        let layout = microkernel.layout();
        let slots = layout.planes() * queries;
        let width = N::value();

        let mut slot_out =
            Shared::<[Vector<EA, N>]>::new_slice(comptime!(slots * (shape.val_dim / width)));
        let mut slot_max = Shared::<[EA]>::new_slice(slots);
        let mut slot_sum = Shared::<[EA]>::new_slice(slots);

        for plane in walk.planes() {
            let group = Self::plane_row_group(&plane, layout.planes_along_queries);
            planes.store_partial(
                walk,
                &plane,
                &mut slot_out,
                &mut slot_max,
                &mut slot_sum,
                group * queries * shape.splits + plane.coord(S),
                shape.splits,
                queries,
            );
        }

        // Every plane's partial lands before any plane merges a row.
        sync_cube();

        (slot_out, slot_max, slot_sum)
    }
}
