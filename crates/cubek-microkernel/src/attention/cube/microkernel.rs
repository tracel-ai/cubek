use super::base::CubeAttentionMicrokernel;
use super::plane::CubeAttentionPlane;
use crate::attention::plane::{
    PlaneFragmentAttention, PlaneFragmentAttentionExpand, PlaneShuffleAttention,
    PlaneShuffleAttentionExpand, StepReads, StepReadsExpand, query_for_planes,
};
use crate::attention::{
    B, DV, G, InterleavedStepTurn, KV, KeySpan, Q, S, StepBias, StepRange, StepSplit, VisibleKeys,
};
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
/// map back to global key steps for unmasked-interior accounting.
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
    /// One cube of `turn_count` cubes taking steps in turns starting at local `walk_start` and
    /// global step `first_step`.
    fn interleaved(
        walk_start: usize,
        first_step: usize,
        step_count: usize,
        #[comptime] region_key_count: usize,
        #[comptime] turn_count: usize,
    ) -> Self {
        StepRun {
            walk_start,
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

/// A cube's planes, fragments or shuffles, as the cube leaves their rows in slots once the walk
/// ends.
#[cube]
trait CubeSlotPlanes<EA: Float, N: Size>: CubeType {
    /// `plane`'s own rows of the region of `walk`'s first step left undivided in slots, the first
    /// `rows` of them: row `r`'s running max, running sum and output at slot `first_slot + r ·
    /// row_stride` of `slot_max`, `slot_sum` and `slot_out`, laid out as
    /// [`SlotShape`](crate::split_keys_merge::SlotShape) states. A plane meets no other here:
    /// planes that split the same rows' keys are merged from their slots by the level above.
    #[allow(clippy::too_many_arguments)]
    fn store_partial(
        &mut self,
        walk: &Walk,
        plane: &Region,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        first_slot: usize,
        row_stride: usize,
        rows: usize,
    );
}

#[cube]
impl<EA: Float, EV: Float> CubeSlotPlanes<EA, Const<1>> for PlaneFragmentAttention<EA, EV> {
    fn store_partial(
        &mut self,
        walk: &Walk,
        plane: &Region,
        slot_out: &mut [Vector<EA, Const<1>>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        first_slot: usize,
        row_stride: usize,
        rows: usize,
    ) {
        self.store_partial(
            walk, plane, slot_out, slot_max, slot_sum, first_slot, row_stride, rows,
        );
    }
}

#[cube]
impl<EA: Float, N: Size> CubeSlotPlanes<EA, N> for PlaneShuffleAttention<EA, N> {
    fn store_partial(
        &mut self,
        walk: &Walk,
        plane: &Region,
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        first_slot: usize,
        row_stride: usize,
        rows: usize,
    ) {
        self.store_partial(
            walk, plane, slot_out, slot_max, slot_sum, first_slot, row_stride, rows,
        );
    }
}

/// One cube's box: its keys and values walked with planes that read its stage
/// (`staged_walk`), then each plane's rows normalized and drained into the cube's
/// output, which sums the planes that split the same rows' keys, and each row's logsumexp written
/// where the caller asks for it.
///
/// `cube` is the region the cube owns, its walk the stages of keys, of which it takes `steps`,
/// each held as `storage`; `out`, `logsumexp`, `query`, `key`, `value` and `bias` are windowed to
/// it.
///
/// # Assumptions
///
/// `microkernel.plane` is [`CubeAttentionPlane::Fragment`], all units in the cube execute
/// uniformly, `steps.first_step + steps.step_count <= cube.walk().total()`, every step of `steps`
/// before its last lies wholly inside `key` and `value`'s `S` run, and every step wholly inside
/// `bias.seen_by_all` is visible to every in-bounds query of `cube`.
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
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] storage: StageStorage,
) {
    // The keys and values are cut to the attended keys from the first: every stage but the walk's
    // last lies inside them, and fills unchecked.
    let mut planes = CubeAttentionMicrokernel::staged_walk::<EA, EV>(
        || cube.walk().over_run(S),
        StepRun::slice(steps.first_step, steps.step_count, microkernel.seq_kv()),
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
/// it takes `steps`; `out`, `logsumexp` and `query` are windowed to it. The query is read in `E`
/// and the output written in `EO`, the keys and values in what `key` and `value` read them in.
///
/// # Assumptions
///
/// `microkernel.plane` is [`CubeAttentionPlane::Shuffle`], all units in the cube execute
/// uniformly, `steps.first_step + steps.step_count <= cube.walk().total()`, and `value_dim`
/// matches `out` and `value`'s `DV` extent.
///
/// # Guarantees
///
/// Writes every plane's normalized output rows into `out` (merging split planes across keys when
/// `microkernel.settings.planes_along_keys.get() > 1`) and, when `logsumexp` is `Some`, each row's
/// logsumexp into `logsumexp`.
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Fragment`].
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
    steps: StepRange,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeAttentionMicrokernel,
) {
    let walk = cube.walk().range(steps.first_step, steps.step_count);
    let mut planes = CubeAttentionMicrokernel::unstaged_walk::<EA, E, N, K, L>(
        &walk,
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
            CubeAttentionMicrokernel::split_planes_in_slots::<EA, N, PlaneShuffleAttention<EA, N>>(
                &mut planes,
                &cube.walk(),
                microkernel,
                shape,
            );

        let queries = microkernel.plane.seq_q();
        let layout = microkernel.layout();

        for plane in cube.planes() {
            let group = plane.coord(G) * layout.planes_along_queries + plane.coord(Q);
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
/// (`store_plane_partials`): what a cube sharing its box with other cubes runs. Returns the box as
/// the slots hold it.
///
/// `run` is this cube's walk ranged to the steps of keys or pages it walks, and `cube_slot` is its
/// dense merge slot in `0..splits`. `query`, which spans no key, is windowed to the box; `key`
/// and `value` are where each step's lines come from ([`StepReads`]), `value_dim` elements of a
/// value.
///
/// # Assumptions
///
/// `microkernel.plane` is [`CubeAttentionPlane::Shuffle`], all units in the cube execute
/// uniformly, `splits > 0`, `cube_slot < splits`, and `value_dim` matches `slot_out` and
/// `value`'s `DV` extent.
///
/// # Guarantees
///
/// Writes each plane's unnormalized partial into `cube_slot` of `slot_out`, `slot_max`, and
/// `slot_sum`, returning the box's [`SlotBox`].
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Fragment`].
#[cube]
pub fn cube_unstaged_attention_partial_microkernel<
    EA: Float,
    E: Float,
    N: Size,
    K: StepReads<N>,
    L: StepReads<N>,
>(
    run: Walk,
    cube_slot: usize,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleKeys,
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
        query,
        key,
        value,
        visible,
        scale,
        value_dim,
        microkernel,
    );

    CubeAttentionMicrokernel::store_plane_partials::<EA, N, PlaneShuffleAttention<EA, N>>(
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
/// (`staged_walk`), then each plane's partial left in its slot (`store_plane_partials`): what a
/// cube sharing its box with other cubes runs. Returns the box as the slots hold it.
///
/// `partitioning`'s walk is the cube level's, this cube's run of the steps of keys, of which the
/// ring takes `turn`'s slice: its unmasked interior pipelined and its leading and trailing
/// boundary steps through [`TAIL_SLOT`], and once more read for where the slots lie. `out` and
/// `query`, which span no key, are windowed to the box; `key`, `value` and `bias` are read at the
/// walk's regions, each stage of them held as `storage`.
///
/// # Assumptions
///
/// `microkernel.plane` is [`CubeAttentionPlane::Fragment`], `microkernel.page_steps.is_none()`,
/// all units in the cube execute uniformly, `splits > 0`, `out` spans a static [`DV`] dimension,
/// `turn.walk_start + turn.step_count <= partitioning.walk().total()`, `turn.first_global_step`
/// matches `partitioning.walk().region(turn.walk_start)`'s global key step, `turn.cube_slot <
/// splits`, and every step wholly inside `bias.seen_by_all` is visible to every in-bounds query of
/// the box.
///
/// # Guarantees
///
/// Writes each plane's unnormalized partial into `turn.cube_slot` of `slot_out`, `slot_max`, and
/// `slot_sum`, returning the box's [`SlotBox`].
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Shuffle`], `out`
/// does not span a static [`DV`] dimension, or `splits == 0` when `bias.unmasked` is `Some`.
#[cube]
pub fn cube_staged_attention_partial_microkernel<EA: Float, EV: Float>(
    partitioning: &Partitioning,
    out: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    turn: InterleavedStepTurn,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, Const<1>>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] microkernel: CubeAttentionMicrokernel,
    #[comptime] splits: usize,
    #[comptime] storage: StageStorage,
) -> SlotBox {
    let run = partitioning.walk();
    let mut planes = CubeAttentionMicrokernel::staged_walk::<EA, EV>(
        || partitioning.walk(),
        StepRun::interleaved(
            turn.walk_start,
            turn.first_global_step,
            turn.step_count,
            microkernel.seq_kv(),
            splits,
        ),
        out,
        query,
        key,
        value,
        bias,
        scale,
        microkernel,
        storage,
    );

    CubeAttentionMicrokernel::store_plane_partials::<EA, Const<1>, PlaneFragmentAttention<EA, EV>>(
        &mut planes,
        &run,
        turn.cube_slot,
        slot_out,
        slot_max,
        slot_sum,
        microkernel,
        splits,
        comptime!(out.space().extent(DV)),
    )
}

/// One cube's run of a box whose keys several cubes may walk in runs that follow each other: the
/// cube walks its run with planes that read its stage (`staged_walk`), then, where it is the box's
/// only holder, normalizes its planes' rows into the box's output, and each row's logsumexp where
/// the caller asks for it, as [`cube_staged_attention_microkernel()`] does. Otherwise each plane
/// leaves its partial in the box's slot `holder`, the cube's place among the box's `holders`
/// (`store_plane_partials`), and the cube counts itself in at the box's counter of `arrivals`;
/// the last to count merges every holder's slots into the box's output, normalized, with the
/// logsumexp where asked, then leaves the counter at zero.
///
/// The cube takes `steps` of `cube`'s walk, and `cube.walk()` is read for where the slots lie.
/// `out`, `logsumexp` and `query`, which span no key, are windowed to `cube`, the box; `key`,
/// `value` and `bias` are read at the walk's regions, each stage of them held as `storage`. A run
/// of no step leaves an empty partial, which merges to nothing. No cube waits on another: the
/// merge does not depend on how the device schedules them. The walk is one, whichever end it
/// takes, so the cube holds its stages once.
///
/// # Assumptions
///
/// `microkernel.plane` is [`CubeAttentionPlane::Fragment`], all units in the cube execute
/// uniformly, `holders >= 1`, `holder < holders`, `holders <= splits`, `arrivals[counter]` starts
/// at `0`, `out` spans a static [`DV`] dimension,
/// `steps.first_step + steps.step_count <= cube.walk().total()`, every step of `steps` before its
/// last lies wholly inside `key` and `value`'s `S` run, and every step wholly inside
/// `bias.seen_by_all` is visible to every in-bounds query of `cube`.
///
/// # Guarantees
///
/// Once all `holders` cubes complete, `out` (and `logsumexp` when `Some`) holds the merged
/// normalized rows for the box and `arrivals[counter]` is reset to `0`.
///
/// # Panics
///
/// Panics at expansion time when `microkernel.plane` is [`CubeAttentionPlane::Shuffle`] or `out`
/// does not span a static [`DV`] dimension.
#[cube]
pub fn cube_staged_attention_shared_microkernel<EA: Float, EV: Float, E: Float>(
    cube: &Region,
    steps: StepRange,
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
        StepRun::slice(steps.first_step, steps.step_count, microkernel.seq_kv()),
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

/// Run the pipelined unmasked interior followed by the single-stage masked boundary steps.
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
    let split = bias.split_steps(
        run.first_step,
        run.step_count,
        run.region_key_count,
        run.turn_count,
    );
    walk_pipelined::<EA, EV>(
        stages,
        unmasked_walk.range(
            run.walk_start + split.leading_masked_count,
            split.unmasked_count,
        ),
        planes,
        unmasked_bias,
        scale,
    );
    walk_boundary::<EA, EV>(
        stages,
        &tail_walk,
        run.walk_start,
        &split,
        planes,
        &bias.masked,
        scale,
        bias.has_leading_mask,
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

/// Local walk index for the `k`-th masked boundary step across leading and trailing segments.
///
/// Assumes `k < split.masked_count()` and
/// `walk_start + split.leading_masked_count + split.unmasked_count + split.trailing_masked_count <= usize::MAX`.
#[cube]
fn boundary_step_index(
    walk_start: usize,
    split: &StepSplit,
    k: usize,
    #[comptime] has_leading_mask: bool,
) -> usize {
    if comptime!(has_leading_mask) {
        select(
            k < split.leading_masked_count,
            walk_start + k,
            walk_start + k + split.unmasked_count,
        )
    } else {
        walk_start + split.unmasked_count + k
    }
}

/// Walk the leading and trailing masked boundary steps one stage at a time through [`TAIL_SLOT`],
/// so the boundary emits a single step body and allocates no second set of prefetch buffers.
///
/// Assumes `walk_start + split.leading_masked_count + split.unmasked_count +
/// split.trailing_masked_count <= walk.total()`.
#[cube]
fn walk_boundary<EA: Float, EV: Float>(
    stages: &mut Stages<OperandPair>,
    walk: &Walk,
    walk_start: usize,
    split: &StepSplit,
    planes: &mut PlaneFragmentAttention<EA, EV>,
    bias: &Tile,
    scale: EA,
    #[comptime] has_leading_mask: bool,
) {
    for k in 0..split.masked_count() {
        let idx = boundary_step_index(walk_start, split, k, has_leading_mask);
        let stage = walk.region(idx);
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
///
/// Assumes `holders > 1`, `holder < holders`, `holders <= splits`, `arrivals[counter]` starts at
/// `0`, and all units in the cube execute uniformly.
#[cube]
fn record_shared_holder_partial<EA: Float, EV: Float, E: Float>(
    planes: &mut PlaneFragmentAttention<EA, EV>,
    cube: &Region,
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
    CubeAttentionMicrokernel::store_plane_partials::<EA, Const<1>, PlaneFragmentAttention<EA, EV>>(
        planes,
        &cube.walk(),
        holder,
        slot_out,
        slot_max,
        slot_sum,
        microkernel,
        splits,
        value_dim,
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
        let plane_box = SlotBox::new::<EA>(
            slot_max,
            plane.origin(B),
            plane.origin(KV),
            plane.origin(G),
            plane.origin(Q),
            queries,
        );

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

/// Whether every key in `[region.origin(S), region.origin(S) + len)` lies inside `seen_by_all`
/// and `visible` admits unmasked steps of `step_width` keys.
///
/// Assumes `region` spans `S`, `step_width > 0`, `len > 0`, and
/// `region.origin(S) + len <= usize::MAX`.
#[cube]
fn is_region_unmasked(
    visible: &VisibleKeys,
    seen_by_all: &KeySpan,
    region: &Region,
    len: usize,
    #[comptime] step_width: usize,
) -> bool {
    let has_unmasked = visible.has_unmasked_step_of_key_count(step_width);
    if comptime!(has_unmasked) {
        seen_by_all.contains_range(region.origin(S), len)
    } else {
        false.runtime()
    }
}

/// In-page step range covering keys of `page` inside `visible_keys`.
///
/// Assumes `page` spans `S`, `keys > 0`, and `page_len + (keys - 1) <= usize::MAX`.
#[cube]
fn page_visible_steps(
    visible_keys: &KeySpan,
    page: &Region,
    page_len: usize,
    #[comptime] keys: usize,
) -> StepRange {
    visible_keys
        .relative_to(page.origin(S), page_len)
        .steps_of_position_count(keys)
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
    /// When `bias.unmasked` is present, the unmasked interior runs pipelined through `stages.walk`
    /// and the short leading and trailing boundary steps run one stage at a time through
    /// [`TAIL_SLOT`], avoiding a second pipelined schedule and its duplicate step body and register
    /// buffers. When absent (under a per-cell mask or a window narrower than one stage), the whole
    /// walk carries `bias.masked` and runs pipelined.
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
        // The stages hold the keys and values as stored, without the scales the planes' sums take
        // out of them.
        let mut stages = Stages::smem(
            &walk,
            &planes.cache.key,
            &planes.cache.value,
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

    /// A cube's planes over every region of `walk`, already ranged to its visible steps or pages
    /// ([`Self::over_pages`]), each plane reading its part of every step's keys and values where
    /// they lie into its rows of one head with the plane shuffle. Returns the planes' rows as the
    /// walk leaves them, for the level above to end.
    ///
    /// `query`, which spans no key, is windowed to the cube's box; `key` and `value` are where each
    /// step's lines come from ([`StepReads`]), `value_dim` elements of a value, each row seeing the
    /// keys `visible` admits. The planes meet nowhere.
    #[allow(clippy::too_many_arguments)]
    fn unstaged_walk<EA: Float, E: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        walk: &Walk,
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
        let seen_by_all = visible.seen_by_all(&first_step, microkernel.seq_q());
        let keys = microkernel.seq_kv();

        if microkernel.page_steps.is_some() {
            Self::walk_pages::<EA, N, K, L>(
                &mut planes,
                walk,
                key,
                value,
                visible,
                &seen_by_all,
                microkernel.seq_q(),
                keys,
                microkernel.region_keys(),
            );
        } else {
            Self::walk_reading_ahead::<EA, N, K, L>(
                &mut planes,
                walk,
                key,
                value,
                visible,
                &seen_by_all,
                keys,
            );
        }

        planes
    }

    /// Walk every page of `walk`, cutting each page's keys and values once.
    #[allow(clippy::too_many_arguments)]
    fn walk_pages<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        walk: &Walk,
        key: &K,
        value: &L,
        visible: &VisibleKeys,
        seen_by_all: &KeySpan,
        #[comptime] rows: usize,
        #[comptime] keys: usize,
        #[comptime] page_keys: usize,
    ) {
        let visible_keys = visible.visible_keys(&walk.region(0), rows);
        for p in 0..walk.total() {
            let page = walk.region(p);
            let (page_keys_tile, page_values) = (key.at(&page), value.at(&page));
            Self::step_page::<EA, N, K, L>(
                planes,
                &page,
                &page_keys_tile,
                &page_values,
                visible,
                &visible_keys,
                seen_by_all,
                keys,
                page_keys,
            );
        }
    }

    /// Walk all visible steps inside `page`, skipping per-key bounds and visibility checks when the
    /// entire page lies within `seen_by_all`.
    #[allow(clippy::too_many_arguments)]
    fn step_page<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        page: &Region,
        page_keys: &K,
        page_values: &L,
        visible: &VisibleKeys,
        visible_keys: &KeySpan,
        seen_by_all: &KeySpan,
        #[comptime] keys: usize,
        #[comptime] page_key_count: usize,
    ) {
        let in_page = page.walk();
        let page_len = in_page.total() * keys;

        if is_region_unmasked(visible, seen_by_all, page, page_len, page_key_count) {
            Self::step_in_page::<EA, N, K, L>(
                planes,
                &in_page,
                page_keys,
                page_values,
                visible,
                StepRange {
                    first_step: 0usize.runtime(),
                    step_count: in_page.total(),
                },
                false,
            );
        } else {
            Self::step_in_page::<EA, N, K, L>(
                planes,
                &in_page,
                page_keys,
                page_values,
                visible,
                page_visible_steps(visible_keys, page, page_len, keys),
                true,
            );
        }
    }

    /// Execute `steps` of `in_page` with `checked` bounds/visibility handling.
    #[allow(clippy::too_many_arguments)]
    fn step_in_page<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        in_page: &Walk,
        page_keys: &K,
        page_values: &L,
        visible: &VisibleKeys,
        steps: StepRange,
        #[comptime] checked: bool,
    ) {
        for i in steps.first_step..steps.first_step + steps.step_count {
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

    /// Every step of `walk` run by `planes`, each cut with the page table entry read during the
    /// step before it, so the table load overlaps that step's compute. Keys and values read one
    /// page table, so the key's entry serves both.
    #[allow(clippy::too_many_arguments)]
    fn walk_reading_ahead<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        walk: &Walk,
        key: &K,
        value: &L,
        visible: &VisibleKeys,
        seen_by_all: &KeySpan,
        #[comptime] step_keys: usize,
    ) {
        let count = walk.total();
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
        seen_by_all: &KeySpan,
        #[comptime] step_keys: usize,
    ) {
        let last = count - 1;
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

    /// Execute one step of `walk_reading_ahead`, unchecked when all keys of `step` lie within
    /// `seen_by_all`.
    #[allow(clippy::too_many_arguments)]
    fn walk_step<EA: Float, N: Size, K: StepReads<N>, L: StepReads<N>>(
        planes: &mut PlaneShuffleAttention<EA, N>,
        step: &Region,
        keys: &K,
        values: &L,
        visible: &VisibleKeys,
        seen_by_all: &KeySpan,
        #[comptime] step_keys: usize,
    ) {
        if is_region_unmasked(visible, seen_by_all, step, step_keys, step_keys) {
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

    /// Every plane of a cube leaving its queries' partial in the cube's slot, `cube_slot` of
    /// `splits`: planes splitting the same queries' keys merge into it
    /// ([`CubeSlotPlanes::store_partial`]). Returns the box as the slots hold it, `run`'s first
    /// step's. The slots lie as [`SlotBox`] states.
    #[allow(clippy::too_many_arguments)]
    fn store_plane_partials<EA: Float, N: Size, P: CubeSlotPlanes<EA, N>>(
        planes: &mut P,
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
        let slot_box = SlotBox::new::<EA>(
            slot_max,
            first.origin(B),
            first.origin(KV),
            first.origin(G),
            first.origin(Q),
            cube.seq_q(),
        );

        let queries = cube.plane.seq_q();

        if cube.settings.planes_along_keys.get() == 1 {
            for plane in run.planes() {
                let plane_box = SlotBox::new::<EA>(
                    slot_max,
                    plane.origin(B),
                    plane.origin(KV),
                    plane.origin(G),
                    plane.origin(Q),
                    queries,
                );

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
        } else {
            let shape = cube.merge_shape(value);
            let (mut shared_out, mut shared_max, mut shared_sum) =
                Self::split_planes_in_slots::<EA, N, P>(planes, run, cube, shape);

            let layout = cube.layout();
            for plane in run.planes() {
                let plane_box = SlotBox::new::<EA>(
                    slot_max,
                    plane.origin(B),
                    plane.origin(KV),
                    plane.origin(G),
                    plane.origin(Q),
                    queries,
                );

                let group = plane.coord(G) * layout.planes_along_queries + plane.coord(Q);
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

        slot_box
    }

    /// Every plane's own rows of `walk` left undivided in slots of shared memory, laid out as
    /// `shape` states, its planes laid out as the cube microkernel lays them: the slots of a group
    /// of planes holding the same rows side by side, one for each plane splitting their keys
    /// ([`CubeSlotPlanes::store_partial`]). Returns the slots, once every plane's partial has
    /// landed, for the planes to merge. A meeting of the cube.
    #[allow(
        clippy::type_complexity,
        reason = "the slots' output, maxima and sums, as every reader of slots takes them"
    )]
    fn split_planes_in_slots<EA: Float, N: Size, P: CubeSlotPlanes<EA, N>>(
        planes: &mut P,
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
            let group = plane.coord(G) * layout.planes_along_queries + plane.coord(Q);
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
