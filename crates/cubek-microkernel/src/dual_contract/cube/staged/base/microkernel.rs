use super::CubeStagedDualContractMicrokernel;
use crate::dual_contract::cube::CubePlaneLayout;
use crate::dual_contract::plane::{LhsHolder, ScoreHolder};
use crate::dual_contract::walkers::{
    PlaneFragmentDualContract, plane_dv_origin_and_is_first, plane_slot_box, query_for_planes,
    row_group, store_fragment_plane_partials,
};
use crate::dual_contract::{DV, G, InterleavedStepTurn, Q, S, StepBias, StepRange, StepSplit};
use crate::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use crate::online_softmax_merge::{SplitStateBox, merged_logsumexp};
use core::f64::consts::LOG2_E;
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

/// The body of [`CubeStagedDualContractMicrokernel::dual_contract`].
#[cube]
pub fn cube_staged_dual_contract_microkernel<EA: Float, EV: Float>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    steps: StepRange,
    scale: EA,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
) {
    // The keys and values are cut to the attended keys from the first: every stage but the walk's
    // last lies inside them, and fills unchecked.
    let mut planes = staged_walk::<EA, EV>(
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

    if comptime!(
        microkernel.layout.planes_along_keys > 1
            && microkernel.plane.score_holder_kind() == ScoreHolder::Fragments
    ) {
        store_merged_fragment_box_rows::<EA, EV>(
            &mut planes,
            cube,
            out,
            logsumexp,
            microkernel.layout,
            microkernel.plane.seq_q(),
        );
    } else {
        store_box_rows(&mut planes, cube, out, logsumexp);
    }
}

/// The body of [`CubeStagedDualContractMicrokernel::dual_contract_partial`]: the cube's run walked with
/// planes that read its stage (`staged_walk`), then each plane's partial left in its slot.
#[cube]
pub fn cube_staged_dual_contract_partial_microkernel<EA: Float, EV: Float, N: Size>(
    partitioning: &Partitioning,
    out: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    turn: InterleavedStepTurn,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] storage: StageStorage,
) -> SplitStateBox {
    let run = partitioning.walk();
    // Every stage before the walk's last lies inside the attended keys, and fills unchecked.
    let mut planes = staged_walk::<EA, EV>(
        || partitioning.walk().over_run(S),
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

    store_fragment_plane_partials::<EA, EV, N>(
        &mut planes,
        &run,
        turn.cube_slot,
        slot_out,
        slot_max,
        slot_sum,
        microkernel.layout,
        microkernel.plane.seq_q(),
        splits,
    )
}

#[cube]
fn row_run_walk(partitioning: &Partitioning, #[comptime] packed_rows: bool) -> Walk {
    if packed_rows {
        partitioning.walk().region(0).walk()
    } else {
        partitioning.walk()
    }
}

/// The body of [`CubeStagedDualContractMicrokernel::dual_contract_last_arrival`] (dense,
/// `packed_rows = false`) and [`CubeStagedDualContractMicrokernel::dual_contract_last_arrival_in_run`]
/// (ragged end-to-end runs, `packed_rows = true`): the cube's interleaved run walked with planes
/// that read its stage (`staged_walk`), then its rows written directly into `out` when
/// `turn.active_cube_count == 1`, else stored into its slot for the box's last-arriving cube to
/// merge (clamped to `run_queries`) and reset the box's arrival counter.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn cube_staged_dual_contract_last_arrival_microkernel<
    EA: Float,
    EV: Float,
    E: Float,
    N: Size,
>(
    partitioning: &Partitioning,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    turn: InterleavedStepTurn,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    run_queries: usize,
    #[comptime] packed_rows: bool,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] storage: StageStorage,
) {
    let run = row_run_walk(partitioning, packed_rows);
    let first_step = run.region(0);
    let value_dim = comptime!(out.space().extent(DV));

    // Every stage before the walk's last lies inside the attended keys, and fills unchecked.
    let mut planes = staged_walk::<EA, EV>(
        || row_run_walk(partitioning, packed_rows).over_run(S),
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

    if turn.active_cube_count == 1usize {
        store_box_rows(&mut planes, &first_step, out, logsumexp);
    } else {
        record_last_arrival_partial::<EA, EV, E, N>(
            &mut planes,
            &run,
            &first_step,
            out,
            logsumexp,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            turn.cube_slot,
            turn.active_cube_count,
            run_queries,
            microkernel,
            splits,
            value_dim,
        );
    }
}

/// The body of [`CubeStagedDualContractMicrokernel::dual_contract_shared`]: the cube's run walked with
/// planes that read its stage (`staged_walk`), then its rows normalized into the box's output where
/// it is the box's only holder, else left in its slot for the last holder to merge.
#[cube]
pub fn cube_staged_dual_contract_shared_microkernel<EA: Float, EV: Float, E: Float, N: Size>(
    cube: &Region,
    steps: StepRange,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    holder: usize,
    holders: usize,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] storage: StageStorage,
) {
    let value_dim = comptime!(out.space().extent(DV));

    // Every stage but the box's last lies inside the attended keys, and fills unchecked.
    let mut planes = staged_walk::<EA, EV>(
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
        if comptime!(
            microkernel.layout.planes_along_keys > 1
                && microkernel.plane.score_holder_kind() == ScoreHolder::Fragments
        ) {
            store_merged_fragment_box_rows::<EA, EV>(
                &mut planes,
                cube,
                out,
                logsumexp,
                microkernel.layout,
                microkernel.plane.seq_q(),
            );
        } else {
            store_box_rows(&mut planes, cube, out, logsumexp);
        }
    } else {
        record_shared_holder_partial::<EA, EV, E, N>(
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

    // Every unit finishes its stores and merge before the next shared box reuses shared memory.
    sync_cube();
}

/// Stage `query` once for every plane and open the cube's fragment planes over `walk`.
#[cube]
fn open_fragment_planes<EA: Float, EV: Float>(
    walk: &Walk,
    query: &Tile,
    out: &Tile,
    key: &Tile,
    value: &Tile,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
) -> PlaneFragmentDualContract<EA, EV> {
    let plane = microkernel.plane;
    // Staged once for every plane, laid out as the stages of keys and values are.
    let storage = comptime!(microkernel.query_storage(&query.space()));
    let query = query_for_planes(query, walk, plane, storage);
    PlaneFragmentDualContract::<EA, EV>::open(
        walk,
        &query,
        out,
        key,
        value,
        plane,
        microkernel.layout.active_counts(),
        microkernel.pipelining.fragments,
    )
}

/// Run the pipelined unmasked interior followed by the single-stage masked boundary steps.
#[cube]
fn walk_unmasked_then_tail<EA: Float, EV: Float>(
    stages: &mut Stages<OperandPair>,
    unmasked_walk: Walk,
    tail_walk: Walk,
    run: StepRun,
    planes: &mut PlaneFragmentDualContract<EA, EV>,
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
    planes: &mut PlaneFragmentDualContract<EA, EV>,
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
    if has_leading_mask {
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
    planes: &mut PlaneFragmentDualContract<EA, EV>,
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
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
) {
    store_fragment_rows(planes, cube, out);

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => planes.store_logsumexp(cube, logsumexp),
        ComptimeOption::None => {}
    }
}

/// Write this active cube's partial into `cube_slot`, count arrival on its box's counter, and
/// merge slots `0..active_cubes` into `out` and `logsumexp` (clamped to `run_queries`) when last.
#[cube]
#[allow(clippy::too_many_arguments)]
fn record_last_arrival_partial<EA: Float, EV: Float, E: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    run: &Walk,
    first_step: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    cube_slot: usize,
    active_cubes: usize,
    run_queries: usize,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) {
    let slot_box = store_fragment_plane_partials::<EA, EV, N>(
        planes,
        run,
        cube_slot,
        slot_out,
        slot_max,
        slot_sum,
        microkernel.layout,
        microkernel.plane.seq_q(),
        splits,
    );

    // Full cube barrier + device fence: every plane's partial lands at device scope before unit 0
    // counts the cube in.
    sync_storage();

    let box_queries = microkernel.seq_q();
    let counter = slot_box.head_index * slot_max.shape(3).div_ceil(box_queries)
        + slot_box.first_query / box_queries;
    let arrived = count_shared_arrival(arrivals, counter);

    // Uniform across the cube: only the box's last active cube merges.
    if arrived as usize + 1 == active_cubes {
        merge_shared_holder_slots::<EA, E, N>(
            first_step,
            out,
            logsumexp,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            counter,
            active_cubes,
            run_queries,
            microkernel,
            splits,
            value_dim,
        );
    }
}

/// Write this holder's partial, count arrival, and merge every holder's slots when last.
#[cube]
fn record_shared_holder_partial<EA: Float, EV: Float, E: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    holder: usize,
    holders: usize,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) {
    store_fragment_plane_partials::<EA, EV, N>(
        planes,
        &cube.walk(),
        holder,
        slot_out,
        slot_max,
        slot_sum,
        microkernel.layout,
        microkernel.plane.seq_q(),
        splits,
    );

    // Full cube barrier + device fence: every plane's partial lands at device scope before unit 0
    // counts the cube in.
    sync_storage();

    let arrived = count_shared_arrival(arrivals, counter);

    // Uniform across the cube: only the box's last cube merges.
    if arrived as usize + 1 == holders {
        let run_queries = slot_max.shape(3);
        merge_shared_holder_slots::<EA, E, N>(
            cube,
            out,
            logsumexp,
            slot_out,
            slot_max,
            slot_sum,
            arrivals,
            counter,
            holders,
            run_queries,
            microkernel,
            splits,
            value_dim,
        );
    }
}

/// Atomically increment `arrivals[counter]` from unit 0 and broadcast the prior count to the cube.
///
/// # Assumptions
///
/// - `counter < arrivals.len()`.
/// - Every unit in the cube calls this function uniformly.
/// - Every unit in the cube either terminates the launch or executes `sync_cube()` before calling
///   this function again or reusing its shared-memory slot.
#[cube]
fn count_shared_arrival(arrivals: &[Atomic<u32>], counter: usize) -> u32 {
    let mut arrived = Shared::<[u32]>::new_slice(1usize);
    if UNIT_POS == 0 {
        arrived[0] = arrivals[counter].fetch_add(1u32);
    }
    sync_cube();
    arrived[0]
}

/// Acquire every holder's partials, merge them into `out` and `logsumexp` (clamped to
/// `run_queries`), and reset the box's arrival counter. When
/// `microkernel.layout.planes_along_values > 1`, each value plane merges its disjoint `DV` slice in
/// parallel and only the `DV`-origin-zero plane writes `logsumexp`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn merge_shared_holder_slots<EA: Float, E: Float, N: Size>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    arrivals: &[Atomic<u32>],
    counter: usize,
    holders: usize,
    run_queries: usize,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) {
    // What every other holder stored is acquired before it is read.
    sync_storage();

    let queries = microkernel.plane.seq_q();
    let plane_val_dim = value_dim / microkernel.layout.planes_along_values;
    // A slot for each holder, as many as the cubes along the box's keys.
    let merge = comptime!(PlaneOnlineSoftmaxMergeMicrokernel::counted(
        microkernel.units,
        plane_val_dim,
        splits,
        queries
    ));

    for plane in cube.planes() {
        let plane_box =
            plane_slot_box::<EA>(slot_max, &plane, queries).in_output_run(0usize, run_queries);
        let (dv_origin, write_lse) =
            plane_dv_origin_and_is_first(&plane, microkernel.layout.planes_along_values);

        merge.runtime().merge_slot_slice_rows::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            &out.at(&plane),
            &logsumexp.clone().map(|logsumexp| logsumexp.at(&plane)),
            plane_box.first_row,
            plane_box.seq_q,
            holders,
            dv_origin,
            value_dim,
            write_lse,
        );
    }

    if UNIT_POS == 0 {
        arrivals[counter].store(0u32);
    }
}

/// A cube's planes over `run` of `make_walk()`: its query staged once, its keys and values a
/// stage at a time through the ring for every plane, as they are stored, each plane taking its
/// part of every stage into its rows of one head with the plane fragment microkernel. Returns
/// the planes' rows as the walk leaves them, the keys' per-tensor scale on the score the softmax
/// reads and the values' on the output's sum (`StagedCache`), for the level above to end.
///
/// When `bias.unmasked` is present, the unmasked interior runs pipelined through `stages.walk`
/// and the short leading and trailing boundary steps run one stage at a time through
/// [`TAIL_SLOT`], avoiding a second pipelined schedule and its duplicate step body and register
/// buffers. When absent (under a per-cell mask, a distance bias or a window narrower than one
/// stage), the whole walk carries `bias.masked` and runs pipelined.
///
/// `out` and `query`, which span no key, are windowed to the cube's box; `key`, `value` and
/// `bias` are read at the walk's regions, each stage of them held as `storage`, the unmasked
/// steps summed with no bias ([`StepBias`]). The cube meets on the ring's `sync_cube`, its
/// planes each on their own `sync_plane`.
#[cube]
fn staged_walk<EA: Float, EV: Float>(
    make_walk: impl Fn() -> Walk,
    run: StepRun,
    out: &Tile,
    query: &Tile,
    key: &Tile,
    value: &Tile,
    bias: &StepBias,
    scale: EA,
    #[comptime] microkernel: CubeStagedDualContractMicrokernel,
    #[comptime] storage: StageStorage,
) -> PlaneFragmentDualContract<EA, EV> {
    let walk = make_walk();
    let mut planes = open_fragment_planes::<EA, EV>(&walk, query, out, key, value, microkernel);

    sync_staged_query(microkernel.plane.query_holder());

    let decoded = comptime!(Some(microkernel.plane.decoded_stage()));
    let cache = planes.cache();
    // The stages hold the keys and values as stored, without the scales the planes' sums take
    // out of them.
    let mut stages = Stages::smem(
        &walk,
        &cache.key,
        &cache.value,
        storage,
        microkernel.pipelining,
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
    // ([`walk_then_shared_memory`](CubeStagedDualContractMicrokernel::walk_then_shared_memory)).
    stages.free();
    sync_cube();

    planes
}

/// Synchronize the cube after opening fragment planes only when the query was staged into shared
/// memory; register-held queries write nothing to shared memory.
///
/// # Assumptions
///
/// - When `holder == LhsHolder::Stage`, every unit in the cube calls this function uniformly.
#[cube]
fn sync_staged_query(#[comptime] holder: LhsHolder) {
    if comptime!(holder == LhsHolder::Stage) {
        sync_cube();
    }
}

/// Every plane's rows of `cube` normalized and written into `out`, `cube`'s window of the
/// output. The softmax and the output read how many planes share a plane's rows off the
/// plane's region of the walk's first step, whether or not the walk took one. Planes that split
/// the same rows' keys meet here: the softmax merges their rows' state
/// ([`OnlineSoftmax::normalizer`](cubecl::tile::ops::softmax::OnlineSoftmax::normalizer)), and
/// the output sums their products
/// ([`PlanesOutput`](cubecl::tile::kind::PlanesOutput)).
#[cube]
fn store_fragment_rows<EA: Float, EV: Float>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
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

/// Merge and normalize `ScoreHolder::Fragments` planes that split keys within one cube
/// (`layout.planes_along_keys > 1`), supporting arbitrary `layout.planes_along_values >= 1` and
/// `layout.row_groups() >= 1`: each key-split plane publishes its per-row softmax `(max, sum)`
/// into shared memory, every plane rescales its fragment accumulator in registers to the merged
/// normalizer, `PlanesOutput` sums the rescaled partials cyclically in shared memory without
/// atomics and writes vectorized outputs into `out`, and the `(coord(S) == 0, DV == 0)` plane
/// writes `logsumexp` when requested.
///
/// # Assumptions
///
/// - `layout.planes_along_keys > 1`, `cube`'s immediate child level is plane-scoped matching
///   `planes`, `out` (and `logsumexp` when present) matches `cube`, and every unit in the cube
///   calls this function uniformly.
#[cube]
fn store_merged_fragment_box_rows<EA: Float, EV: Float>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] seq_q: usize,
) {
    let splits = layout.planes_along_keys;
    let first = cube.walk().region(0);
    let max_plane =
        Tile::scratch::<EA>(&first.walk(), comptime!(vec![G, Q]), StageStorage::STRIDED);
    let sum_plane =
        Tile::scratch::<EA>(&first.walk(), comptime!(vec![G, Q]), StageStorage::STRIDED);
    let mut shared_max = Shared::<[EA]>::new_slice(comptime!(layout.row_groups() * splits * seq_q));
    let mut shared_sum = Shared::<[EA]>::new_slice(comptime!(layout.row_groups() * splits * seq_q));

    publish_plane_softmax_rows::<EA, EV>(
        planes,
        cube,
        &max_plane,
        &sum_plane,
        &mut shared_max,
        &mut shared_sum,
        layout,
        seq_q,
    );

    // Publish every plane's softmax state in `shared_max` and `shared_sum` across the cube before
    // any plane reads another split's state.
    sync_cube();

    let mut output = out.planes_output::<EA>(cube);
    let with_lse = comptime!(logsumexp.is_some());

    for plane in cube.planes() {
        let group = row_group(&plane, layout);
        let own_split = plane.coord(S);
        let (factors, merged_lse) = merged_fragment_row_scales_and_lse::<EA>(
            &shared_max,
            &shared_sum,
            group,
            own_split,
            splits,
            seq_q,
            with_lse,
        );
        let sum = planes.rescale_sum_rows(&plane, &factors);
        output.drain(&sum, &plane);
        write_merged_fragment_logsumexp::<EA>(
            logsumexp,
            &plane,
            &merged_lse,
            own_split,
            layout.planes_along_values,
            seq_q,
        );
    }

    output.write();
}

/// Publish each `(row_group, coord(S))` plane's running `(max, sum)` rows into `shared_max` and
/// `shared_sum` through plane-scoped scratch tiles.
///
/// # Assumptions
///
/// - `max_plane` and `sum_plane` are plane-scoped shared-memory tiles of `seq_q` elements at `EA`,
///   `shared_max` and `shared_sum` hold at least `layout.row_groups() * layout.planes_along_keys
///   * seq_q` entries, and every unit in the cube calls this function uniformly.
#[cube]
fn publish_plane_softmax_rows<EA: Float, EV: Float>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    cube: &Region,
    max_plane: &Tile,
    sum_plane: &Tile,
    shared_max: &mut Shared<[EA]>,
    shared_sum: &mut Shared<[EA]>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] seq_q: usize,
) {
    for plane in cube.planes() {
        let (_, is_first_dv) = plane_dv_origin_and_is_first(&plane, layout.planes_along_values);
        let mut max_tile = max_plane.clone();
        let mut sum_tile = sum_plane.clone();
        store_first_dv_softmax_rows::<EA, EV>(
            planes,
            &plane,
            &mut max_tile,
            &mut sum_tile,
            is_first_dv,
        );
        sync_plane();
        copy_first_dv_softmax_rows::<EA>(
            &max_tile,
            &sum_tile,
            shared_max,
            shared_sum,
            &plane,
            is_first_dv,
            layout,
            seq_q,
        );
    }
}

/// Store `plane`'s running softmax `(max, sum)` rows into `max_tile` and `sum_tile` when
/// `is_first_dv` holds.
///
/// # Assumptions
///
/// - `plane` is a plane region of the walk `planes` was opened over, `max_tile` and `sum_tile`
///   are plane-scoped shared-memory tiles of `seq_q` elements at `EA`, and every unit of `plane`
///   passes the same `is_first_dv`.
#[cube]
fn store_first_dv_softmax_rows<EA: Float, EV: Float>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    plane: &Region,
    max_tile: &mut Tile,
    sum_tile: &mut Tile,
    is_first_dv: bool,
) {
    if is_first_dv {
        planes.store_softmax_rows(plane, max_tile, sum_tile);
    }
}

/// Copy `plane`'s `seq_q` per-row `(max, sum)` entries into `shared_max` and `shared_sum` when
/// `is_first_dv` holds.
///
/// # Assumptions
///
/// - `max_tile` and `sum_tile` hold `plane`'s published `(max, sum)` rows after `sync_plane()`,
///   `shared_max` and `shared_sum` hold at least `layout.row_groups() * layout.planes_along_keys
///   * seq_q` entries, and every unit of `plane` passes the same `is_first_dv`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn copy_first_dv_softmax_rows<EA: Float>(
    max_tile: &Tile,
    sum_tile: &Tile,
    shared_max: &mut Shared<[EA]>,
    shared_sum: &mut Shared<[EA]>,
    plane: &Region,
    is_first_dv: bool,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] seq_q: usize,
) {
    let base = (row_group(plane, layout) * layout.planes_along_keys + plane.coord(S)) * seq_q;
    if is_first_dv {
        copy_plane_softmax_rows::<EA>(max_tile, sum_tile, shared_max, shared_sum, base, seq_q);
    }
}

/// Copy `seq_q` per-row `(max, sum)` entries from plane-scoped scratch tiles into `shared_max` and
/// `shared_sum` starting at `base`.
///
/// # Assumptions
///
/// - `base + seq_q <= shared_max.len()`, `base + seq_q <= shared_sum.len()`, and `max_tile` and
///   `sum_tile` hold `seq_q` published `EA` entries.
#[cube]
fn copy_plane_softmax_rows<EA: Float>(
    max_tile: &Tile,
    sum_tile: &Tile,
    shared_max: &mut Shared<[EA]>,
    shared_sum: &mut Shared<[EA]>,
    base: usize,
    #[comptime] seq_q: usize,
) {
    if comptime!(seq_q == 1) {
        copy_single_plane_softmax_row::<EA>(max_tile, sum_tile, shared_max, shared_sum, base);
    } else {
        copy_multi_plane_softmax_rows::<EA>(
            max_tile, sum_tile, shared_max, shared_sum, base, seq_q,
        );
    }
}

/// Fast path for `seq_q == 1`: lane 0 copies the single `(max, sum)` entry directly without a
/// strided loop.
///
/// # Assumptions
///
/// - `base < shared_max.len()` and `base < shared_sum.len()`.
#[cube]
fn copy_single_plane_softmax_row<EA: Float>(
    max_tile: &Tile,
    sum_tile: &Tile,
    shared_max: &mut Shared<[EA]>,
    shared_sum: &mut Shared<[EA]>,
    base: usize,
) {
    if UNIT_POS_PLANE == 0 {
        copy_plane_softmax_row_at::<EA>(max_tile, sum_tile, shared_max, shared_sum, base, 0usize);
    }
}

/// Strided plane copy of `seq_q` per-row `(max, sum)` entries into `shared_max` and `shared_sum`.
///
/// # Assumptions
///
/// - `base + seq_q <= shared_max.len()` and `base + seq_q <= shared_sum.len()`.
#[cube]
fn copy_multi_plane_softmax_rows<EA: Float>(
    max_tile: &Tile,
    sum_tile: &Tile,
    shared_max: &mut Shared<[EA]>,
    shared_sum: &mut Shared<[EA]>,
    base: usize,
    #[comptime] seq_q: usize,
) {
    let mut r = UNIT_POS_PLANE as usize;
    while r < seq_q {
        copy_plane_softmax_row_at::<EA>(max_tile, sum_tile, shared_max, shared_sum, base, r);
        r += PLANE_DIM as usize;
    }
}

/// Copy row `r` from plane-scoped `(max_tile, sum_tile)` into `shared_max[base + r]` and
/// `shared_sum[base + r]`.
///
/// # Assumptions
///
/// - `r < seq_q` and `base + r` is in bounds of `shared_max` and `shared_sum`.
#[cube]
fn copy_plane_softmax_row_at<EA: Float>(
    max_tile: &Tile,
    sum_tile: &Tile,
    shared_max: &mut Shared<[EA]>,
    shared_sum: &mut Shared<[EA]>,
    base: usize,
    r: usize,
) {
    let max_flat = max_tile.flat::<EA, Const<1>>();
    let sum_flat = sum_tile.flat::<EA, Const<1>>();
    shared_max[base + r] = max_flat.read(r).extract(0usize);
    shared_sum[base + r] = sum_flat.read(r).extract(0usize);
}

/// Exponential rescale weight `exp(split_max - merged_max)` for one key-split partial, or zero
/// when `split_sum <= 0`.
#[cube]
fn split_row_weight<EA: Float>(split_max: EA, split_sum: EA, merged_max: EA) -> EA {
    let log2_e = EA::new(LOG2_E);
    let zero = EA::from_int(0);
    select(
        split_sum > zero,
        ((split_max - merged_max) * log2_e).exp2(),
        zero,
    )
}

/// Merged `(max, sum)` for row `r` of `group` across `0..splits`.
///
/// # Assumptions
///
/// - `group_base + splits * seq_q <= shared_max.len()` and `<= shared_sum.len()`, and `r < seq_q`.
#[cube]
fn merged_fragment_row_state<EA: Float>(
    shared_max: &Shared<[EA]>,
    shared_sum: &Shared<[EA]>,
    group_base: usize,
    r: usize,
    #[comptime] splits: usize,
    #[comptime] seq_q: usize,
) -> (EA, EA) {
    let mut merged_max = EA::min_value();
    #[unroll]
    for s in 0..splits {
        merged_max = max(merged_max, shared_max[group_base + s * seq_q + r]);
    }
    let mut merged_sum = EA::from_int(0);
    #[unroll]
    for s in 0..splits {
        let idx = group_base + s * seq_q + r;
        let split_sum = shared_sum[idx];
        let weight = split_row_weight::<EA>(shared_max[idx], split_sum, merged_max);
        merged_sum += weight * split_sum;
    }
    (merged_max, merged_sum)
}

/// Compute `factors[r] = exp(m_own - M) / L` (zero where `l_own == 0` or `L == 0`) and, when
/// `with_lse` holds, `merged_lse[r] = M + ln(L)` (or `EA::min_value()` where `L == 0`) for every
/// row `0..seq_q` of `group` across `0..splits` in one pass.
///
/// # Assumptions
///
/// - `own_split < splits` and `(group + 1) * splits * seq_q` fits in `shared_max` and `shared_sum`.
#[cube]
fn merged_fragment_row_scales_and_lse<EA: Float>(
    shared_max: &Shared<[EA]>,
    shared_sum: &Shared<[EA]>,
    group: usize,
    own_split: usize,
    #[comptime] splits: usize,
    #[comptime] seq_q: usize,
    #[comptime] with_lse: bool,
) -> (Array<EA>, Array<EA>) {
    let mut factors = Array::<EA>::new(seq_q);
    let lse_len = comptime!(match with_lse {
        true => seq_q,
        false => 1usize,
    });
    let mut merged_lse = Array::<EA>::new(lse_len);
    let group_base = group * splits * seq_q;
    let zero = EA::from_int(0);

    #[unroll]
    for r in 0..seq_q {
        let (merged_max, merged_sum) =
            merged_fragment_row_state::<EA>(shared_max, shared_sum, group_base, r, splits, seq_q);
        let own_idx = group_base + own_split * seq_q + r;
        let own_weight =
            split_row_weight::<EA>(shared_max[own_idx], shared_sum[own_idx], merged_max);
        factors[r] = select(merged_sum > zero, own_weight / merged_sum, zero);
        if comptime!(with_lse) {
            merged_lse[r] = merged_logsumexp::<EA>(merged_max, merged_sum);
        }
    }

    (factors, merged_lse)
}

/// Write precomputed `merged_lse` into `logsumexp` from the `(coord(S) == 0, DV == 0)` plane when
/// `logsumexp` is present.
///
/// # Assumptions
///
/// - When `logsumexp` is `Some`, `merged_lse` holds `seq_q` merged logsumexp values for `plane`'s
///   row group.
#[cube]
fn write_merged_fragment_logsumexp<EA: Float>(
    logsumexp: &ComptimeOption<Tile>,
    plane: &Region,
    merged_lse: &Array<EA>,
    own_split: usize,
    #[comptime] planes_along_values: usize,
    #[comptime] seq_q: usize,
) {
    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => write_merged_fragment_logsumexp_rows::<EA>(
            logsumexp,
            plane,
            merged_lse,
            own_split,
            planes_along_values,
            seq_q,
        ),
        ComptimeOption::None => {}
    }
}

/// Write `merged_lse` for `plane`'s row group from the `(coord(S) == 0, DV == 0)` plane into
/// `logsumexp`.
///
/// # Assumptions
///
/// - `merged_lse` holds `seq_q` merged logsumexp values for `plane`'s row group, and `logsumexp`
///   spans `plane`.
#[cube]
fn write_merged_fragment_logsumexp_rows<EA: Float>(
    logsumexp: &Tile,
    plane: &Region,
    merged_lse: &Array<EA>,
    own_split: usize,
    #[comptime] planes_along_values: usize,
    #[comptime] seq_q: usize,
) {
    let (_, is_first_dv) = plane_dv_origin_and_is_first(plane, planes_along_values);
    if own_split == 0usize && is_first_dv {
        logsumexp.at(plane).set_cells(merged_lse, seq_q);
    }
}
