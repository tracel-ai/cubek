use crate::dual_contract::cube::CubePlaneLayout;
use crate::dual_contract::walkers::{
    FragmentPartialScratch, PlaneFragmentDualContract, PlaneShuffleDualContract,
};
use crate::dual_contract::{B, DV, G, KV, Q, S};
use crate::online_softmax_merge::SplitStateBox;
use crate::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubecl::tile::{Region, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// Every fragment plane of a cube laid out as `layout` leaving its queries' partial in the cube's
/// slot, `cube_slot` of `splits`. When `layout.row_groups() == 1` (e.g. decode), all value planes
/// drain their disjoint `DV` slices in parallel through one cube-scoped `[1, seq_q, val_dim]`
/// scratch tile with no `sync_cube()` turns; otherwise planes drain in turns through one
/// cube-owned single-plane scratch so shared memory stays independent of head and query plane
/// counts. When `layout.planes_along_values > 1`, only the `DV`-origin-zero plane writes
/// `slot_max` and `slot_sum`.
///
/// # Assumptions
///
/// - `layout.planes_along_keys == 1`.
/// - `run`'s immediate child level is
///   [`ComputeScope::Plane`](cubecl::tile::space::ComputeScope::Plane).
/// - Every unit in the cube calls this function uniformly.
/// - `cube_slot < splits`, `slot_out` is vectorized at `N` dividing each plane's `DV` slice, and
///   `slot_out`, `slot_max`, and `slot_sum` are sized for `[B, KV, G, Q, splits, DV]` and
///   `[B, KV, G, Q, splits]`.
/// - Every unit in the cube either terminates the launch or executes `sync_cube()` before
///   re-entering this function or reusing its shared-memory scratch.
///
/// # Guarantees
///
/// - Writes every plane's unnormalized partial rows into `cube_slot` of `slot_out` and, from the
///   `DV`-origin-zero plane of each row group, its running `(max, sum)` into `slot_max` and
///   `slot_sum`.
/// - Returns the cube's [`SplitStateBox`] covering `queries * layout.planes_along_queries` rows.
#[cube]
pub fn store_fragment_plane_partials<EA: Float, EV: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] queries: usize,
    #[comptime] splits: usize,
) -> SplitStateBox {
    comptime!(assert_eq!(
        layout.planes_along_keys, 1,
        "store_fragment_plane_partials requires planes_along_keys == 1"
    ));

    let first = run.region(0);
    let slot_box = plane_slot_box::<EA>(slot_max, &first, queries * layout.planes_along_queries);

    if comptime!(layout.row_groups() == 1) {
        store_single_group_fragment_partials::<EA, EV, N>(
            planes, run, cube_slot, slot_out, slot_max, slot_sum, layout, queries, splits,
        );
    } else {
        store_multi_group_fragment_partials::<EA, EV, N>(
            planes, run, &first, cube_slot, slot_out, slot_max, slot_sum, layout, queries, splits,
        );
    }

    slot_box
}

/// Parallel drain for a single row group (`layout.row_groups() == 1`): every value plane owns a
/// disjoint `DV` slice inside one cube-scoped `[1, seq_q, val_dim]` scratch tile and drains
/// simultaneously with no `sync_cube()` turns.
///
/// # Assumptions
///
/// - `layout.row_groups() == 1`, `layout.planes_along_keys == 1`, `run`'s immediate child level is
///   `ComputeScope::Plane`, `cube_slot < splits`, and every unit in the cube calls this uniformly
///   and either terminates the launch or executes `sync_cube()` before reusing its shared memory.
#[cube]
fn store_single_group_fragment_partials<EA: Float, EV: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] queries: usize,
    #[comptime] splits: usize,
) {
    let out_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q, DV]), StageStorage::STRIDED);
    let max_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q]), StageStorage::STRIDED);
    let sum_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q]), StageStorage::STRIDED);

    for plane in run.planes() {
        let scratch = FragmentPartialScratch {
            out: out_scratch.at(&plane),
            max: max_scratch.at(&plane),
            sum: sum_scratch.at(&plane),
        };
        drain_fragment_plane_partial::<EA, EV, N>(
            planes, &plane, &scratch, slot_out, slot_max, slot_sum, cube_slot, layout, queries,
            splits,
        );
    }
}

/// Turn-by-turn drain for multiple row groups (`layout.row_groups() > 1`) through one single-plane
/// `smem_box()` scratch window.
///
/// # Assumptions
///
/// - `layout.planes_along_keys == 1`, `first` is `run.region(0)`, `run`'s immediate child level is
///   `ComputeScope::Plane`, `cube_slot < splits`, and every unit in the cube calls this uniformly.
#[cube]
fn store_multi_group_fragment_partials<EA: Float, EV: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    run: &Walk,
    first: &Region,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] queries: usize,
    #[comptime] splits: usize,
) {
    let turns = layout.planes();
    let out_scratch = planes.sum_at(&first.walk().region(0)).smem_box();
    let max_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q]), StageStorage::STRIDED);
    let sum_scratch = Tile::scratch::<EA>(run, comptime!(vec![G, Q]), StageStorage::STRIDED);

    for turn in 0..turns {
        for plane in run.planes() {
            let scratch = FragmentPartialScratch {
                out: out_scratch.clone(),
                max: max_scratch.at(&plane),
                sum: sum_scratch.at(&plane),
            };
            store_fragment_plane_turn::<EA, EV, N>(
                planes, &plane, &scratch, slot_out, slot_max, slot_sum, cube_slot, turn, layout,
                queries, splits,
            );
        }
        sync_partial_window(layout);
    }
}

/// Every shuffle plane of a cube laid out as `layout` leaving its queries' partial in the cube's
/// slot, `cube_slot` of `splits`: planes splitting the same queries' keys merge into it first, as
/// `merge` does. Returns the box as the slots hold it, `run`'s first step's. The slots lie as
/// [`SplitStateBox`] states.
#[cube]
pub fn store_shuffle_plane_partials<EA: Float, N: Size>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] merge: PlaneOnlineSoftmaxMergeMicrokernel,
    #[comptime] splits: usize,
) -> SplitStateBox {
    let queries = merge.queries();
    let first = run.region(0);
    let slot_box = plane_slot_box::<EA>(slot_max, &first, queries * layout.planes_along_queries);

    if layout.planes_along_keys == 1 {
        store_plane_rows::<EA, N>(
            planes, run, cube_slot, slot_out, slot_max, slot_sum, queries, splits,
        );
    } else {
        merge_plane_rows::<EA, N>(
            planes, run, cube_slot, slot_out, slot_max, slot_sum, layout, merge, splits,
        );
    }

    slot_box
}

/// Every shuffle plane's own rows of `walk` left undivided in slots of shared memory, laid out as
/// `merge` reads them, its planes laid out as `layout`: the slots of a group of planes holding the
/// same rows side by side, one for each plane splitting their keys. Returns the slots, once every
/// plane's partial has landed, for the planes to merge. A meeting of the cube.
#[cube]
#[allow(
    clippy::type_complexity,
    reason = "the slots' output, maxima and sums, as every reader of slots takes them"
)]
pub fn split_planes_in_slots<EA: Float, N: Size>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    walk: &Walk,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] merge: PlaneOnlineSoftmaxMergeMicrokernel,
) -> (Shared<[Vector<EA, N>]>, Shared<[EA]>, Shared<[EA]>) {
    let queries = merge.queries();
    let splits = merge.splits();
    let slots = layout.planes() * queries;
    let width = N::value();

    let mut slot_out =
        Shared::<[Vector<EA, N>]>::new_slice(comptime!(slots * (merge.val_dim() / width)));
    let mut slot_max = Shared::<[EA]>::new_slice(slots);
    let mut slot_sum = Shared::<[EA]>::new_slice(slots);

    for plane in walk.planes() {
        let group = row_group(&plane, layout);
        planes.store_partial(
            walk,
            &plane,
            &mut slot_out,
            &mut slot_max,
            &mut slot_sum,
            group * queries * splits + plane.coord(S),
            splits,
            queries,
        );
    }

    // Every plane's partial lands before any plane merges a row.
    sync_cube();

    (slot_out, slot_max, slot_sum)
}

/// The box of slots of `queries` queries from `region`'s origin, laid out as [`SplitStateBox`] states.
#[cube]
pub fn plane_slot_box<EA: Float>(
    slot_max: &mut Tensor<EA>,
    region: &Region,
    #[comptime] queries: usize,
) -> SplitStateBox {
    SplitStateBox::new::<EA>(
        slot_max,
        region.origin(B),
        region.origin(KV),
        region.origin(G),
        region.origin(Q),
        queries,
    )
}

/// The group of planes holding `plane`'s rows, among a cube laid out as `layout`: its head along
/// every plane of a head's queries.
#[cube]
pub fn row_group(plane: &Region, #[comptime] layout: CubePlaneLayout) -> usize {
    plane.coord(G) * layout.planes_along_queries + plane.coord(Q)
}

/// Returns `(dv_origin, is_first)` for `plane`: its `DV` origin and whether it owns the first
/// `DV` slice (and therefore writes per-row softmax state or `logsumexp`), or `(0, true)` when
/// values are not split across planes.
///
/// # Assumptions
///
/// - `planes_along_values >= 1`, and when `planes_along_values > 1`, `plane` spans `DV`.
///
/// # Guarantees
///
/// - Returns `(0, true)` when `planes_along_values == 1`, else `(plane.origin(DV), plane.origin(DV) == 0)`.
#[cube]
pub fn plane_dv_origin_and_is_first(
    plane: &Region,
    #[comptime] planes_along_values: usize,
) -> (usize, bool) {
    if planes_along_values > 1 {
        plane_dv_split_origin_and_is_first(plane)
    } else {
        (0usize.runtime(), true.runtime())
    }
}

/// Returns `(plane.origin(DV), plane.origin(DV) == 0)` for a value-split plane.
///
/// # Assumptions
///
/// - `plane` spans `DV`.
#[cube]
fn plane_dv_split_origin_and_is_first(plane: &Region) -> (usize, bool) {
    let origin = plane.origin(DV);
    (origin, origin == 0usize)
}

/// Unique partial-drain turn index for `plane` within a cube laid out as `layout`
/// (`layout.planes_along_keys == 1`).
///
/// # Assumptions
///
/// - `layout.planes_along_keys == 1`, and `plane` spans `DV` when `layout.planes_along_values > 1`.
#[cube]
fn fragment_plane_turn(plane: &Region, #[comptime] layout: CubePlaneLayout) -> usize {
    if layout.planes_along_values > 1 {
        row_group(plane, layout) * layout.planes_along_values + plane.coord(DV)
    } else {
        row_group(plane, layout)
    }
}

/// Drain `plane`'s partial through `scratch` when `plane`'s turn matches `turn`.
///
/// # Assumptions
///
/// - `plane` is a plane region of the walk `planes` was opened over.
/// - The single plane whose turn equals `turn` has exclusive access to `scratch` during this
///   call, and all units of `plane` execute uniformly.
/// - `cube_slot < splits`, and `slot_out`, `slot_max`, and `slot_sum` are sized for
///   `[B, KV, G, Q, splits, DV]` and `[B, KV, G, Q, splits]`.
#[cube]
fn store_fragment_plane_turn<EA: Float, EV: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    plane: &Region,
    scratch: &FragmentPartialScratch,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    cube_slot: usize,
    turn: usize,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] queries: usize,
    #[comptime] splits: usize,
) {
    let own_turn = fragment_plane_turn(plane, layout);
    if own_turn == turn {
        drain_fragment_plane_partial::<EA, EV, N>(
            planes, plane, scratch, slot_out, slot_max, slot_sum, cube_slot, layout, queries,
            splits,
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
#[cube]
fn drain_fragment_plane_partial<EA: Float, EV: Float, N: Size>(
    planes: &mut PlaneFragmentDualContract<EA, EV>,
    plane: &Region,
    scratch: &FragmentPartialScratch,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    cube_slot: usize,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] queries: usize,
    #[comptime] splits: usize,
) {
    let plane_box = plane_slot_box::<EA>(slot_max, plane, queries);
    let plane_value = comptime!(scratch.out.space().extent(DV));
    let total_value = plane_value * layout.planes_along_values;
    let (dv_origin, write_state) = plane_dv_origin_and_is_first(plane, layout.planes_along_values);

    planes.store_partial::<N>(
        plane,
        scratch,
        slot_out,
        slot_max,
        slot_sum,
        plane_box.first_row * splits + cube_slot,
        splits,
        plane_box.seq_q,
        dv_origin,
        write_state,
        total_value,
    );
}

/// Synchronize the cube between partial-drain turns when `layout` has more than one plane sharing
/// the single-plane scratch window.
///
/// # Assumptions
///
/// - Called uniformly by every unit in the cube outside any plane loop.
#[cube]
fn sync_partial_window(#[comptime] layout: CubePlaneLayout) {
    if layout.planes() > 1 {
        sync_cube();
    }
}

/// [`store_shuffle_plane_partials`] where one plane holds a group of rows: each plane leaves its
/// own rows in the cube's slot.
#[cube]
fn store_plane_rows<EA: Float, N: Size>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] queries: usize,
    #[comptime] splits: usize,
) {
    for plane in run.planes() {
        let plane_box = plane_slot_box::<EA>(slot_max, &plane, queries);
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

/// [`store_shuffle_plane_partials`] where planes split the same rows' keys: they meet in shared
/// slots, and each merges its share of them into the cube's slot.
#[cube]
fn merge_plane_rows<EA: Float, N: Size>(
    planes: &mut PlaneShuffleDualContract<EA, N>,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] merge: PlaneOnlineSoftmaxMergeMicrokernel,
    #[comptime] splits: usize,
) {
    let queries = merge.queries();
    let (mut shared_out, mut shared_max, mut shared_sum) =
        split_planes_in_slots::<EA, N>(planes, run, layout, merge);

    for plane in run.planes() {
        let plane_box = plane_slot_box::<EA>(slot_max, &plane, queries);
        merge.runtime().merge_rows_partial::<EA, N>(
            &mut shared_out,
            &mut shared_max,
            &mut shared_sum,
            slot_out,
            slot_max,
            slot_sum,
            row_group(&plane, layout) * queries,
            plane.coord(S),
            plane_box.first_row * splits + cube_slot,
            splits,
            plane_box.seq_q,
        );
    }
}
