use crate::attention::cube::CubePlaneLayout;
use crate::attention::walkers::{
    PlaneFragmentAttention, PlaneFragmentAttentionExpand, PlaneShuffleAttention,
    PlaneShuffleAttentionExpand,
};
use crate::attention::{B, G, KV, Q, S};
use crate::split_keys_merge::SlotBox;
use crate::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use cubecl::tile::{Region, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// A cube's planes, fragments or shuffles, as the cube leaves their rows in slots once the walk
/// ends.
#[cube]
pub trait CubeSlotPlanes<EA: Float, N: Size>: CubeType {
    /// `plane`'s own rows of the region of `walk`'s first step left undivided in slots, the first
    /// `rows` of them: row `r`'s running max, running sum and output at slot `first_slot + r ·
    /// row_stride` of `slot_max`, `slot_sum` and `slot_out`, laid out as
    /// [`SlotBox`](crate::split_keys_merge::SlotBox) states. A plane meets no other here: planes
    /// that split the same rows' keys are merged from their slots by the level above.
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

/// Every plane of a cube laid out as `layout` leaving its queries' partial in the cube's slot,
/// `cube_slot` of `splits`: planes splitting the same queries' keys merge into it first, as
/// `merge` does ([`CubeSlotPlanes::store_partial`]). Returns the box as the slots hold it, `run`'s
/// first step's. The slots lie as [`SlotBox`] states.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn store_plane_partials<EA: Float, N: Size, P: CubeSlotPlanes<EA, N>>(
    planes: &mut P,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[comptime] splits: usize,
) -> SlotBox {
    let queries = merge.queries();
    let first = run.region(0);
    let slot_box = plane_slot_box::<EA>(
        slot_max,
        &first,
        comptime!(queries * layout.planes_along_queries),
    );

    if layout.planes_along_keys == 1 {
        store_plane_rows::<EA, N, P>(
            planes, run, cube_slot, slot_out, slot_max, slot_sum, queries, splits,
        );
    } else {
        merge_plane_rows::<EA, N, P>(
            planes, run, cube_slot, slot_out, slot_max, slot_sum, layout, merge, splits,
        );
    }

    slot_box
}

/// Every plane's own rows of `walk` left undivided in slots of shared memory, laid out as `merge`
/// reads them, its planes laid out as `layout`: the slots of a group of planes holding the same
/// rows side by side, one for each plane splitting their keys
/// ([`CubeSlotPlanes::store_partial`]). Returns the slots, once every plane's partial has landed,
/// for the planes to merge. A meeting of the cube.
#[cube]
#[allow(
    clippy::type_complexity,
    reason = "the slots' output, maxima and sums, as every reader of slots takes them"
)]
pub fn split_planes_in_slots<EA: Float, N: Size, P: CubeSlotPlanes<EA, N>>(
    planes: &mut P,
    walk: &Walk,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
) -> (Shared<[Vector<EA, N>]>, Shared<[EA]>, Shared<[EA]>) {
    let queries = merge.queries();
    let splits = merge.splits();
    let slots = comptime!(layout.planes() * queries);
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

/// The box of slots of `queries` queries from `region`'s origin, laid out as [`SlotBox`] states.
#[cube]
pub fn plane_slot_box<EA: Float>(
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

/// The group of planes holding `plane`'s rows, among a cube laid out as `layout`: its head along
/// every plane of a head's queries.
#[cube]
pub fn row_group(plane: &Region, #[comptime] layout: CubePlaneLayout) -> usize {
    plane.coord(G) * layout.planes_along_queries + plane.coord(Q)
}

/// [`store_plane_partials`] where one plane holds a group of rows: each plane leaves its own rows
/// in the cube's slot.
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_plane_rows<EA: Float, N: Size, P: CubeSlotPlanes<EA, N>>(
    planes: &mut P,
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

/// [`store_plane_partials`] where planes split the same rows' keys: they meet in shared slots, and
/// each merges its share of them into the cube's slot.
#[cube]
#[allow(clippy::too_many_arguments)]
fn merge_plane_rows<EA: Float, N: Size, P: CubeSlotPlanes<EA, N>>(
    planes: &mut P,
    run: &Walk,
    cube_slot: usize,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] layout: CubePlaneLayout,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[comptime] splits: usize,
) {
    let queries = merge.queries();
    let (mut shared_out, mut shared_max, mut shared_sum) =
        split_planes_in_slots::<EA, N, P>(planes, run, layout, merge);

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
