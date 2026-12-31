use super::CubeUnstagedDualContractMicrokernel;
use crate::codebook::{CodebookStepReader, CodebookStepReaderExpand};
use crate::dual_contract::walkers::{
    PlaneShuffleDualContract, row_group, split_planes_in_slots, store_shuffle_plane_partials,
    walk_pages, walk_reading_ahead,
};
use crate::dual_contract::{S, StepRange, VisibleSteps};
use crate::online_softmax_merge::SplitStateBox;
use cubecl::tile::{Region, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`CubeUnstagedDualContractMicrokernel::dual_contract`].
#[cube]
pub fn cube_unstaged_dual_contract_microkernel<
    EA: Float,
    E: Float,
    EO: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    steps: StepRange,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
) {
    if microkernel.layout.planes_along_keys == 1 {
        planes_on_their_rows::<EA, E, EO, N, K, L>(
            cube,
            out,
            logsumexp,
            query,
            key,
            value,
            visible,
            steps,
            scale,
            value_dim,
            microkernel,
        );
    } else {
        merge_plane_rows::<EA, E, EO, N, K, L>(
            cube,
            out,
            logsumexp,
            query,
            key,
            value,
            visible,
            steps,
            scale,
            value_dim,
            microkernel,
        );
    }
}

/// The body of [`CubeUnstagedDualContractMicrokernel::dual_contract_partial`]: the cube's run walked
/// with planes that read their keys where they lie (`unstaged_walk`), then each plane's partial left
/// in its slot.
#[cube]
pub fn cube_unstaged_dual_contract_partial_microkernel<
    EA: Float,
    E: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    run: Walk,
    cube_slot: usize,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    scale: EA,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
    #[comptime] splits: usize,
    #[comptime] value_dim: usize,
) -> SplitStateBox {
    let mut planes = unstaged_walk::<EA, E, N, K, L>(
        &run,
        query,
        key,
        value,
        visible,
        scale,
        value_dim,
        microkernel,
    );

    store_shuffle_plane_partials::<EA, N>(
        &mut planes,
        &run,
        cube_slot,
        slot_out,
        slot_max,
        slot_sum,
        microkernel.layout,
        microkernel.planes_merge_over(value_dim),
        splits,
    )
}

/// A cube's planes over every region of `walk`, already ranged to its visible steps or pages
/// (`over_pages`), each plane reading its part of every step's keys and values where they lie
/// into its rows of one head with the plane shuffle. Returns the planes' rows as the walk leaves
/// them, for the level above to end.
///
/// `query`, which spans no key, is windowed to the cube's box; `key` and `value` are where each
/// step's lines come from ([`CodebookStepReader`]), `value_dim` elements of a value, each row seeing the
/// keys `visible` admits. The planes meet nowhere.
#[cube]
fn unstaged_walk<
    EA: Float,
    E: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    walk: &Walk,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
) -> PlaneShuffleDualContract<EA, N> {
    let mut planes = PlaneShuffleDualContract::<EA, N>::open::<E, K::Element>(
        walk,
        query,
        scale,
        key.per_tensor_scale(),
        value_dim,
        microkernel.plane,
    );

    let first_step = walk.region(0);
    let seen_by_all = visible.seen_by_all(&first_step, microkernel.seq_q());
    let keys = microkernel.seq_kv();

    if microkernel.page_steps.is_some() {
        walk_pages::<EA, N, K, L>(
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
        walk_reading_ahead::<EA, N, K, L>(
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

/// Each plane holding its rows alone, one plane along the keys. Over steps, the plane shuffle's
/// own task
/// ([`dual_contract`](crate::dual_contract::plane::PlaneShuffleDualContractMicrokernel::dual_contract)) on the
/// cube's region, each plane its window of it; over pages, the cube's walk of them, then each
/// plane's rows stored.
#[cube]
fn planes_on_their_rows<
    EA: Float,
    E: Float,
    EO: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    steps: StepRange,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
) {
    if microkernel.page_steps.is_some() {
        let walk = cube.walk().range(steps.first_step, steps.step_count);
        let mut planes = unstaged_walk::<EA, E, N, K, L>(
            &walk,
            query,
            key,
            value,
            visible,
            scale,
            value_dim,
            microkernel,
        );
        planes.store::<EO>(cube, out, logsumexp);
    } else {
        let plane = microkernel.plane;
        plane.runtime().dual_contract::<EA, E, EO, N, K, L>(
            cube, out, logsumexp, query, key, value, visible, steps, scale, value_dim,
        );
    }
}

/// The planes that split the same rows' keys: the cube's walk ([`unstaged_walk`]), then the
/// planes meeting in slots of shared memory, each merging its share of them into `out`, and into
/// `logsumexp` where the caller asks for it.
#[cube]
fn merge_plane_rows<
    EA: Float,
    E: Float,
    EO: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    cube: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    steps: StepRange,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: CubeUnstagedDualContractMicrokernel,
) {
    let walk = cube.walk().range(steps.first_step, steps.step_count);
    let mut planes = unstaged_walk::<EA, E, N, K, L>(
        &walk,
        query,
        key,
        value,
        visible,
        scale,
        value_dim,
        microkernel,
    );
    let merge = microkernel.planes_merge_over(value_dim);
    let layout = microkernel.layout;
    let (mut slot_out, mut slot_max, mut slot_sum) =
        split_planes_in_slots::<EA, N>(&mut planes, &cube.walk(), layout, merge);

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
