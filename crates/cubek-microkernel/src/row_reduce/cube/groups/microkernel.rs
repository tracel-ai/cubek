use super::GroupReduce;
use crate::map::{eval_scalar_map, eval_scalar_map_with_prev, raise_global_amax_prechecked};
use crate::row_reduce::held_row::{HeldRow, window_optional};
use crate::row_reduce::{RowReduceAuxTiles, RowReduceProgram, RowReduceSecondPass};
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's rows, `group_count` of them, each owned by a group of units laid out as `share`
/// says: each unit reads its lines of the group's row (and optional `input1`) in `EI`, evaluates
/// `program.prologue`, writes optional `side_out`, reduces partials across its group under
/// `program.monoid` via `reduce`, evaluates `program.scalar_post`, optionally executes
/// `program.second_pass` over the held `EH` lines, writes `program.epilogue` in `EO` through
/// [`CubeStore`], and optionally reuses the group's shared slots to reduce and publish the row's
/// finite `amax`.
#[cube]
pub fn cube_groups_row_reduce_microkernel<EI: Float, EH: Float, EO: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    aux: &RowReduceAuxTiles,
    out: &Tile,
    side_out: &ComptimeOption<Tile>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalars: &Sequence<f32>,
    #[comptime] share: RunShare,
    #[comptime] reduce: GroupReduce,
    #[comptime] group_count: usize,
    #[comptime] program: RowReduceProgram,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<EO, N>(out.clone(), stage);
    let width = N::value();
    let row_lines = comptime!(share.lines_at_width(width));
    let dim_f32 = f32::cast_from(share.elements);
    let mut slots = alloc_group_slots(share.units, group_count, reduce);
    let sync_after_first = program.second_pass.is_some() || program.has_amax_output;
    let sync_after_second = program.has_amax_output;
    let sync_after_amax = false;

    for group in cube {
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);
        let input_group = input.at(&group);
        let input1_group = window_optional(input1, &group);
        let side_group = window_optional(side_out, &group);
        let mut row = HeldRow::<EH, N>::new(share);
        let partial = row.load::<EI>(
            &input_group,
            &input1_group,
            &side_group,
            unit,
            scalars,
            program,
        );
        let reduced = group_reduce(
            partial,
            &mut slots,
            slot,
            unit,
            share.units,
            reduce,
            program.monoid,
            sync_after_first,
        );
        let first_post = eval_scalar_map(reduced, dim_f32, scalars, program.scalar_post);
        let final_post = match program.second_pass {
            Some(second) => group_second_pass::<EH, N>(
                &mut row,
                &mut slots,
                slot,
                unit,
                first_post,
                dim_f32,
                scalars,
                share.units,
                reduce,
                second,
                sync_after_second,
            ),
            None => first_post,
        };

        let mut row_out = store.owner(&group, slot * row_lines);
        let aux_group = aux.window(&group);
        let local_amax =
            row.write::<EI, EO>(&aux_group, &mut row_out, unit, final_post, scalars, program);
        let row_in_bounds = input_group.flat::<EI, N>().is_in_bounds(0usize);
        publish_group_amax(
            local_amax,
            &mut slots,
            slot,
            unit,
            row_in_bounds,
            amax,
            share.units,
            reduce,
            sync_after_amax,
        );
    }

    store.finish();
}

#[cube]
fn group_second_pass<EH: Float, N: Size>(
    row: &mut HeldRow<EH, N>,
    slots: &mut ComptimeOption<Shared<[f32]>>,
    slot: usize,
    unit: usize,
    first_post: f32,
    dim_f32: f32,
    scalars: &Sequence<f32>,
    #[comptime] unit_count: usize,
    #[comptime] reduce: GroupReduce,
    #[comptime] second: RowReduceSecondPass,
    #[comptime] sync_after: bool,
) -> f32 {
    let partial2 = row.transform(unit, first_post, scalars, second);
    let reduced2 = group_reduce(
        partial2,
        slots,
        slot,
        unit,
        unit_count,
        reduce,
        second.monoid,
        sync_after,
    );
    eval_scalar_map_with_prev(reduced2, dim_f32, first_post, scalars, second.scalar_post)
}

#[cube]
fn alloc_group_slots(
    #[comptime] unit_count: usize,
    #[comptime] group_count: usize,
    #[comptime] reduce: GroupReduce,
) -> ComptimeOption<Shared<[f32]>> {
    match reduce {
        GroupReduce::Alone | GroupReduce::Shuffles => ComptimeOption::new_None(),
        GroupReduce::Planes { lane_count } => ComptimeOption::new_Some(Shared::<[f32]>::new_slice(
            group_count * (unit_count / lane_count),
        )),
        GroupReduce::Halving => {
            ComptimeOption::new_Some(Shared::<[f32]>::new_slice(group_count * unit_count))
        }
    }
}

/// Combines `partial` across a group of `unit_count` units under `monoid` using strategy `reduce`.
#[cube]
fn group_reduce(
    partial: f32,
    slots: &mut ComptimeOption<Shared<[f32]>>,
    slot: usize,
    unit: usize,
    #[comptime] unit_count: usize,
    #[comptime] reduce: GroupReduce,
    #[comptime] monoid: Monoid,
    #[comptime] sync_after: bool,
) -> f32 {
    match reduce {
        GroupReduce::Alone => partial,
        GroupReduce::Shuffles => shuffled_reduce(partial, unit_count, monoid),
        GroupReduce::Planes { lane_count } => planes_reduce(
            partial,
            slots.as_mut().unwrap(),
            slot,
            unit,
            unit_count,
            lane_count,
            monoid,
            sync_after,
        ),
        GroupReduce::Halving => halving_reduce(
            partial,
            slots.as_mut().unwrap(),
            slot,
            unit,
            unit_count,
            monoid,
            sync_after,
        ),
    }
}

#[cube]
fn shuffled_reduce(partial: f32, #[comptime] unit_count: usize, #[comptime] monoid: Monoid) -> f32 {
    let lanes = comptime!(UnitShare::Group {
        unit_bits: unit_count - 1,
    });
    lanes.reduce::<f32>(partial, monoid)
}

#[cube]
fn planes_reduce(
    partial: f32,
    slots: &mut Shared<[f32]>,
    slot: usize,
    unit: usize,
    #[comptime] unit_count: usize,
    #[comptime] lane_count: usize,
    #[comptime] monoid: Monoid,
    #[comptime] sync_after: bool,
) -> f32 {
    let plane_count = unit_count / lane_count;
    let first = slot * plane_count;

    let plane_reduced = UnitShare::Plane.reduce::<f32>(partial, monoid);
    if unit.is_multiple_of(lane_count) {
        slots[first + unit / lane_count] = plane_reduced;
    }

    sync_cube();

    let mut total = Monoid::identity::<f32>(monoid);
    #[unroll]
    for p in 0..plane_count {
        total = monoid.combine::<f32>(total, slots[first + p]);
    }

    sync_cube_if_reused(sync_after);
    total
}

#[cube]
fn halving_reduce(
    partial: f32,
    slots: &mut Shared<[f32]>,
    slot: usize,
    unit: usize,
    #[comptime] unit_count: usize,
    #[comptime] monoid: Monoid,
    #[comptime] sync_after: bool,
) -> f32 {
    let first = slot * unit_count;
    slots[first + unit] = partial;

    sync_cube();

    #[unroll]
    for step in 1..comptime!(unit_count.ilog2() as usize + 1) {
        let half = unit_count >> step;
        if unit < half {
            slots[first + unit] =
                monoid.combine::<f32>(slots[first + unit], slots[first + unit + half]);
        }
        sync_cube();
    }

    let total = slots[first];
    sync_cube_if_reused(sync_after);
    total
}

#[cube]
fn publish_group_amax(
    local_amax: f32,
    slots: &mut ComptimeOption<Shared<[f32]>>,
    slot: usize,
    unit: usize,
    row_in_bounds: bool,
    amax: ComptimeOption<&[Atomic<u32>]>,
    #[comptime] unit_count: usize,
    #[comptime] reduce: GroupReduce,
    #[comptime] sync_after: bool,
) {
    #[comptime]
    match amax {
        ComptimeOption::Some(amax) => reduce_and_publish_group_amax(
            local_amax,
            slots,
            slot,
            unit,
            row_in_bounds,
            amax,
            unit_count,
            reduce,
            sync_after,
        ),
        ComptimeOption::None => {}
    }
}

#[cube]
fn reduce_and_publish_group_amax(
    local_amax: f32,
    slots: &mut ComptimeOption<Shared<[f32]>>,
    slot: usize,
    unit: usize,
    row_in_bounds: bool,
    amax: &[Atomic<u32>],
    #[comptime] unit_count: usize,
    #[comptime] reduce: GroupReduce,
    #[comptime] sync_after: bool,
) {
    let group_max = group_reduce(
        local_amax,
        slots,
        slot,
        unit,
        unit_count,
        reduce,
        Monoid::Max,
        sync_after,
    );
    if UNIT_POS_X == 0u32 && row_in_bounds {
        raise_global_amax_prechecked(amax, group_max);
    }
}

/// Synchronizes the cube after reading shared reduction slots whenever they will be reused later
/// in the same call by a subsequent `amax` reduction.
#[cube]
fn sync_cube_if_reused(#[comptime] sync_after: bool) {
    if sync_after {
        sync_cube();
    }
}
