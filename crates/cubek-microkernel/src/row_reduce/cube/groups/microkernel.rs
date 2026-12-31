use super::GroupReduce;
use crate::map::eval_scalar_map;
use crate::row_reduce::held_row::{HeldRow, window_optional};
use crate::row_reduce::{RowAmax, RowReduceProgram};
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's rows, `group_count` of them, each owned by a group of units laid out as `share`
/// says: each unit reads its lines of the group's row (plus `addend`'s, written to `sum`),
/// evaluates `program.prologue`, reduces partials across its group under `program.monoid` via
/// `reduce`, evaluates `program.scalar_post`, and writes `program.epilogue` through [`CubeStore`].
#[cube]
pub fn cube_groups_row_reduce_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    addend: &ComptimeOption<Tile>,
    aux: &ComptimeOption<Tile>,
    out: &Tile,
    sum: &ComptimeOption<Tile>,
    amax: &mut RowAmax,
    scalar0: ComptimeOption<f32>,
    #[comptime] share: RunShare,
    #[comptime] reduce: GroupReduce,
    #[comptime] group_count: usize,
    #[comptime] program: RowReduceProgram,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let width = N::value();
    let row_lines = comptime!(share.lines_at_width(width));
    let monoid = program.monoid;

    for group in cube {
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);
        let mut row = HeldRow::<E, N>::new(share);
        let addend_group = window_optional(addend, &group);
        let sum_group = window_optional(sum, &group);
        let partial = row.load(&input.at(&group), &addend_group, &sum_group, unit, program);
        let reduced = group_reduce(
            partial,
            slot,
            unit,
            share.units,
            group_count,
            reduce,
            monoid,
        );
        let post_scalar = eval_scalar_map(
            reduced,
            scalar0,
            f32::cast_from(share.elements),
            program.scalar_post,
        );

        let mut row_out = store.owner(&group, slot * row_lines);
        let aux_group = window_optional(aux, &group);
        row.write(&aux_group, &mut row_out, amax, unit, post_scalar, program);
    }

    store.finish();
}

/// Combines `partial` across a group of `unit_count` units under `monoid` using strategy `reduce`.
#[cube]
fn group_reduce(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] unit_count: usize,
    #[comptime] group_count: usize,
    #[comptime] reduce: GroupReduce,
    #[comptime] monoid: Monoid,
) -> f32 {
    match reduce {
        GroupReduce::Alone => partial,
        GroupReduce::Shuffles => shuffled_reduce(partial, unit_count, monoid),
        GroupReduce::Planes { lane_count } => planes_reduce(
            partial,
            slot,
            unit,
            unit_count,
            lane_count,
            group_count,
            monoid,
        ),
        GroupReduce::Halving => {
            halving_reduce(partial, slot, unit, unit_count, group_count, monoid)
        }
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
    slot: usize,
    unit: usize,
    #[comptime] unit_count: usize,
    #[comptime] lane_count: usize,
    #[comptime] group_count: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    let plane_count = unit_count / lane_count;
    let mut slots = Shared::<[f32]>::new_slice(group_count * plane_count);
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

    sync_for_group_count(group_count);
    total
}

#[cube]
fn halving_reduce(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] unit_count: usize,
    #[comptime] group_count: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    let mut slots = Shared::<[f32]>::new_slice(group_count * unit_count);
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
    sync_for_group_count(group_count);
    total
}

/// Synchronizes the cube after reading shared reduction slots when `group_count > 1`, keeping
/// multi-group cubes barrier-aligned before `store.finish()`. Elided when `group_count == 1`
/// because each unit visits at most one group per call and slots are never reused.
#[cube]
fn sync_for_group_count(#[comptime] group_count: usize) {
    if group_count > 1 {
        sync_cube();
    }
}
