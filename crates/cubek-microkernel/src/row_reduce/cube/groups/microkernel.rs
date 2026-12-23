use super::GroupReduce;
use crate::map::eval_scalar_map;
use crate::row_reduce::RowReduceProgram;
use crate::row_reduce::held_row::{HeldRow, window_optional};
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's rows, `groups` of them, each owned by a group of units laid out as `share` says:
/// each unit reads its lines of the group's row, evaluates `program.prologue`, reduces partials
/// across its group under `program.monoid` via `reduce`, evaluates `program.scalar_post`, and
/// writes `program.epilogue` through [`CubeStore`].
#[allow(clippy::too_many_arguments)]
#[cube]
pub fn cube_groups_row_reduce_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    aux: &ComptimeOption<Tile>,
    out: &Tile,
    scalar0: f32,
    #[comptime] share: RunShare,
    #[comptime] reduce: GroupReduce,
    #[comptime] groups: usize,
    #[comptime] program: RowReduceProgram,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let width = N::value();
    let row_lines = comptime!(share.lines_at_width(width));
    let monoid = comptime!(program.monoid);

    for group in cube {
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);
        let mut row = HeldRow::<E, N>::new(share);
        let partial = row.load(&input.at(&group), unit, program);
        let reduced = group_reduce(partial, slot, unit, share.units, groups, reduce, monoid);
        let post_scalar = eval_scalar_map(
            reduced,
            scalar0,
            f32::cast_from(share.elements),
            program.scalar_post,
        );

        let mut row_out = store.owner(&group, slot * row_lines);
        let aux_group = window_optional(aux, &group);
        row.write(&aux_group, &mut row_out, unit, post_scalar, program);
    }

    store.finish();
}

/// Combines `partial` across a group of `units` units under `monoid` using strategy `reduce`.
#[cube]
fn group_reduce(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] reduce: GroupReduce,
    #[comptime] monoid: Monoid,
) -> f32 {
    match reduce {
        GroupReduce::Alone => partial,
        GroupReduce::Shuffles => shuffled_reduce(partial, units, monoid),
        GroupReduce::Planes { lanes } => {
            planes_reduce(partial, slot, unit, units, lanes, groups, monoid)
        }
        GroupReduce::Halving => halving_reduce(partial, slot, unit, units, groups, monoid),
    }
}

#[cube]
fn shuffled_reduce(partial: f32, #[comptime] units: usize, #[comptime] monoid: Monoid) -> f32 {
    let lanes = comptime!(UnitShare::Group {
        unit_bits: units - 1,
    });
    lanes.reduce::<f32>(partial, monoid)
}

#[cube]
fn planes_reduce(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] units: usize,
    #[comptime] lanes: usize,
    #[comptime] groups: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    let planes = units / lanes;
    let mut slots = Shared::<[f32]>::new_slice(groups * planes);
    let first = slot * planes;

    let plane_reduced = UnitShare::Plane.reduce::<f32>(partial, monoid);
    if unit.is_multiple_of(lanes) {
        slots[first + unit / lanes] = plane_reduced;
    }

    sync_cube();

    let mut total = Monoid::identity::<f32>(monoid);
    #[unroll]
    for p in 0..planes {
        total = monoid.combine::<f32>(total, slots[first + p]);
    }

    sync_for_group_count(groups);
    total
}

#[cube]
fn halving_reduce(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    let mut slots = Shared::<[f32]>::new_slice(groups * units);
    let first = slot * units;
    slots[first + unit] = partial;

    sync_cube();

    #[unroll]
    for step in 1..comptime!(units.ilog2() as usize + 1) {
        let half = units >> step;
        if unit < half {
            slots[first + unit] =
                monoid.combine::<f32>(slots[first + unit], slots[first + unit + half]);
        }
        sync_cube();
    }

    let total = slots[first];
    sync_for_group_count(groups);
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
