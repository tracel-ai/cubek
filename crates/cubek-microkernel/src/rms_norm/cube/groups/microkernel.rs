use super::GroupSum;
use crate::rms_norm::held_row::HeldRow;
use crate::rms_norm::scale::RmsNormScale;
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's rows, `groups` of them, each owned by a group of units laid out as `share` says:
/// each unit reads its lines of the group's row, the group sums its units' partials as `sum` says,
/// and each unit writes its lines scaled for the row through one store of the cube.
#[cube]
pub fn cube_groups_rms_norm_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    weight: &Tile,
    out: &Tile,
    epsilon: f32,
    #[comptime] share: RunShare,
    #[comptime] sum: GroupSum,
    #[comptime] groups: usize,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let scale = RmsNormScale::new(epsilon, share.elements);
    let width = N::value();
    let row_lines = comptime!(share.lines_at_width(width));

    for group in cube {
        // A group's units lie along `x` and the cube's groups along `y`, as its resources state
        // them.
        let (slot, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);
        let mut row = HeldRow::<E, N>::new(share);
        let partial = row.load(&input.at(&group), unit);
        let total = group_sum(partial, slot, unit, share.units, groups, sum);

        let mut row_out = store.owner(&group, slot * row_lines);
        row.write(
            &weight.at(&group),
            &mut row_out,
            unit,
            scale.of_square_sum(total),
        );
    }

    store.finish();
}

/// The row's sum of the partials of a group of `units` units, as `sum` says, `unit` being this
/// unit's place in its group and `slot` its group's place among the cube's `groups`.
#[cube]
fn group_sum(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
    #[comptime] sum: GroupSum,
) -> f32 {
    match sum {
        GroupSum::Alone => partial,
        GroupSum::Shuffles => shuffled_sum(partial, units),
        GroupSum::Planes { lanes } => planes_sum(partial, slot, unit, units, lanes, groups),
        GroupSum::Halving => halving_sum(partial, slot, unit, units, groups),
    }
}

/// The partials of a group within one plane, summed by shuffles between its lanes.
#[cube]
fn shuffled_sum(partial: f32, #[comptime] units: usize) -> f32 {
    let lanes = comptime!(UnitShare::Group {
        unit_bits: units - 1
    });
    lanes.reduce::<f32>(partial, Monoid::Sum)
}

/// The partials of a group of whole planes of `lanes` lanes: each plane sums its lanes, its first
/// lane leaves the sum in the plane's slot, and every unit adds the group's slots. The cube meets
/// once the slots are written, and again once every unit has read them when `groups > 1`.
#[cube]
fn planes_sum(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] units: usize,
    #[comptime] lanes: usize,
    #[comptime] groups: usize,
) -> f32 {
    let planes = units / lanes;
    let mut slots = Shared::<[f32]>::new_slice(groups * planes);
    let first = slot * planes;

    let plane_sum = UnitShare::Plane.reduce::<f32>(partial, Monoid::Sum);
    if unit.is_multiple_of(lanes) {
        slots[first + unit / lanes] = plane_sum;
    }

    sync_cube();

    let mut total = Monoid::identity::<f32>(Monoid::Sum);
    #[unroll]
    for p in 0..planes {
        total = Monoid::Sum.combine::<f32>(total, slots[first + p]);
    }

    sync_after_group_reads(groups);
    total
}

/// The partials of a group with no plane width to count on: one slot a unit, summed in halves,
/// the cube meeting between every step, and once more after every unit has read the sum when
/// `groups > 1`.
#[cube]
fn halving_sum(
    partial: f32,
    slot: usize,
    unit: usize,
    #[comptime] units: usize,
    #[comptime] groups: usize,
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
                Monoid::Sum.combine::<f32>(slots[first + unit], slots[first + unit + half]);
        }
        sync_cube();
    }

    let total = slots[first];
    sync_after_group_reads(groups);
    total
}

/// Synchronizes the cube after reading the shared reduction slots when `groups > 1`, keeping
/// multi-group cubes barrier-aligned before `store.finish()`. Elided when `groups == 1` because
/// `cube` yields at most one group per unit and `rms_norm` is called once per cube, so the slots
/// are never reused.
#[cube]
fn sync_after_group_reads(#[comptime] groups: usize) {
    if groups > 1 {
        sync_cube();
    }
}
