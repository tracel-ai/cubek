use crate::rms_norm::held_row::{HeldRow, HeldRowShape};
use crate::rms_norm::scale::RmsNormScale;
use crate::row_store::{CubeStage, CubeStore};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's row: each of `cube`'s `planes` planes, a run of the row laid out as `held` says,
/// sums its run across its lanes, its first lane leaves the sum in the plane's slot, and once
/// every plane has, each unit adds the slots and writes its lines of the run scaled for a row of
/// `dim`. The cube meets again once every unit has read the slots, so a cube walking a next row
/// cannot overwrite them first.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn cube_rms_norm_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    weight: &Tile,
    out: &Tile,
    epsilon: f32,
    #[comptime] held: HeldRowShape,
    #[comptime] planes: usize,
    #[comptime] dim: usize,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let scale = RmsNormScale::new(epsilon, dim);
    let width = N::value();
    let run_lines = comptime!(held.lines_at_width(width));

    for plane in cube {
        // The cube's planes lie along `y`, as its resources state them.
        let (slot, lane) = (UNIT_POS_Y as usize, UNIT_POS_PLANE as usize);
        let mut row = HeldRow::<E, N>::new(held);
        let run = UnitShare::Plane.reduce::<f32>(row.load(&input.at(&plane), lane), Monoid::Sum);

        let mut slots = Shared::<[f32]>::new_slice(planes);
        if lane == 0 {
            slots[slot] = run;
        }

        sync_cube();

        let mut sum = Monoid::identity::<f32>(Monoid::Sum);
        #[unroll]
        for p in 0..planes {
            sum = Monoid::Sum.combine::<f32>(sum, slots[p]);
        }

        sync_cube();

        let mut run_out = store.owner(&plane, slot * run_lines);
        row.write(
            &weight.at(&plane),
            &mut run_out,
            lane,
            scale.of_square_sum(sum),
        );
    }

    store.finish();
}
