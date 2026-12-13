use crate::rms_norm::plane::PlaneRmsNormMicrokernel;
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's row: each of `cube`'s `planes` planes sums its run of the row as `plane` does, its
/// first lane leaves the sum in the plane's slot, and once every plane has, each unit adds the
/// slots and writes its lines of the run as `plane` does. The cube meets again once every unit has
/// read the slots, so a cube walking a next row cannot overwrite them first.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn cube_rms_norm_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    weight: &Tile,
    out: &Tile,
    epsilon: f32,
    #[comptime] plane: PlaneRmsNormMicrokernel,
    #[comptime] planes: usize,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let width = N::value();
    let run_lines = comptime!(RunShare::lines_of(plane.run(), width));
    // Its planes' equal runs make up the row.
    let dim = comptime!(plane.run() * planes);
    let owner = plane.runtime();

    for run in cube {
        // The cube's planes lie along `y`, as its resources state them.
        let (slot, lane) = (UNIT_POS_Y as usize, UNIT_POS_PLANE as usize);
        let mut row = owner.hold::<E, N>();
        let run_sum = owner.sum_squares::<E, N>(&mut row, &input.at(&run));

        let mut slots = Shared::<[f32]>::new_slice(planes);
        if lane == 0 {
            slots[slot] = run_sum;
        }

        sync_cube();

        let mut sum = Monoid::identity::<f32>(Monoid::Sum);
        #[unroll]
        for p in 0..planes {
            sum = Monoid::Sum.combine::<f32>(sum, slots[p]);
        }

        sync_cube();

        let mut run_out = store.owner(&run, slot * run_lines);
        owner.write::<E, N>(&row, &weight.at(&run), &mut run_out, sum, epsilon, dim);
    }

    store.finish();
}
