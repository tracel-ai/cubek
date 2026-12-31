use crate::row_reduce::RowAmax;
use crate::row_reduce::held_row::window_optional;
use crate::row_reduce::plane::PlaneRowReduceMicrokernel;
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's row: each of `cube`'s `plane_count` planes reduces its run of the row through
/// `plane`, writes its partial to its shared-memory slot, synchronizes, combines all slots under
/// `plane.program().monoid`, synchronizes again before slot reuse, and writes through `CubeStore`.
#[cube]
pub fn cube_row_reduce_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    addend: &ComptimeOption<Tile>,
    aux: &ComptimeOption<Tile>,
    out: &Tile,
    sum: &ComptimeOption<Tile>,
    amax: &mut RowAmax,
    scalar0: ComptimeOption<f32>,
    #[comptime] plane: PlaneRowReduceMicrokernel,
    #[comptime] plane_count: usize,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<E, N>(out.clone(), stage);
    let width = N::value();
    let run_lines = comptime!(RunShare::lines_of(plane.run_element_count(), width));
    let monoid = plane.program().monoid;
    let dim_count = plane.run_element_count() * plane_count;
    let owner = plane.runtime();

    for run in cube {
        let (slot, lane) = (UNIT_POS_Y as usize, UNIT_POS_PLANE as usize);
        let mut row = owner.hold::<E, N>();
        let addend_run = window_optional(addend, &run);
        let sum_run = window_optional(sum, &run);
        let run_partial =
            owner.reduce_run::<E, N>(&mut row, &input.at(&run), &addend_run, &sum_run);

        let mut slots = Shared::<[f32]>::new_slice(plane_count);
        if lane == 0 {
            slots[slot] = run_partial;
        }

        sync_cube();

        let mut reduced = Monoid::identity::<f32>(monoid);
        #[unroll]
        for p in 0..plane_count {
            reduced = monoid.combine::<f32>(reduced, slots[p]);
        }

        sync_cube();

        let mut run_out = store.owner(&run, slot * run_lines);
        let aux_run = window_optional(aux, &run);
        owner.write::<E, N>(
            &row,
            &aux_run,
            &mut run_out,
            amax,
            reduced,
            scalar0,
            dim_count,
        );
    }

    store.finish();
}
