use crate::map::raise_global_amax_prechecked;
use crate::row_reduce::held_row::window_optional;
use crate::row_reduce::plane::PlaneRowReduceMicrokernel;
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's row: each of `cube`'s `plane_count` planes reduces its run of the row through
/// `plane`, writes its partial to its shared-memory slot, synchronizes, combines all slots under
/// `plane.program().monoid`, synchronizes again before slot reuse, writes through `CubeStore`,
/// and optionally reuses the same shared slots to reduce and publish the row's finite `amax`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn cube_row_reduce_microkernel<E: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    aux: &ComptimeOption<Tile>,
    out: &Tile,
    side_out: &ComptimeOption<Tile>,
    amax: ComptimeOption<&[Atomic<u32>]>,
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
    let mut slots = Shared::<[f32]>::new_slice(plane_count);

    for run in cube {
        let slot = UNIT_POS_Y as usize;
        let input_run = input.at(&run);
        let input1_run = window_optional(input1, &run);
        let side_run = window_optional(side_out, &run);
        let mut row = owner.hold::<E, N>();
        let run_partial = owner.reduce_run::<E, N>(&mut row, &input_run, &input1_run, &side_run);

        write_plane_slot(&mut slots, slot, run_partial);
        sync_cube();

        let mut reduced = Monoid::identity::<f32>(monoid);
        #[unroll]
        for p in 0..plane_count {
            reduced = monoid.combine::<f32>(reduced, slots[p]);
        }

        sync_cube();

        let mut run_out = store.owner(&run, slot * run_lines);
        let aux_run = window_optional(aux, &run);
        let local_amax =
            owner.write::<E, N>(&row, &aux_run, &mut run_out, reduced, scalar0, dim_count);
        let row_in_bounds = input_run.flat::<E, N>().is_in_bounds(0usize);
        publish_cube_row_amax(
            local_amax,
            &mut slots,
            slot,
            plane_count,
            row_in_bounds,
            amax,
        );
    }

    store.finish();
}

#[cube]
fn write_plane_slot(slots: &mut Shared<[f32]>, slot: usize, value: f32) {
    if UNIT_POS_PLANE == 0u32 {
        slots[slot] = value;
    }
}

#[cube]
fn publish_cube_row_amax(
    local_amax: f32,
    slots: &mut Shared<[f32]>,
    slot: usize,
    #[comptime] plane_count: usize,
    row_in_bounds: bool,
    amax: ComptimeOption<&[Atomic<u32>]>,
) {
    #[comptime]
    match amax {
        ComptimeOption::Some(amax) => reduce_and_publish_cube_row_amax(
            local_amax,
            slots,
            slot,
            plane_count,
            row_in_bounds,
            amax,
        ),
        ComptimeOption::None => {}
    }
}

#[cube]
fn reduce_and_publish_cube_row_amax(
    local_amax: f32,
    slots: &mut Shared<[f32]>,
    slot: usize,
    #[comptime] plane_count: usize,
    row_in_bounds: bool,
    amax: &[Atomic<u32>],
) {
    let plane_max = UnitShare::Plane.reduce::<f32>(local_amax, Monoid::Max);
    write_plane_slot(slots, slot, plane_max);
    sync_cube();
    flush_cube_row_amax(slots, plane_count, row_in_bounds, amax);
    sync_cube();
}

#[cube]
fn flush_cube_row_amax(
    slots: &mut Shared<[f32]>,
    #[comptime] plane_count: usize,
    row_in_bounds: bool,
    amax: &[Atomic<u32>],
) {
    if UNIT_POS == 0u32 && row_in_bounds {
        combine_and_raise_amax(slots, plane_count, amax);
    }
}

#[cube]
fn combine_and_raise_amax(
    slots: &mut Shared<[f32]>,
    #[comptime] plane_count: usize,
    amax: &[Atomic<u32>],
) {
    let mut cube_max = 0.0f32;
    #[unroll]
    for p in 0..plane_count {
        cube_max = Monoid::Max.combine::<f32>(cube_max, slots[p]);
    }
    raise_global_amax_prechecked(amax, cube_max);
}
