use crate::map::{eval_scalar_map, eval_scalar_map_with_prev, raise_global_amax_prechecked};
use crate::row_reduce::held_row::{HeldRow, window_optional};
use crate::row_reduce::plane::PlaneRowReduceMicrokernel;
use crate::row_reduce::{RowReduceAuxTiles, RowReduceSecondPass};
use crate::row_store::{CubeStage, CubeStore, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's row: each of `cube`'s `plane_count` planes reduces its run of the row through
/// `plane`, combines partials through shared memory under `plane.program().monoid`, optionally
/// reuses the same shared slots for `plane.program().second_pass`, writes `EO` through
/// `CubeStore`, and optionally reuses the same shared slots to reduce and publish the row's finite
/// `amax`.
#[cube]
pub fn cube_row_reduce_microkernel<EI: Float, EH: Float, EO: Float, N: Size>(
    cube: &Region,
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    aux: &RowReduceAuxTiles,
    out: &Tile,
    side_out: &ComptimeOption<Tile>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalars: &Sequence<f32>,
    #[comptime] plane: PlaneRowReduceMicrokernel,
    #[comptime] plane_count: usize,
    #[comptime] stage: CubeStage,
) {
    let mut store = CubeStore::new::<EO, N>(out.clone(), stage);
    let width = N::value();
    let run_lines = comptime!(RunShare::lines_of(plane.run_element_count(), width));
    let program = plane.program();
    let dim_f32 = f32::cast_from(plane.run_element_count() * plane_count);
    let owner = plane.runtime();
    let mut slots = Shared::<[f32]>::new_slice(plane_count);

    for run in cube {
        let slot = UNIT_POS_Y as usize;
        let input_run = input.at(&run);
        let input1_run = window_optional(input1, &run);
        let side_run = window_optional(side_out, &run);
        let mut row = owner.hold::<EH, N>();
        let run_partial =
            owner.reduce_run::<EI, EH, N>(&mut row, &input_run, &input1_run, &side_run, scalars);
        let reduced =
            combine_plane_slots(&mut slots, slot, run_partial, plane_count, program.monoid);
        let first_post = eval_scalar_map(reduced, dim_f32, scalars, program.scalar_post);
        let final_post = match program.second_pass {
            Some(second) => cube_row_reduce_second_pass::<EH, N>(
                &owner,
                &mut row,
                &mut slots,
                slot,
                plane_count,
                first_post,
                dim_f32,
                scalars,
                second,
            ),
            None => first_post,
        };

        let mut run_out = store.owner(&run, slot * run_lines);
        let aux_run = aux.window(&run);
        let local_amax =
            owner.write_post::<EI, EH, EO, N>(&row, &aux_run, &mut run_out, final_post, scalars);
        let row_in_bounds = input_run.flat::<EI, N>().is_in_bounds(0usize);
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
fn cube_row_reduce_second_pass<EH: Float, N: Size>(
    owner: &PlaneRowReduceMicrokernel,
    row: &mut HeldRow<EH, N>,
    slots: &mut Shared<[f32]>,
    slot: usize,
    #[comptime] plane_count: usize,
    first_post: f32,
    dim_f32: f32,
    scalars: &Sequence<f32>,
    #[comptime] second: RowReduceSecondPass,
) -> f32 {
    let run_partial2 = owner.transform_run::<EH, N>(row, first_post, scalars, second);
    let reduced2 = combine_plane_slots(slots, slot, run_partial2, plane_count, second.monoid);
    eval_scalar_map_with_prev(reduced2, dim_f32, first_post, scalars, second.scalar_post)
}

#[cube]
fn combine_plane_slots(
    slots: &mut Shared<[f32]>,
    slot: usize,
    value: f32,
    #[comptime] plane_count: usize,
    #[comptime] monoid: Monoid,
) -> f32 {
    write_plane_slot(slots, slot, value);
    sync_cube();

    let mut reduced = Monoid::identity::<f32>(monoid);
    #[unroll]
    for p in 0..plane_count {
        reduced = monoid.combine::<f32>(reduced, slots[p]);
    }

    sync_cube();
    reduced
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
