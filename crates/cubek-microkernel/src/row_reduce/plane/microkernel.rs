use crate::map::{eval_scalar_map, raise_global_amax_prechecked};
use crate::row_reduce::RowReduceProgram;
use crate::row_reduce::held_row::HeldRow;
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's run: each lane reads its lines of `input` (and optional `input1`) as `share` lays
/// them, evaluates `program.prologue`, writes optional `side_out`, reduces partials across the
/// plane under `program.monoid`, evaluates `program.scalar_post` in `f32`, writes
/// `program.epilogue` into `out`, and optionally publishes the row's finite `amax`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn plane_row_reduce_microkernel<E: Float, N: Size>(
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    aux: &ComptimeOption<Tile>,
    out: &mut OwnerLines,
    side_out: &ComptimeOption<Tile>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalar0: ComptimeOption<f32>,
    dim_count: usize,
    #[comptime] share: RunShare,
    #[comptime] program: RowReduceProgram,
) {
    let mut row = HeldRow::<E, N>::new(share);
    let reduced = plane_row_reduce_partial::<E, N>(&mut row, input, input1, side_out, program);
    let local_amax =
        plane_row_reduce_write::<E, N>(&row, aux, out, reduced, scalar0, dim_count, program);
    let row_in_bounds = input.flat::<E, N>().is_in_bounds(0usize);
    publish_plane_amax(local_amax, row_in_bounds, amax);
}

/// Loads each lane's share of `input` (and optional `input1`) into `row`, evaluates
/// `program.prologue`, writes optional `side_out`, and reduces across the plane under
/// `program.monoid`.
#[cube]
pub fn plane_row_reduce_partial<E: Float, N: Size>(
    row: &mut HeldRow<E, N>,
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    side_out: &ComptimeOption<Tile>,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    UnitShare::Plane.reduce::<f32>(
        row.load(input, input1, side_out, UNIT_POS_PLANE as usize, program),
        program.monoid,
    )
}

/// Evaluates `program.scalar_post` on `(reduced, scalar0, dim_count)` and writes each lane's lines
/// of `row` through `program.epilogue` into `out`, returning this lane's largest finite output
/// magnitude (`0.0` when `!program.has_amax_output`).
#[cube]
pub fn plane_row_reduce_write<E: Float, N: Size>(
    row: &HeldRow<E, N>,
    aux: &ComptimeOption<Tile>,
    out: &mut OwnerLines,
    reduced: f32,
    scalar0: ComptimeOption<f32>,
    dim_count: usize,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    let post_scalar = eval_scalar_map(
        reduced,
        scalar0,
        f32::cast_from(dim_count),
        program.scalar_post,
    );
    row.write(aux, out, UNIT_POS_PLANE as usize, post_scalar, program)
}

#[cube]
fn publish_plane_amax(local_amax: f32, row_in_bounds: bool, amax: ComptimeOption<&[Atomic<u32>]>) {
    #[comptime]
    match amax {
        ComptimeOption::Some(amax) => {
            reduce_and_publish_plane_amax(local_amax, row_in_bounds, amax)
        }
        ComptimeOption::None => {}
    }
}

#[cube]
fn reduce_and_publish_plane_amax(local_amax: f32, row_in_bounds: bool, amax: &[Atomic<u32>]) {
    let plane_max = UnitShare::Plane.reduce::<f32>(local_amax, Monoid::Max);
    if UNIT_POS_PLANE == 0u32 && row_in_bounds {
        raise_global_amax_prechecked(amax, plane_max);
    }
}
