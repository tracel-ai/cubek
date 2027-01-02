use crate::map::{eval_scalar_map, eval_scalar_map_with_prev, raise_global_amax_prechecked};
use crate::row_reduce::held_row::HeldRow;
use crate::row_reduce::{RowReduceAuxTiles, RowReduceProgram, RowReduceSecondPass};
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's run: each lane reads its lines of `input` (and optional `input1`) in `EI` as
/// `share` lays them, evaluates `program.prologue`, writes optional `side_out`, reduces partials
/// across the plane under `program.monoid`, evaluates `program.scalar_post` in `f32`, optionally
/// executes `program.second_pass` over the held `EH` lines, writes `program.epilogue` in `EO` into
/// `out`, and optionally publishes the row's finite `amax`.
#[cube]
pub fn plane_row_reduce_microkernel<EI: Float, EH: Float, EO: Float, N: Size>(
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    aux: &RowReduceAuxTiles,
    out: &mut OwnerLines,
    side_out: &ComptimeOption<Tile>,
    amax: ComptimeOption<&[Atomic<u32>]>,
    scalars: &Sequence<f32>,
    dim_count: usize,
    #[comptime] share: RunShare,
    #[comptime] program: RowReduceProgram,
) {
    let mut row = HeldRow::<EH, N>::new(share);
    let reduced =
        plane_row_reduce_partial::<EI, EH, N>(&mut row, input, input1, side_out, scalars, program);
    let dim_f32 = f32::cast_from(dim_count);
    let first_post = eval_scalar_map(reduced, dim_f32, scalars, program.scalar_post);
    let final_post = match program.second_pass {
        Some(second) => {
            plane_row_reduce_second_pass::<EH, N>(&mut row, first_post, dim_f32, scalars, second)
        }
        None => first_post,
    };
    let local_amax =
        plane_row_reduce_write::<EI, EH, EO, N>(&row, aux, out, final_post, scalars, program);
    let row_in_bounds = input.flat::<EI, N>().is_in_bounds(0usize);
    publish_plane_amax(local_amax, row_in_bounds, amax);
}

#[cube]
fn plane_row_reduce_second_pass<EH: Float, N: Size>(
    row: &mut HeldRow<EH, N>,
    first_post: f32,
    dim_f32: f32,
    scalars: &Sequence<f32>,
    #[comptime] second: RowReduceSecondPass,
) -> f32 {
    let reduced2 = plane_row_reduce_transform::<EH, N>(row, first_post, scalars, second);
    eval_scalar_map_with_prev(reduced2, dim_f32, first_post, scalars, second.scalar_post)
}

/// Loads each lane's share of `input` (and optional `input1`) into `row`, evaluates
/// `program.prologue`, writes optional `side_out`, and reduces across the plane under
/// `program.monoid`.
#[cube]
pub fn plane_row_reduce_partial<EI: Float, EH: Float, N: Size>(
    row: &mut HeldRow<EH, N>,
    input: &Tile,
    input1: &ComptimeOption<Tile>,
    side_out: &ComptimeOption<Tile>,
    scalars: &Sequence<f32>,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    UnitShare::Plane.reduce::<f32>(
        row.load::<EI>(
            input,
            input1,
            side_out,
            UNIT_POS_PLANE as usize,
            scalars,
            program,
        ),
        program.monoid,
    )
}

/// Transforms each lane's held lines through `second.mid_map` and reduces across the plane under
/// `second.monoid`.
#[cube]
pub fn plane_row_reduce_transform<EH: Float, N: Size>(
    row: &mut HeldRow<EH, N>,
    first_post_scalar: f32,
    scalars: &Sequence<f32>,
    #[comptime] second: RowReduceSecondPass,
) -> f32 {
    UnitShare::Plane.reduce::<f32>(
        row.transform(UNIT_POS_PLANE as usize, first_post_scalar, scalars, second),
        second.monoid,
    )
}

/// Writes each lane's lines of `row` through `program.epilogue` into `out`, returning this lane's
/// largest finite output magnitude (`0.0` when `!program.has_amax_output`).
#[cube]
pub fn plane_row_reduce_write<EI: Float, EH: Float, EO: Float, N: Size>(
    row: &HeldRow<EH, N>,
    aux: &RowReduceAuxTiles,
    out: &mut OwnerLines,
    post_scalar: f32,
    scalars: &Sequence<f32>,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    row.write::<EI, EO>(
        aux,
        out,
        UNIT_POS_PLANE as usize,
        post_scalar,
        scalars,
        program,
    )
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
