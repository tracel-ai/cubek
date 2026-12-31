use crate::map::eval_scalar_map;
use crate::row_reduce::held_row::HeldRow;
use crate::row_reduce::{RowAmax, RowReduceProgram};
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::Tile;
use cubecl::tile::space::UnitShare;
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's run: each lane reads its lines of `input` (plus `addend`'s, written to `sum`) as
/// `share` lays them, evaluates `program.prologue`, reduces partials across the plane under
/// `program.monoid`, evaluates `program.scalar_post` in `f32`, and writes `program.epilogue` into
/// `out`, recording what it writes into `amax`.
#[cube]
pub fn plane_row_reduce_microkernel<E: Float, N: Size>(
    input: &Tile,
    addend: &ComptimeOption<Tile>,
    aux: &ComptimeOption<Tile>,
    out: &mut OwnerLines,
    sum: &ComptimeOption<Tile>,
    amax: &mut RowAmax,
    scalar0: ComptimeOption<f32>,
    dim_count: usize,
    #[comptime] share: RunShare,
    #[comptime] program: RowReduceProgram,
) {
    let mut row = HeldRow::<E, N>::new(share);
    let reduced = plane_row_reduce_partial::<E, N>(&mut row, input, addend, sum, program);
    plane_row_reduce_write::<E, N>(&row, aux, out, amax, reduced, scalar0, dim_count, program);
}

/// Loads each lane's share of `input` into `row`, evaluates `program.prologue`, and reduces across
/// the plane under `program.monoid`.
#[cube]
pub fn plane_row_reduce_partial<E: Float, N: Size>(
    row: &mut HeldRow<E, N>,
    input: &Tile,
    addend: &ComptimeOption<Tile>,
    sum: &ComptimeOption<Tile>,
    #[comptime] program: RowReduceProgram,
) -> f32 {
    UnitShare::Plane.reduce::<f32>(
        row.load(input, addend, sum, UNIT_POS_PLANE as usize, program),
        program.monoid,
    )
}

/// Evaluates `program.scalar_post` on `(reduced, scalar0, dim_count)` and writes each lane's lines
/// of `row` through `program.epilogue` into `out`.
#[cube]
pub fn plane_row_reduce_write<E: Float, N: Size>(
    row: &HeldRow<E, N>,
    aux: &ComptimeOption<Tile>,
    out: &mut OwnerLines,
    amax: &mut RowAmax,
    reduced: f32,
    scalar0: ComptimeOption<f32>,
    dim_count: usize,
    #[comptime] program: RowReduceProgram,
) {
    let post_scalar = eval_scalar_map(
        reduced,
        scalar0,
        f32::cast_from(dim_count),
        program.scalar_post,
    );
    row.write(
        aux,
        out,
        amax,
        UNIT_POS_PLANE as usize,
        post_scalar,
        program,
    );
}
