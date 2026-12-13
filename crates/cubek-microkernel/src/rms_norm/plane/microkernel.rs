use crate::rms_norm::held_row::HeldRow;
use crate::rms_norm::scale::RmsNormScale;
use crate::row_store::{OwnerLines, RunShare};
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's run: each lane reads its lines of `input` as `share` lays them, the lanes'
/// partials sum across the plane, and each lane writes its lines scaled for a row of `dim` and
/// multiplied by `weight` into `out`.
#[cube]
pub fn plane_rms_norm_microkernel<E: Float, N: Size>(
    input: &Tile,
    weight: &Tile,
    out: &mut OwnerLines,
    epsilon: f32,
    #[comptime] share: RunShare,
    #[comptime] dim: usize,
) {
    let mut row = HeldRow::<E, N>::new(share);
    let sum = plane_rms_norm_sum::<E, N>(&mut row, input);
    plane_rms_norm_write::<E, N>(&row, weight, out, sum, epsilon, dim);
}

/// The plane's sum of the squares of its run of `input`, each lane's lines read into `row`.
#[cube]
pub fn plane_rms_norm_sum<E: Float, N: Size>(row: &mut HeldRow<E, N>, input: &Tile) -> f32 {
    UnitShare::Plane.reduce::<f32>(row.load(input, UNIT_POS_PLANE as usize), Monoid::Sum)
}

/// Each lane's lines of `row` written into `out`, scaled for a row of `dim` elements whose
/// squares sum to `sum` and multiplied by `weight`.
#[cube]
pub fn plane_rms_norm_write<E: Float, N: Size>(
    row: &HeldRow<E, N>,
    weight: &Tile,
    out: &mut OwnerLines,
    sum: f32,
    epsilon: f32,
    #[comptime] dim: usize,
) {
    let scale = RmsNormScale::new(epsilon, dim);
    row.write(
        weight,
        out,
        UNIT_POS_PLANE as usize,
        scale.of_square_sum(sum),
    );
}
