use crate::rms_norm::held_row::{HeldRow, HeldRowShape};
use crate::rms_norm::scale::RmsNormScale;
use crate::row_store::OwnerLines;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One plane's run: each lane reads its lines of `input` as `held` lays them, the lanes' partials
/// sum across the plane, and each lane writes its lines scaled for a row of `dim` and multiplied by
/// `weight` into `out`.
#[cube]
pub fn plane_rms_norm_microkernel<E: Float, N: Size>(
    input: &Tile,
    weight: &Tile,
    out: &mut OwnerLines,
    epsilon: f32,
    #[comptime] held: HeldRowShape,
    #[comptime] dim: usize,
) {
    let lane = UNIT_POS_PLANE as usize;
    let mut row = HeldRow::<E, N>::new(held);
    let sum = UnitShare::Plane.reduce::<f32>(row.load(input, lane), Monoid::Sum);
    let scale = RmsNormScale::new(epsilon, dim);
    row.write(weight, out, lane, scale.of_square_sum(sum));
}
