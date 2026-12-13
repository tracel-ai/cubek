use cubecl::ir::ElemType;
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::rms_norm::D;
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernel;
use cubek_microkernel::row_store::OwnerLines;

/// Every plane of the launch, running its row.
///
/// - `input`: the rows, `[b, r, d]`, read once.
/// - `weight`: the scale each column takes, `[d]` broadcast over the rows, or `[r, d]`.
/// - `out`: the normalized rows, `[b, r, d]`, written once.
/// - `epsilon`: what the mean square is offset by before its root.
/// - `partitioning`: the launch's planes and the rows they own.
#[cube(launch_unchecked)]
pub fn plane_rms_norm_kernel<E: Float, N: Size, O: Destination>(
    input: &TileTensor<'_>,
    weight: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    epsilon: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneRmsNormMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = weight.tile(&partitioning);
    let dest = O::serve::<E, N>(out, &partitioning);
    let o = dest.tile();
    let dim = comptime!(x.space().extent(D));
    for plane in &partitioning {
        let mut row_out = OwnerLines::from_window(o.at(&plane));
        microkernel.runtime().rms_norm::<E>(
            &x.at(&plane),
            &w.at(&plane),
            &mut row_out,
            epsilon,
            dim,
        );
    }
    dest.finish();
}
