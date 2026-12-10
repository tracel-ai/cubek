use crate::kernels::coordinate::Rational;
use crate::kernels::filter::{SeparableFilterFamily, separable_weights};
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::interpolate::cube::{
    CubeInterpolateMicrokernel, cube_interpolate_microkernel,
};

/// Every cube of the launch, resampling its box of the output one channel block at a time, each
/// block's taps read from the input where it lies and written into `O`.
#[cube(launch)]
pub fn cube_interpolate_kernel<E: Float, VO: Size, F: SeparableFilterFamily, O: Destination>(
    input: &TileTensor<'_>,
    output: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] row: Rational,
    #[comptime] col: Rational,
    #[comptime] microkernel: CubeInterpolateMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let weights = separable_weights::<E, F>(&partitioning, row, col);
    let dest = O::serve::<E, VO>(output, &partitioning);
    let output = dest.tile();
    let direct = dest.writes_directly();
    for cube in partitioning {
        for block in cube.walk() {
            if comptime!(direct) {
                cube_interpolate_microkernel(
                    &block,
                    &output.at(&block),
                    &weights.at(&block),
                    &input.at(&block),
                    microkernel,
                );
            } else {
                let staged = output.at(&block).smem_box();
                cube_interpolate_microkernel(
                    &block,
                    &staged,
                    &weights.at(&block),
                    &input.at(&block),
                    microkernel,
                );
                sync_cube();
                staged.consumed_by::<O::Served<E>>(&dest, &block);
                sync_cube();
            }
        }
    }
    dest.finish();
}
