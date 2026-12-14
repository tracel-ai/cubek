use crate::kernels::coordinate::Rational;
use crate::kernels::filter::{SeparableFilterFamily, separable_weights};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::interpolate::cube::CubeInterpolateMicrokernel;

/// Every cube of the launch, resampling its box of the output one channel block at a time, each
/// block's taps read from the input where it lies.
///
/// - `input`: the NHWC input, gathered over every output position's taps, each tap past its edge
///   read as the mode's boundary says where the binding is checked.
/// - `output`: the NHWC output, one cell per output position and channel.
/// - `partitioning`: the cubes, the planes' rows and the units' cells and channel runs.
/// - `row`, `col`: the source coordinate of an output row and of an output column, which place
///   its taps and weigh them.
/// - `microkernel`: what each block of a cube's walk runs.
#[cube(launch)]
pub fn cube_interpolate_kernel<E: Float, F: SeparableFilterFamily>(
    input: &TileTensor<'_>,
    output: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] row: Rational,
    #[comptime] col: Rational,
    #[comptime] microkernel: CubeInterpolateMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let weights = separable_weights::<E, F>(&partitioning, row, col);
    let output = output.tile_mut(&partitioning);
    for cube in partitioning {
        for block in cube.walk() {
            microkernel.runtime().interpolate(
                &block,
                &output.at(&block),
                &weights.at(&block),
                &input.at(&block),
            );
        }
    }
}
