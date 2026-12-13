use crate::kernels::coordinate::Rational;
use crate::kernels::filter::{SeparableFilterFamily, separable_weights};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, StageStorage, Stages, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::interpolate::cube::CubeInterpolateMicrokernel;

/// Every cube of the launch, resampling its box of the output one channel block at a time, each
/// block's tap window staged in shared memory once and read there by every tap.
///
/// - `input`: the NHWC input, gathered over every output position's taps, each tap past its edge
///   read as the mode's boundary says where the binding is checked.
/// - `output`: the NHWC output, one cell per output position and channel.
/// - `partitioning`: the cubes, the planes' rows and the units' cells and channel runs.
/// - `row`, `col`: the source coordinate of an output row and of an output column, which place
///   its taps and weigh them.
/// - `padded`: the width of the lines the stage lays the channels out in, where it is not the
///   binding's.
/// - `microkernel`: what each block of a cube's walk runs.
#[cube(launch)]
pub fn cube_staged_interpolate_kernel<E: Float, F: SeparableFilterFamily>(
    input: &TileTensor<'_>,
    output: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] row: Rational,
    #[comptime] col: Rational,
    #[comptime] padded: Option<usize>,
    #[comptime] microkernel: CubeInterpolateMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let weights = separable_weights::<E, F>(&partitioning, row, col);
    let output = output.tile_mut(&partitioning);
    for cube in partitioning {
        // The walk cuts only the channels, so the stage takes its other extents from this tile.
        let input = input.at(&cube);
        let blocks = cube.walk();
        let mut stages = Stages::smem_single_at(
            &blocks,
            &input,
            StageStorage::STRIDED,
            padded,
            Pipelining::SINGLE,
            None,
        );
        stages.walk(blocks, |slot, block| {
            let output_block = output.at(block);
            let weights_block = weights.at(block);
            slot.consume(|input_block| {
                microkernel.runtime().interpolate(
                    block,
                    &output_block,
                    &weights_block,
                    input_block,
                );
            });
        });
    }
}
