use crate::kernels::coordinate::Rational;
use crate::kernels::filter::{SeparableFilterFamily, separable_weights};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, StageStorage, Stages, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::interpolate::cube::{
    CubeInterpolateMicrokernel, cube_interpolate_microkernel,
};

/// Every cube of the launch, resampling its box of the output one channel block at a time, each
/// block's tap window staged in shared memory once and read there by every tap. Where `padded`,
/// the stage lays the channels out in lines of that width.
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
        // The stage spans what its walk's level does not cut at the extent of the tile it is
        // handed: the cube's box, not the whole input.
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
                cube_interpolate_microkernel(
                    block,
                    &output_block,
                    &weights_block,
                    input_block,
                    microkernel,
                );
            });
        });
    }
}
