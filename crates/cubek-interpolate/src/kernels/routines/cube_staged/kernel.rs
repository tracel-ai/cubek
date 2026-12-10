use crate::kernels::coordinate::Rational;
use crate::kernels::filter::{SeparableFilterFamily, separable_weights};
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Partitioning, StageStorage, Stages, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::interpolate::cube::{
    CubeInterpolateMicrokernel, cube_interpolate_microkernel,
};

/// Every cube of the launch, resampling its box of the output one channel block at a time, each
/// block's tap window staged in shared memory once and read there by every tap, written into `O`.
#[cube(launch)]
pub fn cube_staged_interpolate_kernel<
    E: Float,
    VO: Size,
    F: SeparableFilterFamily,
    O: Destination,
>(
    input: &TileTensor<'_>,
    output: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] row: Rational,
    #[comptime] col: Rational,
    #[comptime] padded: Option<usize>,
    #[comptime] microkernel: CubeInterpolateMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let weights = separable_weights::<E, F>(&partitioning, row, col);
    let dest = O::serve::<E, VO>(output, &partitioning);
    let output = dest.tile();
    let direct = dest.writes_directly();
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
            let weights_block = weights.at(block);
            if comptime!(direct) {
                let output_block = output.at(block);
                slot.consume(|input_block| {
                    cube_interpolate_microkernel(
                        block,
                        &output_block,
                        &weights_block,
                        input_block,
                        microkernel,
                    );
                });
            } else {
                let staged = output.at(block).smem_box();
                slot.consume(|input_block| {
                    cube_interpolate_microkernel(
                        block,
                        &staged,
                        &weights_block,
                        input_block,
                        microkernel,
                    );
                });
                sync_cube();
                staged.consumed_by::<O::Served<E>>(&dest, block);
                sync_cube();
            }
        });
    }
    dest.finish();
}
