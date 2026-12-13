use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::pool::cube::CubeMaxPoolMicrokernel;

/// Every cube of the launch, max pooling its box of the output one channel block at a time, each
/// block's windows read from the input where it lies.
///
/// - `input`: the NHWC input, gathered over every output position's window, every tap past its
///   edge masked.
/// - `output`: the NHWC output, one cell per output position and channel.
/// - `partitioning`: the cubes, the planes' rows and the units' cells and channel runs.
/// - `microkernel`: what each block of a cube's walk runs.
#[cube(launch)]
pub fn cube_max_pool_kernel<E: Numeric>(
    input: &TileTensor<'_>,
    output: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeMaxPoolMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let output = output.tile_mut(&partitioning);
    for cube in partitioning {
        for block in cube.walk() {
            microkernel
                .runtime()
                .pool(&block, &output.at(&block), &input.at(&block));
        }
    }
}
