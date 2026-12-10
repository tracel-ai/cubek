use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{ir::ElemType, prelude::*};
use cubek_microkernel::pool::cube::cube_max_pool_microkernel;

/// Every cube of the launch, max pooling its box of the output one channel block at a time, each
/// block's windows read from the input where it lies and written into `O`.
#[cube(launch)]
pub fn cube_max_pool_kernel<E: Numeric, VO: Size, O: Destination>(
    input: &TileTensor<'_>,
    output: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let dest = O::serve::<E, VO>(output, &partitioning);
    let output = dest.tile();
    let direct = dest.writes_directly();
    for cube in partitioning {
        for block in cube.walk() {
            if comptime!(direct) {
                cube_max_pool_microkernel(&block, &output.at(&block), &input.at(&block));
            } else {
                let staged = output.at(&block).smem_box();
                cube_max_pool_microkernel(&block, &staged, &input.at(&block));
                sync_cube();
                staged.consumed_by::<O::Served<E>>(&dest, &block);
                sync_cube();
            }
        }
    }
    dest.finish();
}
