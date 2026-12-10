use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Dimension, Partitioning, SoftwareMatmul, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::plane::plane_window_microkernel;

/// Every plane of the launch, each of its units contracting its block of the output against the
/// gathered input and the rhs, read straight from global memory, and streaming the finished block
/// into `O`. A plane whose box starts past the output on any bounded dimension contracts nothing.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[allow(
    clippy::needless_range_loop,
    reason = "the index also reads the extents, a runtime sequence"
)]
#[cube(launch_unchecked)]
pub fn plane_window_conv_kernel<EA: Numeric, EL: Numeric, EO: Float, VO: Size, O: Destination>(
    input: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<EO>,
    partitioning: Partitioning,
    #[comptime] block: SoftwareMatmul,
    #[comptime] bounded: Vec<Dimension>,
    extents: Sequence<usize>,
    #[define(EA, EL, EO)] _elements: [ElemType; 3],
) {
    let input = input.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let dest = O::serve::<EO, VO>(out, &partitioning);

    for plane in &partitioning {
        let mut inside = true;
        #[unroll]
        for i in 0..bounded.len() {
            let dimension = comptime!(bounded[i]);
            inside = inside && plane.origin(dimension) < *extents.index(i);
        }
        if inside {
            plane_window_microkernel::<O::Served<EO>>(plane.clone(), &input, &rhs, &dest, block);
        }
    }
    dest.finish();
}
