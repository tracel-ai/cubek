use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::{CubeStagedWalk, cube_staged_microkernel};

/// Every cube running the cube microkernel on its box of the output, staging a gathered input and
/// an rhs held as `storage`, and streaming finished tiles into `O`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn cube_staged_conv_kernel<EA: Numeric, EL: Numeric, EO: Float, VO: Size, O: Destination>(
    input: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<EO>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedWalk,
    #[comptime] storage: StageStorage,
    #[define(EA, EL, EO)] _elements: [ElemType; 3],
) {
    let input = input.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let dest = O::serve::<EO, VO>(out, &partitioning);

    // No barrier between boxes: each box's first stage refill synchronizes the cube.
    for cube in &partitioning {
        cube_staged_microkernel::<EA, O::Served<EO>>(
            cube.walk(),
            &input.at(&cube),
            &rhs.at(&cube),
            &dest,
            &cube,
            walk,
            storage.clone(),
        );
    }
    dest.finish();
}
