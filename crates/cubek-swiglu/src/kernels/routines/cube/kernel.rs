use cubecl::ir::ElemType;
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::row_store::CubeStage;
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernel;

/// Every cube, running its groups' runs, written out as `stage` says.
///
/// - `input`: the fused rows, `[r, h, d]`, the gate at `h = 0` and the up at `h = 1`, read once.
/// - `out`: the gated rows, `[r, d]`, written once, plain or packed.
/// - `partitioning`: the launch's cubes and the runs their groups own.
#[cube(launch_unchecked)]
pub fn cube_swiglu_kernel<E: Float, N: Size, O: Destination>(
    input: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeSwigluMicrokernel,
    #[comptime] stage: CubeStage,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let dest = O::serve::<E, N>(out, &partitioning);
    let o = dest.tile();
    for cube in &partitioning {
        microkernel
            .runtime()
            .swiglu::<E, N>(&cube, &x.at(&cube), &o.at(&cube), stage.clone());
    }
    dest.finish();
}
