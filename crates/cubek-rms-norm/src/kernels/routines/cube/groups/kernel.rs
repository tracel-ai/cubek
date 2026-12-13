use cubecl::ir::ElemType;
use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::rms_norm::cube::UnitGroupRmsNormMicrokernel;
use cubek_microkernel::row_store::CubeStage;

/// Every cube, running its groups' rows, written out as `stage` says.
///
/// - `input`: the rows, `[b, r, d]`, read once.
/// - `weight`: the scale each column takes, `[d]` broadcast over the rows, or `[r, d]`.
/// - `out`: the normalized rows, `[b, r, d]`, written once, plain or packed.
/// - `epsilon`: what the mean square is offset by before its root.
/// - `partitioning`: the launch's cubes and the rows their groups own.
#[cube(launch_unchecked)]
pub fn cube_groups_rms_norm_kernel<E: Float, N: Size, O: Destination>(
    input: &TileTensor<'_>,
    weight: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    epsilon: f32,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitGroupRmsNormMicrokernel,
    #[comptime] groups: usize,
    #[comptime] stage: CubeStage,
    #[define(E)] _element: ElemType,
) {
    let x = input.tile(&partitioning);
    let w = weight.tile(&partitioning);
    let dest = O::serve::<E, N>(out, &partitioning);
    let o = dest.tile();
    for cube in &partitioning {
        microkernel.runtime().rms_norm::<E, N>(
            &cube,
            &x.at(&cube),
            &w.at(&cube),
            &o.at(&cube),
            epsilon,
            groups,
            stage.clone(),
        );
    }
    dest.finish();
}
