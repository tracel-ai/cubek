use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeStagedIntegerMatmulResolved;

/// Every cube running its box, walked as `walk` says within the rhs: a batch whose entry of a table
/// names no slab, or an empty run of `K`, holds nothing, so its cube takes no step and writes zeros.
///
/// # Operand Leaves
///
/// - `lhs`: `u32` `[batches.., M, K blocks, K words]` tile tensor bound through `partitioning`, each
///   value four signed 8-bit integers along `K`, under its block scales; overhanging coordinates are
///   zero-masked by its launcher spec.
/// - `rhs`: `u32` `[batches.., N, K blocks, K words]` (or stacked `[EXPERT, N, ..]`) tile tensor bound
///   as `lhs`.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO` over `[batches.., M, N]`;
///   must not alias `lhs` or `rhs`, with overhanging writes masked by its spec.
#[cube(launch_unchecked)]
pub fn cube_staged_integer_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedIntegerMatmulResolved,
    #[comptime] storage: StageStorage,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);

    for cube in &partitioning {
        let b = b.at(&cube);
        walk.runtime().matmul::<EA, O::Served<E>>(
            cube.walk_within(&b),
            &a.at(&cube),
            &b,
            &dest,
            &cube,
            storage.clone(),
        );
    }
    dest.finish();
}
