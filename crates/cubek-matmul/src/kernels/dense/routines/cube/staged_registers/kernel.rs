use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeStagedRegistersMatmulResolved;

/// Every cube running its box, walked as `walk` says within the rhs: a batch whose entry of a table
/// names no slab, or an empty run of `K`, holds nothing, so its cube takes no step and writes zeros.
///
/// # Operand Leaves
///
/// - `lhs`: float `[batches.., M, K]` tile tensor bound through `partitioning`, its elements or the
///   words they lie in, or one packed along `K` under its scales; overhanging coordinates are
///   zero-masked by its launcher spec.
/// - `rhs`: float `[batches.., K, N]` (or stacked `[EXPERT, K, N]`) tile tensor bound through
///   `partitioning`, its elements or the words they lie in, or one packed along either dimension
///   under its scales; overhanging coordinates are zero-masked by its launcher spec.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO` over `[batches.., M, N]`;
///   must not alias `lhs` or `rhs`, with overhanging writes masked by its spec.
#[cube(launch_unchecked)]
pub fn cube_staged_registers_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedRegistersMatmulResolved,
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
