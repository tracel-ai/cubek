use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::{CubeStagedMatmulResolved, cube_staged_microkernel};

/// Every cube running its box, walked as `walk` says. Each operand's values are a buffer the cube's
/// units fill the stages from, or a tensor map the TMA engine fills them from; `O` is how the
/// output is reached: a buffer, or a sink.
///
/// A packed input the walk dequantizes is read by each plane at the element its window contracts,
/// and a stage the fill decodes holds that element. An NVFP4 operand carries the words of its block
/// scales, which the stages keep beside its values and the block-scaled instruction reads with
/// them, and its per-tensor scale, one `f32` taken out for the sum and applied once, as it is
/// written.
///
/// The walk is within the rhs: where it reads a table, a batch whose entry names no slab, or
/// an empty run of `K`, holds nothing, so its cube takes no step and writes zeros; under a run, the
/// cube steps that run's stages alone. A plain rhs is walked whole.
///
/// # Operand Leaves
///
/// - `lhs`: float, scaled 8-bit, or packed block-scaled tile tensor (buffer or TMA descriptor)
///   bound through `partitioning`.
/// - `rhs`: float or packed block-scaled tile tensor (buffer, slab stack, or TMA descriptor) bound
///   through `partitioning`.
/// - `out`: destination operand `O::Arg<E>` (buffer, TMA store descriptor, sink, or region handoff)
///   served at vector width `VO`; must not alias `lhs` or `rhs`.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn cube_staged_matmul_kernel<
    EA: Numeric,
    EL: Numeric,
    ER: Numeric,
    E: Numeric,
    VO: Size,
    O: Destination,
>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);

    for cube in &partitioning {
        let b = b.at(&cube);
        cube_staged_microkernel::<EA, O::Served<E>>(
            cube.walk_within(&b),
            &a.at(&cube),
            &b,
            &dest,
            &cube,
            walk,
            storage.clone(),
        );
    }
    dest.finish();
}
