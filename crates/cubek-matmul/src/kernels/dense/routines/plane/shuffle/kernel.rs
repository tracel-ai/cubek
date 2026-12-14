use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Semiring, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::MatmulOperands;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;

/// Every plane of the launch, running its run of the output. Each input is read at the element it
/// is bound at, under the scales it carries, none where it is plain, which ride every read the
/// body makes. `O` is how the output is reached: a buffer, or a sink.
///
/// The walk is within the `[k, n]` input: where it reads a table, a batch whose entry names no
/// slab holds nothing, so its plane takes no step and writes zeros; a plain one is walked whole.
///
/// # Operand Leaves
///
/// - `lhs`: float, scaled 8-bit, or packed block-scaled tile tensor bound through `partitioning`.
/// - `rhs`: float or packed block-scaled tile tensor (plain or slab-stacked) bound through
///   `partitioning`.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias `lhs` or
///   `rhs`, with overhanging and out-of-group writes masked by its spec.
#[cube(launch_unchecked)]
pub fn plane_shuffle_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] microkernel: PlaneShuffleMatmulMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);
    let c = dest.tile();

    for plane in &partitioning {
        let (c, a, b) = (c.at(&plane), a.at(&plane), b.at(&plane));
        let (a, a_scale) = a.factor();
        let (b, b_scale) = b.factor();
        let mut sum =
            c.register_accumulator::<EA>(&a, &b, microkernel.software_matmul(), Semiring::SumProd);

        sum.zero();
        for k_step in plane.walk_within(&b) {
            microkernel
                .runtime()
                .matmul(&k_step, &sum, &a, &b, MatmulOperands::AS_BOUND);
        }

        sum.mul(&a_scale)
            .mul(&b_scale)
            .consumed_by::<O::Served<E>>(&dest, &plane);
    }
    dest.finish();
}
