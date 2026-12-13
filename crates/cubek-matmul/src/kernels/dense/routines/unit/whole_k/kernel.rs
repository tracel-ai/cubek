use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Semiring, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::unit::{UnitRegistersMatmulMicrokernel, unit_registers_microkernel};

/// Every plane of the launch, each of its units running its run of the output. `O` is how the
/// output is reached: a buffer, or a sink.
///
/// # Operand Leaves
///
/// - `lhs`: float `[M, K]` tile tensor bound through `partitioning` with whole-row masking.
/// - `rhs`: float `[K, N]` tile tensor bound through `partitioning`.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO` over `[M, N]`; must not
///   alias `lhs` or `rhs`.
#[cube(launch_unchecked)]
pub fn unit_whole_k_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] microkernel: UnitRegistersMatmulMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);
    let c = dest.tile();

    for plane in &partitioning {
        for unit in plane {
            let (c, a, b) = (c.at(&unit), a.at(&unit), b.at(&unit));
            let mut sum = c.register_accumulator::<EA>(
                &a,
                &b,
                microkernel.software_matmul(),
                Semiring::SumProd,
            );

            sum.zero();
            for step in &unit {
                unit_registers_microkernel(&step, &sum, &a, &b);
            }

            sum.consumed_by::<O::Served<E>>(&dest, &unit);
        }
    }
    dest.finish();
}
