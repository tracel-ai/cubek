use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, Semiring, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::unit::{UnitRegistersMatmulMicrokernel, unit_registers_microkernel};

/// Every plane of the launch, each of its units running its block, walked within the rhs: a
/// batch whose entry of a table names no slab holds nothing, so its units take no step and write
/// zeros.
///
/// # Operand Leaves
///
/// - `lhs`: float `[batches.., M, K]` tile tensor bound through `partitioning`; overhanging
///   coordinates are zero-masked by its launcher spec.
/// - `rhs`: float `[batches.., K, N]` (or stacked `[EXPERT, K, N]`) tile tensor bound through
///   `partitioning`; overhanging coordinates are zero-masked by its launcher spec.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO` over `[batches.., M, N]`;
///   must not alias `lhs` or `rhs`, with overhanging writes masked by its spec.
#[cube(launch_unchecked)]
pub fn unit_registers_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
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
                microkernel.drained_software_matmul(),
                Semiring::SumProd,
            );

            sum.zero();
            for step in unit.walk_within(&b) {
                unit_registers_microkernel(&step, &sum, &a, &b);
            }

            sum.consumed_by::<O::Served<E>>(&dest, &unit);
        }
    }
    dest.finish();
}
