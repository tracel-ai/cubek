use cubecl::ir::ElemType;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::random::unit::UnitRandomMicrokernel;
use cubek_microkernel::random::{Distribution, Seeds};

/// The launch argument of `D`'s parameters.
type Args<D> = <D as Distribution>::Args;

/// Every unit of the launch, filling its run of the output with draws of `D`.
///
/// - `out`: the output, every dim of it projected onto its values.
/// - `partitioning`: every unit's run.
/// - `args`: the distribution's parameters.
/// - `seeds`: the generator's four seeds.
/// - `microkernel`: what each unit runs.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from the output at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn unit_random_kernel<D: Distribution, E: Numeric>(
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    args: Args<D>,
    seeds: Seeds,
    #[comptime] microkernel: UnitRandomMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let o = out.tile_mut(&partitioning);
    for unit in &partitioning {
        let mut run = o.at(&unit);
        microkernel
            .runtime()
            .random::<D, E>(&mut run, &args, &seeds);
    }
}
