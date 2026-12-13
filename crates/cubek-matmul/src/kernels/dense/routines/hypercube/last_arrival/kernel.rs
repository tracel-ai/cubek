use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMatmulMicrokernel, hypercube_staged_last_arrival_microkernel,
};

/// Every cube running its run of the line: for each tile the run touches, its part of the tile's
/// `K`, a stage at a time into one sum, handed on to the output by the tile's last arrival
/// ([`LastArrival`](cubecl::tile::launch::LastArrival)). A cube whose run is empty touches no tile.
///
/// # Operand Leaves
///
/// - `lhs`: float or scaled 8-bit tile tensor (buffer or TMA descriptor) bound through
///   `partitioning`.
/// - `rhs`: float or packed block-scaled tile tensor (buffer or TMA descriptor) bound through
///   `partitioning`.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias `lhs`,
///   `rhs`, `slots`, or `arrivals`.
/// - `slots`: caller-owned scratch partial-sum tile tensor sized to at least
///   `partitioning.arrival_slots` elements of `EA`.
/// - `arrivals`: caller-owned zero-initialized `Atomic<u32>` slice sized to at least
///   `partitioning.arrival_counters()` words.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn hypercube_last_arrival_matmul_kernel<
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
    slots: &mut TileTensor<'_>,
    arrivals: &[Atomic<u32>],
    partitioning: Partitioning,
    #[comptime] microkernel: HypercubeStagedMatmulMicrokernel,
    #[comptime] storage: StageStorage,
    #[define(EA, EL, ER, E)] _elements: [ElemType; 4],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);

    // The walk under the cubes steps a tile's `K` a stage at a time: what a run is counted in.
    let stages = comptime!(partitioning.levels()[1].clone());
    let portion = partitioning.walk().portion(stages.clone());

    for i in 0..portion.touched() {
        let tile = portion.region(i);
        let (from, steps) = portion.nth_steps(i);

        let merge = slots.last_arrival::<VO>(&partitioning, &portion, i, arrivals);
        hypercube_staged_last_arrival_microkernel::<EA, O::Served<E>>(
            tile.over(&stages).range(from, steps),
            &a.at(&tile),
            &b.at(&tile),
            merge,
            &dest,
            microkernel.cube.walk(),
            storage.clone(),
        );
    }
    dest.finish();
}
