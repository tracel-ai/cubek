use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeShuffleMatmulResolved;
use cubek_microkernel::matmul::{MatmulOperands, MatmulRead};

/// Every cube running its portion of the flattened `boxes × k_steps` line: for each output box its
/// portion touches, its planes split each cube K-step along `K`, reduce their partials in
/// shared-memory slots, and hand the box's partial on through
/// [`LastArrival`](cubecl::tile::launch::LastArrival). A cube holding a box whole writes straight
/// to `out`; a box split across cubes parks `EA` partials in `slots`, counts in `arrivals`, and
/// the last cube to arrive merges in run order and resets its counter to zero.
///
/// # Operand Leaves
///
/// - `lhs`: 16-bit float tile tensor bound through `partitioning`, every row held whole.
/// - `rhs`: packed block-scaled tile tensor bound through `partitioning`.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO`; must not alias `lhs`,
///   `rhs`, `slots`, or `arrivals`.
/// - `slots`: caller-owned scratch partial-sum tile tensor sized to at least
///   `partitioning.arrival_slots` elements of `EA`.
/// - `arrivals`: caller-owned zero-initialized `Atomic<u32>` slice sized to at least
///   `partitioning.arrival_counters()` words.
#[cube(launch_unchecked)]
pub fn hypercube_shuffle_last_arrival_matmul_kernel<
    EA: Numeric,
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
    #[comptime] microkernel: CubeShuffleMatmulResolved,
    #[comptime] reads: MatmulOperands<MatmulRead>,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);

    // The walk directly under the cubes steps each box's `K` in cube K-steps (`planes_along_k`
    // fragment windows each): what `Walk::portion` partitions across cubes.
    let stages = comptime!(partitioning.levels()[1].clone());
    let portion = partitioning.walk().portion(stages.clone());

    for i in 0..portion.touched() {
        let tile = portion.region(i);
        let (from, steps) = portion.nth_steps(i);

        let merge = slots.last_arrival::<VO>(&partitioning, &portion, i, arrivals);
        microkernel.runtime().matmul_portion::<EA, O::Served<E>>(
            tile.over(&stages).range(from, steps),
            &a.at(&tile),
            &b.at(&tile),
            merge,
            &dest,
            reads,
        );
    }
    dest.finish();
}
