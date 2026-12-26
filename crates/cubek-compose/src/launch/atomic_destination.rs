//! Atomic accumulation destination ([`AtomicDestination`]) for hypercube atomic launches.

use cubecl::tile::launch::{
    AccumulateArg, AccumulateArgLaunch, Bound, Destination, DestinationLaunch,
};
use cubecl::tile::{Partitioning, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// Output destination that serves a bound tensor as an atomic-accumulation [`Tile`], used by
/// split hypercube sum reductions where each cube adds its partial result directly into the output.
///
/// # Assumptions
///
/// - The bound output buffer holds zero before launch, since kernels writing to this destination
///   only accumulate atomically.
///
/// # Guarantees
///
/// - Serves each cube the tile placed by its partitioning with zero extra allocation.
pub struct AtomicDestination;

#[cube]
impl Destination for AtomicDestination {
    type Arg<E: Numeric> = AccumulateArg<'static, E>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        arg.tile_mut(partitioning)
    }
}

impl DestinationLaunch for AtomicDestination {
    type Operand = Bound;

    fn arg<E: Numeric>(operand: Bound) -> AccumulateArgLaunch<'static, E> {
        let (spec, lane_count) = (operand.spec().clone(), operand.vector_size());
        AccumulateArgLaunch::new(operand.tensor(), lane_count, spec)
    }
}
