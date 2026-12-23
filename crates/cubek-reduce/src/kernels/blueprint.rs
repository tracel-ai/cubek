//! A reduce launch's compile-time decisions.

use cubecl::tile::Partitioning;
use cubek_compose::CompositionBlueprint;

/// What a launch of this kind compiles: the microkernel, the partitioning that places its owners,
/// the lanes the input binds at (which those of the output follow: the rows a load of it reaches),
/// and the prebuilt compile-time [`CompositionBlueprint`].
///
/// One type for every routine of this kind, named per routine by an alias: what differs between
/// them is the microkernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceBlueprint<M> {
    pub microkernel: M,
    pub partitioning: Partitioning,
    /// The lanes of a line of the input.
    pub lane_count: usize,
    /// Prebuilt compile-time composition blueprint cached during `prepare`.
    pub composed: CompositionBlueprint,
}
