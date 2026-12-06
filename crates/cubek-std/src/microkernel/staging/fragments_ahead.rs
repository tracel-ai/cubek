//! The fragment schedules a race tries beside a ring's whole load.

use cubecl::tile::stage::FragmentLoads;

/// How a race loads a product's fragments beside its whole load: a step at a time, with none or
/// one step loading ahead of the instruction contracting. A plane loading every step before the
/// first instruction holds the whole contraction of both factors at once, which spills where the
/// stages in flight or a layout's addresses take registers of their own; a step at a time it
/// holds one or two. Where nothing spills the whole load is as fast, so a race keeps it too.
pub const FRAGMENTS_AHEAD: [FragmentLoads; 2] = [
    FragmentLoads::Ahead { steps_ahead: 0 },
    FragmentLoads::Ahead { steps_ahead: 1 },
];
