use cubecl::tile::launch::Bound;
use cubecl::tile::{Launcher, TileTensorLaunch};

/// The arguments of one launch, its operands bound under its launcher. Its `Debug` names the type
/// only: the tile DSL's `Launcher` has none.
pub struct ConvBinding<Out = Bound> {
    pub launcher: Launcher,
    pub input: TileTensorLaunch,
    pub rhs: TileTensorLaunch,
    pub out: Out,
    pub bias: Option<TileTensorLaunch>,
}

impl<Out> core::fmt::Debug for ConvBinding<Out> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConvBinding").finish_non_exhaustive()
    }
}
