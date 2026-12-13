use crate::random::{PrngState, TranscendentalForm};
use cubecl::prelude::*;

/// A distribution's host side: its parameters as one launch argument, and how many output lines
/// one draw writes.
///
/// # Guarantees
///
/// - [`LINES_PER_DRAW`](Self::LINES_PER_DRAW) is at least one.
pub trait DistributionArgs: LaunchArg + Send + Sync + 'static {
    /// Output lines one draw writes: the Box-Muller transform emits a pair, the other
    /// distributions one each.
    const LINES_PER_DRAW: usize;

    /// Its parameters as the kernel's launch argument.
    fn args(self) -> <Self as LaunchArg>::RuntimeArg;
}

/// A distribution a unit draws from: its parameters, splat to the line once, and how one draw
/// turns the generator's next values into lines of the output.
///
/// # Guarantees
///
/// - A [`draw`](Self::draw) holds [`LINES_PER_DRAW`](DistributionArgs::LINES_PER_DRAW) lines, in
///   the order the output lays them out, and advances the generator by as many steps whatever
///   values it draws.
/// - Component `c` of every line a draw holds comes from component `c` of the generator alone.
#[cube]
pub trait Distribution: DistributionArgs {
    /// The distribution's parameters, splat to the line.
    type Params<N: Size>: CubeType;

    /// `args` splat once for draws written in `E`, so a unit's draws share one set of them.
    fn params<E: Numeric, N: Size>(args: &Self) -> Self::Params<N>;

    /// The next draw off `state`, its lines in `E`, its transcendentals evaluated in `form`.
    fn draw<E: Numeric, N: Size>(
        params: &Self::Params<N>,
        state: &mut PrngState<N>,
        #[comptime] form: TranscendentalForm,
    ) -> Sequence<Vector<E, N>>;
}
