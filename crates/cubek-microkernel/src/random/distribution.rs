use crate::random::{PrngState, TranscendentalForm};
use cubecl::ir::ElemType;
use cubecl::prelude::*;

/// A family of draws: the launch argument holding a distribution's parameters, the lines one draw
/// writes, and how a draw turns the generator's next values into them. Its implementors are
/// markers; the parameters are their [`Args`](Self::Args).
///
/// # Guarantees
///
/// - [`LINES_PER_DRAW`](Self::LINES_PER_DRAW) is at least one.
/// - A [`draw`](Self::draw) holds `LINES_PER_DRAW` lines, in the order the output lays them out,
///   and advances the generator by as many steps whatever values it draws.
/// - Component `c` of every line a draw holds comes from component `c` of the generator alone.
#[cube]
pub trait Distribution: Send + Sync + 'static {
    /// The distribution's parameters, as one launch argument.
    type Args: LaunchArg;

    /// The distribution's parameters, splat to the line.
    type Params<N: Size>: CubeType;

    /// Output lines one draw writes: the Box-Muller transform emits a pair, the other
    /// distributions one each.
    const LINES_PER_DRAW: usize;

    /// The elements a draw writes no value of, each with why, for a routine to decline.
    const UNSERVED_ELEMENTS: &'static [(ElemType, &'static str)] = &[];

    /// `args` splat once for draws written in `E`, so a unit's draws share one set of them.
    fn params<E: Numeric, N: Size>(args: &Self::Args) -> Self::Params<N>;

    /// The next draw off `state`, its lines in `E`, its transcendentals evaluated in `form`.
    fn draw<E: Numeric, N: Size>(
        params: &Self::Params<N>,
        state: &mut PrngState<N>,
        #[comptime] form: TranscendentalForm,
    ) -> Sequence<Vector<E, N>>;
}
