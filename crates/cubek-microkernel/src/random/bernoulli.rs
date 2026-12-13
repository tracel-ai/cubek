use crate::random::interval::to_unit_interval_closed_open;
use crate::random::{Distribution, PrngState, TranscendentalForm};
use cubecl::prelude::*;

/// `1` with the probability of its [`BernoulliArgs`], `0` otherwise, in the output's element.
///
/// # Assumptions
///
/// - The probability lies in `[0, 1]`.
#[derive(Debug, Clone, Copy)]
pub struct Bernoulli;

/// A Bernoulli draw's parameters.
#[derive(CubeLaunch, CubeType)]
pub struct BernoulliArgs {
    pub probability: f32,
}

/// A Bernoulli draw's parameters, splat to the line.
#[derive(CubeType)]
pub struct BernoulliParams<N: Size> {
    pub probability: Vector<f32, N>,
}

#[cube]
impl Distribution for Bernoulli {
    type Args = BernoulliArgs;
    type Params<N: Size> = BernoulliParams<N>;
    const LINES_PER_DRAW: usize = 1;

    fn params<E: Numeric, N: Size>(args: &BernoulliArgs) -> BernoulliParams<N> {
        BernoulliParams::<N> {
            probability: Vector::new(args.probability),
        }
    }

    fn draw<E: Numeric, N: Size>(
        params: &BernoulliParams<N>,
        state: &mut PrngState<N>,
        #[comptime] _form: TranscendentalForm,
    ) -> Sequence<Vector<E, N>> {
        let uniform = to_unit_interval_closed_open(state.advance());
        let mut drawn = Sequence::new();
        drawn.push(Vector::<E, N>::cast_from(
            uniform.less_than(&params.probability),
        ));
        drawn
    }
}
