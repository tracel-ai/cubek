use crate::random::interval::to_unit_interval_closed_open;
use crate::random::{Distribution, DistributionArgs, PrngState, TranscendentalForm};
use cubecl::prelude::*;

/// Values spread evenly over `[lower_bound, upper_bound)`, each draw rounded to the nearest value
/// of the output's element.
///
/// # Assumptions
///
/// - `lower_bound` is below `upper_bound`, and both are finite in the output's element.
#[derive(CubeLaunch, CubeType)]
pub struct Uniform {
    pub lower_bound: f32,
    pub upper_bound: f32,
}

/// A uniform draw's parameters, splat to the line.
#[derive(CubeType)]
pub struct UniformParams<N: Size> {
    /// The interval's width.
    pub scale: Vector<f32, N>,
    /// The interval's lower bound.
    pub offset: Vector<f32, N>,
}

#[cube]
impl Distribution for Uniform {
    type Params<N: Size> = UniformParams<N>;

    fn params<E: Numeric, N: Size>(args: &Uniform) -> UniformParams<N> {
        UniformParams::<N> {
            scale: Vector::new(args.upper_bound - args.lower_bound),
            offset: Vector::new(args.lower_bound),
        }
    }

    fn draw<E: Numeric, N: Size>(
        params: &UniformParams<N>,
        state: &mut PrngState<N>,
        #[comptime] _form: TranscendentalForm,
    ) -> Sequence<Vector<E, N>> {
        let unit = to_unit_interval_closed_open(state.advance());
        let uniform = fma(unit, params.scale, params.offset);
        let mut drawn = Sequence::new();
        drawn.push(Vector::<E, N>::cast_from(uniform));
        drawn
    }
}

impl DistributionArgs for Uniform {
    const LINES_PER_DRAW: usize = 1;

    fn args(self) -> UniformLaunch {
        UniformLaunch::new(self.lower_bound, self.upper_bound)
    }
}
