use crate::random::interval::to_unit_interval_open;
use crate::random::{Distribution, PrngState, TranscendentalForm, polynomial};
use core::f32::consts::TAU;
use cubecl::prelude::*;

/// Values of the mean and standard deviation of its [`NormalArgs`], two lines a draw by the
/// Box-Muller transform, each converted to the output's element.
///
/// # Assumptions
///
/// - The standard deviation is at least zero.
#[derive(Debug, Clone, Copy)]
pub struct Normal;

/// A normal draw's parameters.
#[derive(CubeLaunch, CubeType)]
pub struct NormalArgs {
    pub mean: f32,
    pub std: f32,
}

/// A normal draw's parameters, splat to the line.
#[derive(CubeType)]
pub struct NormalParams<N: Size> {
    pub mean: Vector<f32, N>,
    pub std: Vector<f32, N>,
}

#[cube]
impl Distribution for Normal {
    type Args = NormalArgs;
    type Params<N: Size> = NormalParams<N>;
    const LINES_PER_DRAW: usize = 2;

    fn params<E: Numeric, N: Size>(args: &NormalArgs) -> NormalParams<N> {
        NormalParams::<N> {
            mean: Vector::new(args.mean),
            std: Vector::new(args.std),
        }
    }

    fn draw<E: Numeric, N: Size>(
        params: &NormalParams<N>,
        state: &mut PrngState<N>,
        #[comptime] form: TranscendentalForm,
    ) -> Sequence<Vector<E, N>> {
        // Both forms need the open interval: `ln(0)` is `-inf` as an instruction and a large
        // finite value as a polynomial, so a closed draw would disagree.
        let unit_0 = to_unit_interval_open(state.advance());
        let unit_1 = to_unit_interval_open(state.advance());

        let (log, cosine, sine) = match form {
            TranscendentalForm::Instructions => instruction_transcendentals(unit_0, unit_1),
            TranscendentalForm::Polynomial => polynomial_transcendentals(unit_0, unit_1),
        };
        let radius = (log * Vector::new(-2.0f32)).sqrt() * params.std;

        let mut drawn = Sequence::new();
        drawn.push(Vector::<E, N>::cast_from(fma(cosine, radius, params.mean)));
        drawn.push(Vector::<E, N>::cast_from(fma(sine, radius, params.mean)));
        drawn
    }
}

/// `ln(log_of)`, then the cosine and sine of `turns` of a full turn, as the device's instructions.
#[cube]
fn instruction_transcendentals<N: Size>(
    log_of: Vector<f32, N>,
    turns: Vector<f32, N>,
) -> (Vector<f32, N>, Vector<f32, N>, Vector<f32, N>) {
    let angle = Vector::new(TAU) * turns;
    (log_of.ln(), angle.cos(), angle.sin())
}

/// `ln(log_of)`, then the cosine and sine of `turns` of a full turn, as polynomials.
#[cube]
fn polynomial_transcendentals<N: Size>(
    log_of: Vector<f32, N>,
    turns: Vector<f32, N>,
) -> (Vector<f32, N>, Vector<f32, N>, Vector<f32, N>) {
    let (cosine, sine) = polynomial::cos_sin_turns(turns);
    (polynomial::ln(log_of), cosine, sine)
}
