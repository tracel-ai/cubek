use crate::random::interval::to_unit_interval_closed_open;
use crate::random::{Distribution, PrngState, TranscendentalForm};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;

/// Values spread evenly over `[lower_bound, upper_bound)` of its [`UniformArgs`], each draw
/// clamped to the largest value of the output's element below `upper_bound`, then converted: to the
/// nearest value for a float, as the device casts, and down to a whole number for an integer.
///
/// # Assumptions
///
/// - `lower_bound` is below `upper_bound`, and both are finite in the output's element.
/// - The output's element is an integer, `f16`, `bf16`, `tf32`, `flex32`, `f32` or `f64`: a
///   narrower float rounds a draw clamped on the `f32` grid, which can still reach `upper_bound`.
///   [`UNSERVED_ELEMENTS`](Distribution::UNSERVED_ELEMENTS) lists the others.
///
/// # Guarantees
///
/// - Every value written is below `upper_bound`.
/// - Every value written is at least the smaller of `lower_bound` as the element holds it, rounded
///   down for an integer, and the largest value of the element below `upper_bound`.
#[derive(Debug, Clone, Copy)]
pub struct Uniform;

/// A uniform draw's parameters.
#[derive(CubeLaunch, CubeType)]
pub struct UniformArgs {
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
    /// The largest value of the output's element below the interval's upper bound, as an `f32`:
    /// the largest value a draw writes.
    pub largest: Vector<f32, N>,
}

#[cube]
impl Distribution for Uniform {
    type Args = UniformArgs;
    type Params<N: Size> = UniformParams<N>;
    const LINES_PER_DRAW: usize = 1;
    const UNSERVED_ELEMENTS: &'static [(ElemType, &'static str)] = &[
        (ElemType::Bool, "a uniform draw writes no bool"),
        (
            ElemType::Float(FloatKind::E2M1),
            "a uniform draw writes no e2m1",
        ),
        (
            ElemType::Float(FloatKind::E2M1x2),
            "a uniform draw writes no e2m1",
        ),
        (
            ElemType::Float(FloatKind::E2M3),
            "a uniform draw writes no e2m3",
        ),
        (
            ElemType::Float(FloatKind::E3M2),
            "a uniform draw writes no e3m2",
        ),
        (
            ElemType::Float(FloatKind::E4M3),
            "a uniform draw writes no e4m3",
        ),
        (
            ElemType::Float(FloatKind::E5M2),
            "a uniform draw writes no e5m2",
        ),
        (
            ElemType::Float(FloatKind::UE8M0),
            "a uniform draw writes no ue8m0",
        ),
    ];

    fn params<E: Numeric, N: Size>(args: &UniformArgs) -> UniformParams<N> {
        UniformParams::<N> {
            scale: Vector::new(args.upper_bound - args.lower_bound),
            offset: Vector::new(args.lower_bound),
            largest: largest_below::<E, N>(Vector::new(args.upper_bound)),
        }
    }

    fn draw<E: Numeric, N: Size>(
        params: &UniformParams<N>,
        state: &mut PrngState<N>,
        #[comptime] _form: TranscendentalForm,
    ) -> Sequence<Vector<E, N>> {
        let unit = to_unit_interval_closed_open(state.advance());
        let uniform = fma(unit, params.scale, params.offset).min(params.largest);
        // A cast truncates toward zero, which would draw zero twice as often as the integers around
        // it and a negative lower bound almost never.
        let element = elem_type_of::<E>();
        let uniform = match comptime!(matches!(element, ElemType::Int(_))) {
            true => uniform.floor(),
            false => uniform,
        };
        let mut drawn = Sequence::new();
        drawn.push(Vector::<E, N>::cast_from(uniform));
        drawn
    }
}

/// The sign bit of an `f32`.
const SIGN_BIT: u32 = 0x8000_0000;

/// Mantissa bits a float of ten, as `f16` and `tf32`, holds fewer of than an `f32`.
const TEN_BIT_MANTISSA_DROPPED_BITS: u32 = 13;

/// Mantissa bits a float of seven, as `bf16`, holds fewer of than an `f32`.
const SEVEN_BIT_MANTISSA_DROPPED_BITS: u32 = 16;

/// The smallest normal `f16`, 2^-14, at and below which its values step by its subnormal step.
const HALF_SMALLEST_NORMAL: f32 = 6.103_515_6e-5;

/// The step between subnormal `f16`s, 2^-24.
const HALF_SUBNORMAL_STEP: f32 = 5.960_464_5e-8;

/// How the values of an element lie, as far as the value below one goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ValueGrid {
    /// Whole numbers.
    Integers,
    /// Floats as wide in exponent as an `f32` and `dropped_bits` narrower in mantissa. An `f64`
    /// draw lies on the `f32` grid it is computed on.
    Floats { dropped_bits: u32 },
    /// `f16`: ten mantissa bits and a narrower exponent, subnormal at and below 2^-14.
    Halves,
}

impl ValueGrid {
    /// The grid `element`'s values lie on.
    fn from_element(element: ElemType) -> Self {
        match element {
            ElemType::Float(FloatKind::F16) => Self::Halves,
            ElemType::Float(FloatKind::BF16) => Self::Floats {
                dropped_bits: SEVEN_BIT_MANTISSA_DROPPED_BITS,
            },
            ElemType::Float(FloatKind::TF32) => Self::Floats {
                dropped_bits: TEN_BIT_MANTISSA_DROPPED_BITS,
            },
            ElemType::Float(_) | ElemType::Complex(_) => Self::Floats { dropped_bits: 0 },
            ElemType::Index | ElemType::Int(_) | ElemType::UInt(_) | ElemType::Bool => {
                Self::Integers
            }
        }
    }
}

/// The largest value of `E` below `upper`, as an `f32`: `E`'s nearest value where that lies below
/// it, the one before that otherwise. An integer before it is one below, or from `2^24` up, where
/// an `f32` holds no odd integer, the `f32` before it.
#[cube(harness)]
fn largest_below<E: Numeric, N: Size>(upper: Vector<f32, N>) -> Vector<f32, N> {
    let nearest = Vector::<f32, N>::cast_from(Vector::<E, N>::cast_from(upper));
    let element = elem_type_of::<E>();
    let before = match comptime!(ValueGrid::from_element(element)) {
        ValueGrid::Integers => (nearest - Vector::new(1.0f32)).min(float_before(nearest, 0u32)),
        ValueGrid::Floats { dropped_bits } => float_before(nearest, dropped_bits),
        ValueGrid::Halves => half_before(nearest),
    };
    select_many(nearest.less_than(&upper), nearest, before)
}

/// The float before `value` on a grid as wide in exponent as an `f32` and `dropped_bits`
/// narrower in mantissa: one step toward zero above zero, one away from it below, and the grid's
/// smallest negative value at zero.
#[cube]
fn float_before<N: Size>(value: Vector<f32, N>, #[comptime] dropped_bits: u32) -> Vector<f32, N> {
    let bits = Vector::<u32, N>::reinterpret(value);
    let step = Vector::new(1u32 << dropped_bits);
    let zero = Vector::new(0.0f32);
    let below_zero = Vector::new(comptime!(SIGN_BIT | (1u32 << dropped_bits)));
    let negative = select_many(value.less_than(&zero), bits + step, below_zero);
    Vector::<f32, N>::reinterpret(select_many(
        value.greater_than(&zero),
        bits - step,
        negative,
    ))
}

/// The `f16` before `value`: on the grid of its ten mantissa bits where `value` is normal, one
/// subnormal step before it at and below the smallest normal.
#[cube]
fn half_before<N: Size>(value: Vector<f32, N>) -> Vector<f32, N> {
    let normal = float_before(value, TEN_BIT_MANTISSA_DROPPED_BITS);
    let subnormal = value - Vector::new(HALF_SUBNORMAL_STEP);
    let smallest_normal = Vector::new(HALF_SMALLEST_NORMAL);
    select_many(
        value.abs().greater_than(&smallest_normal),
        normal,
        subnormal,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;
    use cubecl::features::TypeUsage;
    use cubek_test_utils::{TestOutcome, ValidationResult};

    /// An `f16` bound it holds steps to the `f16` before it, one it rounds up to steps below, and
    /// one it rounds down to is that value, up to the largest `f16`, across zero and the
    /// subnormals, which step by the subnormal step at and below the smallest normal.
    #[test]
    fn the_largest_f16_below_a_bound_is_the_one_before_it() {
        let largest = largest_below::harness::<TestRuntime, half::f16, Const<8>>(&[
            1.0,
            0.3,
            -0.3,
            65_504.0,
            0.0,
            -1.0,
            HALF_SMALLEST_NORMAL,
            -HALF_SMALLEST_NORMAL,
        ]);
        assert_eq!(
            largest,
            [
                0.999_511_7,
                0.299_804_7,
                -0.300_048_83,
                65_472.0,
                -HALF_SUBNORMAL_STEP,
                -1.000_976_6,
                HALF_SMALLEST_NORMAL - HALF_SUBNORMAL_STEP,
                -HALF_SMALLEST_NORMAL - HALF_SUBNORMAL_STEP,
            ]
        );
    }

    #[test]
    fn the_largest_f32_below_a_bound_is_the_one_before_it() {
        let largest = largest_below::harness::<TestRuntime, f32, Const<2>>(&[101.0, -2.0]);
        assert_eq!(largest, [101.0f32.next_down(), (-2.0f32).next_down()]);
    }

    /// An integer bound steps one below, one it truncates past is that integer, and from `2^24`
    /// up, where an `f32` holds every other integer or fewer, a bound steps to the `f32` before it.
    #[test]
    fn the_largest_integer_below_a_bound_is_the_one_before_it() {
        let largest = largest_below::harness::<TestRuntime, i32, Const<8>>(&[
            5.0,
            4.5,
            -0.5,
            -1.5,
            16_777_220.0,
            33_554_436.0,
            -33_554_436.0,
            0.0,
        ]);
        assert_eq!(
            largest,
            [
                4.0,
                4.0,
                -1.0,
                -2.0,
                16_777_218.0,
                33_554_432.0,
                -33_554_440.0,
                -1.0
            ]
        );
    }

    #[test]
    fn the_largest_bf16_below_a_bound_is_the_one_before_it() {
        let client = cubecl::test_device().client();
        let usage = client
            .properties()
            .features
            .type_usage(ElemType::Float(FloatKind::BF16));
        if !usage.contains(TypeUsage::Conversion) {
            let why = "the device converts no bf16".to_string();
            return TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
        }
        let largest = largest_below::harness::<TestRuntime, half::bf16, Const<2>>(&[1.0, -1.0]);
        assert_eq!(largest, [0.996_093_75, -1.007_812_5]);
    }
}
