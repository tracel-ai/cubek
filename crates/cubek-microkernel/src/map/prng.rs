//! Coordinate-seeded pseudorandom state ([`PrngState`]) and distribution generator
//! ([`MapGenerator`]) for pointwise map microkernels.

use core::f32::consts::{LN_2, SQRT_2, TAU};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::{self as cubecl, CubeType, cube, prelude::*};
use cubek_std::operand::PrngDistribution;

use super::transcendental::TranscendentalForm;

/// Distribution and transcendental form used by a pseudorandom map microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapGenerator {
    /// Uniform draw over `[lower_bound, upper_bound)`.
    Uniform,
    /// Box-Muller Gaussian draw over `(mean, std)` using `form` for `ln`/`cos`/`sin`.
    Normal {
        /// Evaluation form for Box-Muller transcendentals.
        form: TranscendentalForm,
    },
    /// Bernoulli draw returning `1` with probability `p` and `0` otherwise.
    Bernoulli,
}

impl MapGenerator {
    /// Builds a [`MapGenerator`] from a problem-level [`PrngDistribution`] and `form`.
    pub const fn from_distribution(
        distribution: PrngDistribution,
        form: TranscendentalForm,
    ) -> Self {
        match distribution {
            PrngDistribution::Uniform => Self::Uniform,
            PrngDistribution::Normal => Self::Normal { form },
            PrngDistribution::Bernoulli => Self::Bernoulli,
        }
    }

    /// Number of output vector lines produced by a single draw of this generator.
    pub const fn lines_per_draw_count(self) -> usize {
        match self {
            Self::Uniform | Self::Bernoulli => 1,
            Self::Normal { .. } => 2,
        }
    }

    /// Validates that `element` is supported by this generator.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when [`Uniform`](Self::Uniform) targets `bool` or an `<= 8`-bit
    /// floating-point element where clamping on the `f32` grid cannot prevent rounding onto
    /// `upper_bound`.
    pub const fn admits_element(self, element: ElemType) -> Result<(), Decline> {
        match self {
            Self::Uniform => admits_uniform_element(element),
            Self::Normal { .. } | Self::Bernoulli => Ok(()),
        }
    }
}

/// Validates that `element` is admitted for [`PrngDistribution::Uniform`].
///
/// # Errors
///
/// Returns [`Decline::Unserved`] for `bool` and `<= 8`-bit floating-point elements.
const fn admits_uniform_element(element: ElemType) -> Result<(), Decline> {
    match element {
        ElemType::Bool => Err(Decline::Unserved {
            why: "a uniform draw writes no bool",
        }),
        ElemType::Float(FloatKind::E2M1 | FloatKind::E2M1x2) => Err(Decline::Unserved {
            why: "a uniform draw writes no e2m1",
        }),
        ElemType::Float(FloatKind::E2M3) => Err(Decline::Unserved {
            why: "a uniform draw writes no e2m3",
        }),
        ElemType::Float(FloatKind::E3M2) => Err(Decline::Unserved {
            why: "a uniform draw writes no e3m2",
        }),
        ElemType::Float(FloatKind::E4M3) => Err(Decline::Unserved {
            why: "a uniform draw writes no e4m3",
        }),
        ElemType::Float(FloatKind::E5M2) => Err(Decline::Unserved {
            why: "a uniform draw writes no e5m2",
        }),
        ElemType::Float(FloatKind::UE8M0) => Err(Decline::Unserved {
            why: "a uniform draw writes no ue8m0",
        }),
        _ => Ok(()),
    }
}

/// Four-component coordinate-seeded hybrid Tausworthe-88 + LCG pseudorandom generator, advancing
/// one independent stream per vector lane.
///
/// # Guarantees
///
/// - Lane `c` of every drawn vector depends solely on lane `c` of the initial coordinate-derived
///   stream and the four runtime seeds.
/// - Never depends on `ABSOLUTE_POS`; callers seed from partitioning coordinates.
#[derive(CubeType)]
pub struct PrngState<N: Size> {
    taus_0: Vector<u32, N>,
    taus_1: Vector<u32, N>,
    taus_2: Vector<u32, N>,
    lcg: Vector<u32, N>,
}

const LCG_MULTIPLIER: u32 = 1_664_525;
const LCG_INCREMENT: u32 = 1_013_904_223;
const STREAM_SPREAD: u32 = 1_000_000_007;

const VALUES_OF_24_BITS: f32 = 16_777_216.0;
const VALUES_OF_23_BITS_AND_ONE: f32 = 8_388_609.0;

const SIGN_BIT: u32 = 0x8000_0000;
const TEN_BIT_MANTISSA_DROPPED_BITS: u32 = 13;
const SEVEN_BIT_MANTISSA_DROPPED_BITS: u32 = 16;
const HALF_SMALLEST_NORMAL: f32 = 6.103_515_6e-5;
const HALF_SUBNORMAL_STEP: f32 = 5.960_464_5e-8;

const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
const HALF_PI_2: f64 = HALF_PI * HALF_PI;
const HALF_PI_4: f64 = HALF_PI_2 * HALF_PI_2;
const HALF_PI_6: f64 = HALF_PI_4 * HALF_PI_2;
const HALF_PI_8: f64 = HALF_PI_4 * HALF_PI_4;

const SIN_1: f32 = HALF_PI as f32;
const SIN_3: f32 = -(HALF_PI * HALF_PI_2 / 6.0) as f32;
const SIN_5: f32 = (HALF_PI * HALF_PI_4 / 120.0) as f32;
const SIN_7: f32 = -(HALF_PI * HALF_PI_6 / 5_040.0) as f32;
const SIN_9: f32 = (HALF_PI * HALF_PI_8 / 362_880.0) as f32;

const COS_2: f32 = -(HALF_PI_2 / 2.0) as f32;
const COS_4: f32 = (HALF_PI_4 / 24.0) as f32;
const COS_6: f32 = -(HALF_PI_6 / 720.0) as f32;
const COS_8: f32 = (HALF_PI_8 / 40_320.0) as f32;

const ATANH_1: f32 = 2.0;
const ATANH_3: f32 = (2.0 / 3.0) as f32;
const ATANH_5: f32 = (2.0 / 5.0) as f32;
const ATANH_7: f32 = (2.0 / 7.0) as f32;

/// Precomputed line-splatted parameters for a [`MapGenerator`] draw loop.
#[derive(CubeType)]
pub struct GeneratorParams<N: Size> {
    /// Uniform interval width (`upper - lower`), Normal `std`, or Bernoulli `probability`.
    pub primary: Vector<f32, N>,
    /// Uniform `lower`, Normal `mean`, or unused zero for Bernoulli.
    pub secondary: Vector<f32, N>,
    /// Largest value of `E` strictly below `upper` for Uniform, or unused zero otherwise.
    pub uniform_largest: Vector<f32, N>,
}

#[cube]
impl<N: Size> PrngState<N> {
    /// Seeds a generator state from a coordinate-derived stream index `stream_line` and four
    /// runtime `u32` seeds.
    ///
    /// # Assumptions
    ///
    /// - `stream_line * N + N` fits within `u32` to avoid wrapping onto another lane's stream.
    ///
    /// # Guarantees
    ///
    /// - Lane `c` draws from stream `stream_line * N + c`.
    pub fn seeded(
        stream_line: usize,
        seed0: u32,
        seed1: u32,
        seed2: u32,
        seed3: u32,
    ) -> PrngState<N> {
        #[allow(arithmetic_overflow)]
        let stream = Vector::new(STREAM_SPREAD)
            * (Vector::new(stream_line as u32 * N::value() as u32) + component_indices::<N>());
        PrngState::<N> {
            taus_0: stream + Vector::new(seed0),
            taus_1: stream + Vector::new(seed1),
            taus_2: stream + Vector::new(seed2),
            lcg: stream + Vector::new(seed3),
        }
    }

    /// Advances all four sub-generators once and returns their XOR combination.
    pub fn advance(&mut self) -> Vector<u32, N> {
        self.taus_0 = taus_step(self.taus_0, 13u32, 19u32, 12u32, 4_294_967_294u32);
        self.taus_1 = taus_step(self.taus_1, 2u32, 25u32, 4u32, 4_294_967_288u32);
        self.taus_2 = taus_step(self.taus_2, 3u32, 11u32, 17u32, 4_294_967_280u32);
        self.lcg = self.lcg * Vector::new(LCG_MULTIPLIER) + Vector::new(LCG_INCREMENT);
        self.taus_0 ^ self.taus_1 ^ self.taus_2 ^ self.lcg
    }

    /// Precomputes loop-invariant [`GeneratorParams`] for `generator` and element `E`.
    pub fn prepare_params<E: Numeric>(
        param0: f32,
        param1: f32,
        #[comptime] generator: MapGenerator,
    ) -> GeneratorParams<N> {
        match generator {
            MapGenerator::Uniform => GeneratorParams::<N> {
                primary: Vector::new(param1 - param0),
                secondary: Vector::new(param0),
                uniform_largest: largest_below::<E, N>(Vector::new(param1)),
            },
            MapGenerator::Normal { .. } => GeneratorParams::<N> {
                primary: Vector::new(param1),
                secondary: Vector::new(param0),
                uniform_largest: Vector::new(0.0f32),
            },
            MapGenerator::Bernoulli => GeneratorParams::<N> {
                primary: Vector::new(param0),
                secondary: Vector::new(0.0f32),
                uniform_largest: Vector::new(0.0f32),
            },
        }
    }

    /// Draws `generator.lines_per_draw_count()` lines of `E` using precomputed `params`.
    pub fn draw<E: Numeric>(
        &mut self,
        params: &GeneratorParams<N>,
        #[comptime] generator: MapGenerator,
    ) -> Sequence<Vector<E, N>> {
        let mut drawn = Sequence::new();
        match generator {
            MapGenerator::Uniform => {
                let unit = to_unit_interval_closed_open(self.advance());
                let uniform =
                    fma(unit, params.primary, params.secondary).min(params.uniform_largest);
                // A cast truncates toward zero, which would draw zero twice as often as the
                // integers around it and a negative lower bound almost never.
                let element = elem_type_of::<E>();
                let uniform = match comptime!(matches!(element, ElemType::Int(_))) {
                    true => uniform.floor(),
                    false => uniform,
                };
                drawn.push(Vector::<E, N>::cast_from(uniform));
            }
            MapGenerator::Normal { form } => {
                let unit_0 = to_unit_interval_open(self.advance());
                let unit_1 = to_unit_interval_open(self.advance());
                let (log, cosine, sine) = match form {
                    TranscendentalForm::Instructions => {
                        let angle = Vector::new(TAU) * unit_1;
                        (unit_0.ln(), angle.cos(), angle.sin())
                    }
                    TranscendentalForm::Polynomial => {
                        let (cosine, sine) = poly_cos_sin_turns(unit_1);
                        (poly_ln(unit_0), cosine, sine)
                    }
                };
                let radius = (log * Vector::new(-2.0f32)).sqrt() * params.primary;
                drawn.push(affine_cast::<E, N>(cosine, radius, params.secondary));
                drawn.push(affine_cast::<E, N>(sine, radius, params.secondary));
            }
            MapGenerator::Bernoulli => {
                let uniform = to_unit_interval_closed_open(self.advance());
                drawn.push(Vector::<E, N>::cast_from(
                    uniform.less_than(&params.primary),
                ));
            }
        }
        drawn
    }
}

#[cube]
fn affine_cast<E: Numeric, N: Size>(
    value: Vector<f32, N>,
    scale: Vector<f32, N>,
    offset: Vector<f32, N>,
) -> Vector<E, N> {
    Vector::<E, N>::cast_from(fma(value, scale, offset))
}

#[cube]
fn bit_set<N: Size>(value: Vector<i32, N>, #[comptime] bit: i32) -> Vector<bool, N> {
    (value & Vector::new(bit)).equal(&Vector::new(bit))
}

#[cube]
fn component_indices<N: Size>() -> Vector<u32, N> {
    let mut indices = Vector::empty();
    #[unroll]
    for component in 0..N::value() {
        indices.insert(component, comptime!(component as u32));
    }
    indices
}

#[cube]
fn taus_step<N: Size>(
    z: Vector<u32, N>,
    #[comptime] shift_in: u32,
    #[comptime] shift_out: u32,
    #[comptime] shift_back: u32,
    #[comptime] mask: u32,
) -> Vector<u32, N> {
    let b = ((z << Vector::new(shift_in)) ^ z) >> Vector::new(shift_out);
    ((z & Vector::new(mask)) << Vector::new(shift_back)) ^ b
}

#[cube]
fn to_unit_interval_closed_open<N: Size>(int_random: Vector<u32, N>) -> Vector<f32, N> {
    let shifted = int_random >> Vector::new(8u32);
    Vector::cast_from(shifted) / Vector::new(VALUES_OF_24_BITS)
}

#[cube]
fn to_unit_interval_open<N: Size>(int_random: Vector<u32, N>) -> Vector<f32, N> {
    let shifted = int_random >> Vector::new(9u32);
    (Vector::cast_from(shifted) + Vector::new(1.0f32)) / Vector::new(VALUES_OF_23_BITS_AND_ONE)
}

#[cube]
fn poly_cos_sin_turns<N: Size>(turns: Vector<f32, N>) -> (Vector<f32, N>, Vector<f32, N>) {
    let quarters = turns * Vector::new(4.0f32);
    let quadrant = Vector::<i32, N>::cast_from(quarters + Vector::new(0.5f32));
    let offset = quarters - Vector::<f32, N>::cast_from(quadrant);
    let square = offset * offset;

    let sine = fma(
        fma(
            fma(
                fma(Vector::new(SIN_9), square, Vector::new(SIN_7)),
                square,
                Vector::new(SIN_5),
            ),
            square,
            Vector::new(SIN_3),
        ),
        square,
        Vector::new(SIN_1),
    ) * offset;
    let cosine = fma(
        fma(
            fma(
                fma(Vector::new(COS_8), square, Vector::new(COS_6)),
                square,
                Vector::new(COS_4),
            ),
            square,
            Vector::new(COS_2),
        ),
        square,
        Vector::new(1.0f32),
    );

    let quadrant = quadrant & Vector::new(3i32);
    let swapped = bit_set(quadrant, 1i32);
    let cosine_magnitude = select_many(swapped, sine, cosine);
    let sine_magnitude = select_many(swapped, cosine, sine);

    let cosine_negative = bit_set(quadrant + Vector::new(1i32), 2i32);
    let sine_negative = bit_set(quadrant, 2i32);

    (
        select_many(cosine_negative, -cosine_magnitude, cosine_magnitude),
        select_many(sine_negative, -sine_magnitude, sine_magnitude),
    )
}

#[cube]
fn poly_ln<N: Size>(x: Vector<f32, N>) -> Vector<f32, N> {
    let bits = Vector::<u32, N>::reinterpret(x);
    let exponent = Vector::<i32, N>::cast_from(bits >> Vector::new(23u32)) - Vector::new(127i32);
    let mantissa = Vector::<f32, N>::reinterpret(
        (bits & Vector::new(0x007f_ffffu32)) | Vector::new(0x3f80_0000u32),
    );

    let halved = mantissa.greater_than(&Vector::new(SQRT_2));
    let mantissa = select_many(halved, mantissa * Vector::new(0.5f32), mantissa);
    let exponent = select_many(halved, exponent + Vector::new(1i32), exponent);

    let ratio = (mantissa - Vector::new(1.0f32)) / (mantissa + Vector::new(1.0f32));
    let square = ratio * ratio;
    let series = fma(
        fma(
            fma(Vector::new(ATANH_7), square, Vector::new(ATANH_5)),
            square,
            Vector::new(ATANH_3),
        ),
        square,
        Vector::new(ATANH_1),
    );

    fma(
        Vector::<f32, N>::cast_from(exponent),
        Vector::new(LN_2),
        ratio * series,
    )
}

#[cube]
fn largest_below<E: Numeric, N: Size>(upper: Vector<f32, N>) -> Vector<f32, N> {
    let nearest = Vector::<f32, N>::cast_from(Vector::<E, N>::cast_from(upper));
    let element = elem_type_of::<E>();
    let before = match comptime!(element) {
        ElemType::Float(FloatKind::F16) => {
            let normal = float_before(nearest, TEN_BIT_MANTISSA_DROPPED_BITS);
            let subnormal = nearest - Vector::new(HALF_SUBNORMAL_STEP);
            select_many(
                nearest
                    .abs()
                    .greater_than(&Vector::new(HALF_SMALLEST_NORMAL)),
                normal,
                subnormal,
            )
        }
        ElemType::Float(FloatKind::BF16) => float_before(nearest, SEVEN_BIT_MANTISSA_DROPPED_BITS),
        ElemType::Float(FloatKind::TF32) => float_before(nearest, TEN_BIT_MANTISSA_DROPPED_BITS),
        ElemType::Float(_) | ElemType::Complex(_) => float_before(nearest, 0u32),
        ElemType::Index | ElemType::Int(_) | ElemType::UInt(_) | ElemType::Bool => {
            (nearest - Vector::new(1.0f32)).min(float_before(nearest, 0u32))
        }
    };
    select_many(nearest.less_than(&upper), nearest, before)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    #[cube(harness)]
    fn first_two_draws<N: Size>(
        stream_line: u32,
        s0: u32,
        s1: u32,
        s2: u32,
        s3: u32,
    ) -> (Vector<u32, N>, Vector<u32, N>) {
        let mut state = PrngState::<N>::seeded(stream_line as usize, s0, s1, s2, s3);
        let first = state.advance();
        (first, state.advance())
    }

    #[test]
    fn coordinate_seeded_prng_matches_taus88_lcg_streams() {
        let (first, second) =
            first_two_draws::harness::<TestRuntime, Const<4>>(3, 12_345, 67_890, 13_579, 24_680);
        assert_eq!(first, [0x016f_32ca, 0x27bc_0720, 0x0713_2191, 0xe82a_0fad]);
        assert_eq!(second, [0xf087_0e3e, 0x7eb4_2466, 0x9563_5b05, 0xc1f7_4a61]);
    }

    #[test]
    fn uniform_declines_bool_and_narrow_floats_but_admits_wide_floats_and_ints() {
        assert!(admits_uniform_element(ElemType::Bool).is_err());
        assert!(admits_uniform_element(ElemType::Float(FloatKind::E4M3)).is_err());
        assert!(admits_uniform_element(ElemType::Float(FloatKind::E2M1)).is_err());
        assert!(admits_uniform_element(ElemType::Float(FloatKind::F16)).is_ok());
        assert!(admits_uniform_element(ElemType::Float(FloatKind::F32)).is_ok());
        assert!(admits_uniform_element(ElemType::Int(cubecl::ir::IntKind::I32)).is_ok());
    }
}
