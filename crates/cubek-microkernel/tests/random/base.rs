//! What every random microkernel computes alone: the lines of its run drawn from one generator per
//! lane and component, seeded for its position in the launch, and turned into values of a
//! distribution. The host replays every generator, so each value is checked, not a statistic.

use crate::launch::random::{RandomLaunch, RandomMicrokernel};
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::random::plane::PlaneRandomMicrokernelSettings;
use cubek_microkernel::random::unit::UnitRandomMicrokernelSettings;
use cubek_microkernel::random::{
    Bernoulli, BernoulliArgsLaunch, Distribution, Normal, NormalArgsLaunch, SeedsLaunch, Uniform,
    UniformArgsLaunch,
};
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

/// What the buffer holds before the launch, and keeps where nothing may write.
const POISON: f32 = -7.0;

/// The seeds of every launch: the three Tausworthe generators', then the LCG's.
const SEEDS: [u32; 4] = [12_345, 67_890, 13_579, 24_680];

/// The distributions a draw turns the generator's values into.
#[derive(Debug, Clone, Copy)]
pub enum HostDistribution {
    Uniform { lower: f32, upper: f32 },
    Bernoulli { probability: f32 },
    Normal { mean: f32, std: f32 },
}

/// Every distribution, at parameters away from their defaults.
const DISTRIBUTIONS: [HostDistribution; 3] = [
    HostDistribution::Uniform {
        lower: -3.0,
        upper: 5.0,
    },
    HostDistribution::Bernoulli { probability: 0.3 },
    HostDistribution::Normal {
        mean: 1.5,
        std: 2.0,
    },
];

impl HostDistribution {
    /// Output lines one draw writes.
    fn lines_per_draw(&self) -> usize {
        match self {
            Self::Normal { .. } => Normal::LINES_PER_DRAW,
            Self::Uniform { .. } => Uniform::LINES_PER_DRAW,
            Self::Bernoulli { .. } => Bernoulli::LINES_PER_DRAW,
        }
    }
}

/// `value` rounded to the nearest value of `element`.
fn rounded(element: ElemType, value: f32) -> f32 {
    match element {
        F16 => half::f16::from_f32(value).to_f32(),
        BF16 => half::bf16::from_f32(value).to_f32(),
        _ => value,
    }
}

/// The largest value of `element` below `upper`.
fn largest_below(element: ElemType, upper: f32) -> f32 {
    match element {
        F16 => half_below(
            upper,
            |value| half::f16::from_f32(value).to_bits(),
            |bits| half::f16::from_bits(bits).to_f32(),
        ),
        BF16 => half_below(
            upper,
            |value| half::bf16::from_f32(value).to_bits(),
            |bits| half::bf16::from_bits(bits).to_f32(),
        ),
        _ => upper.next_down(),
    }
}

/// The largest 16-bit float below `upper`, `round` giving the bits of an `f32`'s nearest value
/// and `widen` the value of bits: the nearest value, stepped down while it is not below.
fn half_below(upper: f32, round: impl Fn(f32) -> u16, widen: impl Fn(u16) -> f32) -> f32 {
    let mut bits = round(upper);
    while widen(bits) >= upper {
        bits = bits_before(bits);
    }
    widen(bits)
}

/// The 16-bit float before `bits`, sign and magnitude: a step toward zero above zero, away below,
/// the smallest negative value at zero.
fn bits_before(bits: u16) -> u16 {
    match (bits & 0x7fff, bits & 0x8000) {
        (0, _) => 0x8001,
        (_, 0) => bits - 1,
        _ => bits + 1,
    }
}

/// One component's generator: three Tausworthe generators and an LCG combined by xor, as a unit
/// advances it.
struct HostGenerator {
    taus: [u32; 3],
    lcg: u32,
}

impl HostGenerator {
    /// The generator of stream `stream`: a unit's position in the launch times its line's width,
    /// plus its component.
    fn seeded(stream: usize) -> Self {
        let spread = 1_000_000_007u32.wrapping_mul(stream as u32);
        Self {
            taus: [0, 1, 2].map(|i| spread.wrapping_add(SEEDS[i])),
            lcg: spread.wrapping_add(SEEDS[3]),
        }
    }

    /// Advance every generator and return their combined output.
    fn advance(&mut self) -> u32 {
        let taus = |z: u32, [s1, s2, s3, m]: [u32; 4]| {
            let b = ((z << s1) ^ z) >> s2;
            ((z & m) << s3) ^ b
        };
        self.taus[0] = taus(self.taus[0], [13, 19, 12, 4_294_967_294]);
        self.taus[1] = taus(self.taus[1], [2, 25, 4, 4_294_967_288]);
        self.taus[2] = taus(self.taus[2], [3, 11, 17, 4_294_967_280]);
        self.lcg = self.lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.taus[0] ^ self.taus[1] ^ self.taus[2] ^ self.lcg
    }

    /// The values of one draw of `distribution` off this generator in `element`, one per line it
    /// writes.
    fn draw(&mut self, distribution: HostDistribution, element: ElemType) -> Vec<f32> {
        match distribution {
            HostDistribution::Uniform { lower, upper } => self.uniform(element, [lower, upper]),
            HostDistribution::Bernoulli { probability } => self.bernoulli(probability),
            HostDistribution::Normal { mean, std } => self.normal(element, [mean, std]),
        }
    }

    /// A uniform draw over `[lower, upper)` in `element`, kept below `upper`.
    fn uniform(&mut self, element: ElemType, [lower, upper]: [f32; 2]) -> Vec<f32> {
        let unit = Self::closed_open(self.advance());
        let uniform = unit.mul_add(upper - lower, lower);
        vec![rounded(element, uniform.min(largest_below(element, upper)))]
    }

    /// A Bernoulli draw of probability `probability`.
    fn bernoulli(&mut self, probability: f32) -> Vec<f32> {
        let uniform = Self::closed_open(self.advance());
        vec![if uniform < probability { 1.0 } else { 0.0 }]
    }

    /// A Box-Muller pair of mean `mean` and standard deviation `std` in `element`.
    fn normal(&mut self, element: ElemType, [mean, std]: [f32; 2]) -> Vec<f32> {
        let unit_0 = Self::open(self.advance());
        let unit_1 = Self::open(self.advance());
        let angle = 2.0 * core::f32::consts::PI * unit_1;
        let radius = (unit_0.ln() * -2.0).sqrt() * std;
        vec![
            rounded(element, angle.cos().mul_add(radius, mean)),
            rounded(element, angle.sin().mul_add(radius, mean)),
        ]
    }

    /// `value` in `[0, 1)`, from its upper 24 bits.
    fn closed_open(value: u32) -> f32 {
        (value >> 8) as f32 / 16_777_216.0
    }

    /// `value` in `(0, 1)`, from its upper 23 bits.
    fn open(value: u32) -> f32 {
        ((value >> 9) as f32 + 1.0) / 8_388_609.0
    }
}

/// The random microkernel `hw` picks for each case.
pub struct Random {
    pub hw: Hardware,
}

/// Which microkernel draws the run.
#[derive(Debug, Clone, Copy)]
pub enum RandomScope {
    /// `units` units at their settings, each over `lines` lines.
    Unit {
        settings: UnitRandomMicrokernelSettings,
        lines: usize,
        units: usize,
    },
    /// One plane at its settings, over `steps` steps.
    Plane {
        settings: PlaneRandomMicrokernelSettings,
        steps: usize,
    },
}

/// A distribution drawn by a scope in `element`, `width` values a line, into an output whose end
/// cuts the last `cut_line_count` lines of the run, in a buffer `spare_line_count` lines longer
/// than the output, which nothing may write.
#[derive(Debug, Clone, Copy)]
pub struct RandomCase {
    pub distribution: HostDistribution,
    pub scope: RandomScope,
    pub width: usize,
    pub element: ElemType,
    pub cut_line_count: usize,
    pub spare_line_count: usize,
}

impl RandomCase {
    /// Every distribution drawn by `scope` into a whole output, at each of `widths` and
    /// `elements`.
    pub fn every_distribution(
        scope: RandomScope,
        widths: &[usize],
        elements: &[ElemType],
    ) -> Vec<Self> {
        elements
            .iter()
            .flat_map(|&element| {
                widths.iter().flat_map(move |&width| {
                    DISTRIBUTIONS.map(|distribution| Self {
                        distribution,
                        scope,
                        width,
                        element,
                        cut_line_count: 0,
                        spare_line_count: 0,
                    })
                })
            })
            .collect()
    }

    /// A uniform draw by `scope`, four values a line, at each bound the element rounds half the
    /// interval up to: a step of one at 1024 in `f16`, at 2^23 in `f32` and at 128 in `bf16`, last,
    /// as a device without `bf16` stops a strict run there.
    pub fn upper_bounds(scope: RandomScope) -> [Self; 3] {
        [
            (F16, 1024.0, 1025.0),
            (F32, 8_388_608.0, 8_388_609.0),
            (BF16, 128.0, 129.0),
        ]
        .map(|(element, lower, upper)| Self {
            distribution: HostDistribution::Uniform { lower, upper },
            scope,
            width: 4,
            element,
            cut_line_count: 0,
            spare_line_count: 0,
        })
    }
}

impl Random {
    /// # Errors
    ///
    /// Why the device runs no such microkernel.
    fn launch_at(&self, case: &RandomCase) -> Result<RandomLaunch, Decline> {
        let lines_per_draw = case.distribution.lines_per_draw();
        match case.scope {
            RandomScope::Unit {
                settings,
                lines,
                units,
            } => RandomLaunch::unit(
                &self.hw,
                &settings,
                [lines, case.width],
                lines_per_draw,
                units,
                case.cut_line_count,
            ),
            RandomScope::Plane { settings, steps } => RandomLaunch::plane(
                &self.hw,
                &settings,
                case.width,
                lines_per_draw,
                steps,
                case.cut_line_count,
            ),
        }
    }

    /// Every value `launch` writes of `distribution` in `element`: each lane's generators
    /// replayed, a unit's lines a run of its own, a plane lane's every `plane_width` lines from
    /// its first, the runs cut at the output's end.
    fn values(
        launch: &RandomLaunch,
        distribution: HostDistribution,
        element: ElemType,
    ) -> Vec<f32> {
        let width = launch.width;
        // Each lane's lines: how many, how far apart the lanes' first lie, and the lines.
        let (lanes, lane_lines, lane_step, line_step) = match launch.microkernel {
            RandomMicrokernel::Unit(_) => (
                launch.work_item_count,
                launch.run_line_count,
                launch.run_line_count,
                1,
            ),
            RandomMicrokernel::Plane(_) => (
                launch.plane_width,
                launch.run_line_count / launch.plane_width,
                1,
                launch.plane_width,
            ),
        };
        let draws = lane_lines.div_ceil(distribution.lines_per_draw());
        let output_values = launch.output_line_count * width;
        let mut out = vec![f32::NAN; output_values];
        for lane in 0..lanes {
            for component in 0..width {
                let mut generator = HostGenerator::seeded(lane * width + component);
                let drawn: Vec<f32> = (0..draws)
                    .flat_map(|_| generator.draw(distribution, element))
                    .take(lane_lines)
                    .collect();
                for (i, value) in drawn.into_iter().enumerate() {
                    let at = (lane * lane_step + i * line_step) * width + component;
                    if at < output_values {
                        out[at] = value;
                    }
                }
            }
        }
        out
    }
}

impl ScopeChecker for Random {
    type Case = RandomCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let usage = client.properties().features.type_usage(case.element);
        if !usage.contains(TypeUsage::Buffer) || !usage.contains(TypeUsage::Conversion) {
            return Err(Decline::Unserved {
                why: "the device stores and converts no such element",
            });
        }
        let launch = self.launch_at(case)?;
        let values = (launch.output_line_count + case.spare_line_count) * launch.width;
        let out = TestInput::builder(client.clone(), shape![values])
            .dtype(case.element)
            .custom(vec![POISON; values])
            .generate_without_host_data();
        let arg = out.clone().binding().into_tensor_arg();
        let seeds = SeedsLaunch::new(SEEDS[0], SEEDS[1], SEEDS[2], SEEDS[3]);
        let element = case.element;
        match case.distribution {
            HostDistribution::Uniform { lower, upper } => launch.launch::<Uniform>(
                client,
                arg,
                element,
                UniformArgsLaunch::new(lower, upper),
                seeds,
            ),
            HostDistribution::Bernoulli { probability } => launch.launch::<Bernoulli>(
                client,
                arg,
                element,
                BernoulliArgsLaunch::new(probability),
                seeds,
            ),
            HostDistribution::Normal { mean, std } => launch.launch::<Normal>(
                client,
                arg,
                element,
                NormalArgsLaunch::new(mean, std),
                seeds,
            ),
        }?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let launch = self
            .launch_at(case)
            .unwrap_or_else(|why| panic!("{case:?} launched: {why:?}"));
        let mut values = Self::values(&launch, case.distribution, case.element);
        values.extend(vec![POISON; case.spare_line_count * launch.width]);
        let shape = shape![values.len()];
        vec![HostData::row_major(HostDataVec::F32(values), shape)]
    }

    /// Exact for a uniform or a Bernoulli draw; a normal one goes through the device's (or the
    /// polynomials') `ln`, `cos` and `sin`, and a narrow element can round that one value apart.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match (case.distribution, case.element) {
            (HostDistribution::Normal { .. }, F32) => 1e-3,
            (HostDistribution::Normal { .. }, _) => 2e-3,
            _ => 1e-6,
        }
    }
}
