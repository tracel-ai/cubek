//! Component tests for coordinate-seeded [`UnitMapMicrokernel`] and [`PlaneMapMicrokernel`]
//! pseudorandom generation against a host stream-by-stream reference.

use crate::launch::map_generate::{MapGenerateLaunch, MapGenerateMicrokernel};
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::map::plane::{PlaneMapMicrokernel, PlaneMapMicrokernelSettings};
use cubek_microkernel::map::unit::{UnitMapMicrokernel, UnitMapMicrokernelSettings};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::operand::PrngDistribution;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const POISON: f32 = -7.0;
const SEEDS: [u32; 4] = [12_345, 67_890, 13_579, 24_680];

#[derive(Debug, Clone, Copy)]
enum HostDistribution {
    Uniform { lower: f32, upper: f32 },
    Bernoulli { probability: f32 },
    Normal { mean: f32, std: f32 },
}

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
    fn prng(self) -> PrngDistribution {
        match self {
            Self::Uniform { .. } => PrngDistribution::Uniform,
            Self::Bernoulli { .. } => PrngDistribution::Bernoulli,
            Self::Normal { .. } => PrngDistribution::Normal,
        }
    }

    fn params(self) -> [f32; 2] {
        match self {
            Self::Uniform { lower, upper } => [lower, upper],
            Self::Bernoulli { probability } => [probability, 0.0],
            Self::Normal { mean, std } => [mean, std],
        }
    }

    fn lines_per_draw(self) -> usize {
        self.prng().lines_per_draw_count()
    }
}

fn rounded(element: ElemType, value: f32) -> f32 {
    match element {
        F16 => half::f16::from_f32(value).to_f32(),
        BF16 => half::bf16::from_f32(value).to_f32(),
        _ => value,
    }
}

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

fn half_below(upper: f32, round: impl Fn(f32) -> u16, widen: impl Fn(u16) -> f32) -> f32 {
    let mut bits = round(upper);
    while widen(bits) >= upper {
        bits = match (bits & 0x7fff, bits & 0x8000) {
            (0, _) => 0x8001,
            (_, 0) => bits - 1,
            _ => bits + 1,
        };
    }
    widen(bits)
}

struct HostGenerator {
    taus: [u32; 3],
    lcg: u32,
}

impl HostGenerator {
    fn seeded(stream: usize) -> Self {
        let spread = 1_000_000_007u32.wrapping_mul(stream as u32);
        Self {
            taus: [0, 1, 2].map(|i| spread.wrapping_add(SEEDS[i])),
            lcg: spread.wrapping_add(SEEDS[3]),
        }
    }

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

    fn draw(&mut self, distribution: HostDistribution, element: ElemType) -> Vec<f32> {
        match distribution {
            HostDistribution::Uniform { lower, upper } => {
                let unit = ((self.advance() >> 8) as f32) / 16_777_216.0;
                let uniform = unit.mul_add(upper - lower, lower);
                vec![rounded(element, uniform.min(largest_below(element, upper)))]
            }
            HostDistribution::Bernoulli { probability } => {
                let uniform = ((self.advance() >> 8) as f32) / 16_777_216.0;
                vec![if uniform < probability { 1.0 } else { 0.0 }]
            }
            HostDistribution::Normal { mean, std } => {
                let unit_0 = (((self.advance() >> 9) as f32) + 1.0) / 8_388_609.0;
                let unit_1 = (((self.advance() >> 9) as f32) + 1.0) / 8_388_609.0;
                let angle = 2.0 * core::f32::consts::PI * unit_1;
                let radius = (unit_0.ln() * -2.0).sqrt() * std;
                vec![
                    rounded(element, angle.cos().mul_add(radius, mean)),
                    rounded(element, angle.sin().mul_add(radius, mean)),
                ]
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum GenerateScope {
    Unit {
        settings: UnitMapMicrokernelSettings,
        lines: usize,
        units: usize,
    },
    Plane {
        settings: PlaneMapMicrokernelSettings,
        steps: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct GenerateCase {
    distribution: HostDistribution,
    scope: GenerateScope,
    width: usize,
    element: ElemType,
    cut_line_count: usize,
    spare_line_count: usize,
}

impl GenerateCase {
    fn every_distribution(
        scope: GenerateScope,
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

    fn upper_bounds(scope: GenerateScope) -> [Self; 3] {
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

struct GenerateChecker {
    hw: Hardware,
}

impl GenerateChecker {
    fn launch_at(&self, case: &GenerateCase) -> Result<MapGenerateLaunch, Decline> {
        match case.scope {
            GenerateScope::Unit {
                settings,
                lines,
                units,
            } => MapGenerateLaunch::unit(
                &self.hw,
                &settings,
                case.distribution.prng(),
                case.element,
                [lines, case.width],
                units,
                case.cut_line_count,
            ),
            GenerateScope::Plane { settings, steps } => MapGenerateLaunch::plane(
                &self.hw,
                &settings,
                case.distribution.prng(),
                case.element,
                case.width,
                steps,
                case.cut_line_count,
            ),
        }
    }

    fn values(
        launch: &MapGenerateLaunch,
        distribution: HostDistribution,
        element: ElemType,
    ) -> Vec<f32> {
        let width = launch.width;
        let (lanes, lane_lines, lane_step, line_step, stream_step) = match launch.microkernel {
            MapGenerateMicrokernel::Unit(_) => (
                launch.work_item_count,
                launch.run_line_count,
                launch.run_line_count,
                1,
                launch.run_line_count,
            ),
            MapGenerateMicrokernel::Plane(_) => (
                launch.plane_width,
                launch.run_line_count / launch.plane_width,
                1,
                launch.plane_width,
                1,
            ),
        };
        let draws = lane_lines.div_ceil(distribution.lines_per_draw());
        let output_values = launch.output_line_count * width;
        let mut out = vec![f32::NAN; output_values];
        for lane in 0..lanes {
            for component in 0..width {
                let stream = lane * stream_step * width + component;
                let mut generator = HostGenerator::seeded(stream);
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

impl ScopeChecker for GenerateChecker {
    type Case = GenerateCase;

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
        launch.launch(client, arg, case.element, case.distribution.params(), SEEDS)?;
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

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match (case.distribution, case.element) {
            (HostDistribution::Normal { .. }, F32) => 1e-3,
            (HostDistribution::Normal { .. }, _) => 2e-3,
            _ => 1e-6,
        }
    }
}

#[test]
fn unit_map_generates_every_distribution_like_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = UnitMapMicrokernel::settings(&hw);
    let scope = |settings| GenerateScope::Unit {
        settings,
        lines: 63,
        units: 1,
    };
    let cases: Vec<_> = settings
        .iter()
        .flat_map(|&settings| {
            GenerateCase::every_distribution(scope(settings), &[1, 4], &[F32, F16])
        })
        .chain(GenerateCase::upper_bounds(scope(settings[0])))
        .collect();
    GenerateChecker { hw }.check(cases);
}

#[test]
fn unit_map_cut_short_and_odd_runs_respect_bounds() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = UnitMapMicrokernel::settings(&hw)[0];
    let cut_cases: Vec<_> = GenerateCase::every_distribution(
        GenerateScope::Unit {
            settings,
            lines: 63,
            units: 1,
        },
        &[4],
        &[F32],
    )
    .into_iter()
    .map(|case| GenerateCase {
        cut_line_count: 6,
        ..case
    })
    .collect();
    let spare_cases: Vec<_> = GenerateCase::every_distribution(
        GenerateScope::Unit {
            settings,
            lines: 63,
            units: 2 * hw.dispatch_plane_size() as usize,
        },
        &[1],
        &[F32],
    )
    .into_iter()
    .map(|case| GenerateCase {
        spare_line_count: 1,
        ..case
    })
    .collect();
    GenerateChecker { hw }.check(cut_cases.into_iter().chain(spare_cases));
}

#[test]
fn plane_map_generates_every_distribution_like_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneMapMicrokernel::settings(&hw);
    let cases: Vec<_> = settings
        .iter()
        .flat_map(|&settings| {
            [3, 9].into_iter().flat_map(move |steps| {
                let scope = GenerateScope::Plane { settings, steps };
                GenerateCase::every_distribution(scope, &[1, 4], &[F32, F16])
            })
        })
        .chain(GenerateCase::upper_bounds(GenerateScope::Plane {
            settings: settings[0],
            steps: 3,
        }))
        .collect();
    GenerateChecker { hw }.check(cases);
}

#[test]
fn plane_map_cut_short_writes_up_to_output_end() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let settings = PlaneMapMicrokernel::settings(&hw)[0];
    let scope = GenerateScope::Plane { settings, steps: 3 };
    let cases: Vec<_> = GenerateCase::every_distribution(scope, &[4], &[F32])
        .into_iter()
        .map(|case| GenerateCase {
            cut_line_count: 3,
            ..case
        })
        .collect();
    GenerateChecker { hw }.check(cases);
}
