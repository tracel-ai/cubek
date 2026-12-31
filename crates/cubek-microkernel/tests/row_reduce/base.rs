//! Host references and `ScopeChecker` for generic row-reduce microkernels (`Plane`, `Cube`,
//! `CubeGroups`) across both RMS-norm (with `aux` + `scalar0`) and max-centering (aux-free,
//! scalar-free) programs.

use crate::launch::row_reduce::{RowReduceLaunch, RowReduceSettings};
use crate::launch::{Lines, RowBatch};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::Monoid;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::map::{
    MAX_MAP_INPUT_COUNT, MAX_MAP_STEP_COUNT, MapInputView, MapOperand, MapProgram, MapStep,
    MapStepOp,
};
use cubek_microkernel::row_reduce::RowReduceProgram;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};
use half::f16;

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

const EPSILON: f32 = 1e-5;

fn rms_norm(input: &[f32], dim: usize) -> Vec<f32> {
    let weight: Vec<f32> = (0..dim).map(|i| ((i * 11) % 17) as f32 / 8.0).collect();
    input
        .chunks(dim)
        .flat_map(|row| {
            let mean = row.iter().map(|&x| f64::from(x * x)).sum::<f64>() / dim as f64;
            let factor = (1.0 / (mean + f64::from(EPSILON)).sqrt()) as f32;
            row.iter().zip(&weight).map(move |(x, w)| x * factor * w)
        })
        .collect()
}

/// Small eighths off by a step `f16` drops from the larger sums, so the sum has to round.
fn addend(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 5) % 7) as f32 / 8.0 + 1.0 / 1024.0)
        .collect()
}

#[derive(Debug, Clone, Copy)]
pub enum RowReduceProgramKind {
    /// `out = x / sqrt(mean(x^2) + eps) * weight` (uses `aux` + `scalar0`).
    RmsNorm,
    /// `out = x - max(x)` (no `aux`, no `scalar0`).
    MaxCenter,
    /// [`RmsNorm`](Self::RmsNorm) of `input + addend`, the sum written too.
    ResidualRmsNorm,
}

impl RowReduceProgramKind {
    pub fn program(self) -> RowReduceProgram {
        match self {
            Self::ResidualRmsNorm => RowReduceProgram {
                load: Some(add_program()),
                writes_held: true,
                ..Self::RmsNorm.program()
            },
            Self::RmsNorm => {
                let mut pro = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                pro[0] = MapStep {
                    op: MapStepOp::Mul,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Input(0),
                };
                let mut post = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                post[0] = MapStep {
                    op: MapStepOp::Div,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Input(2),
                };
                post[1] = MapStep {
                    op: MapStepOp::RsqrtEps,
                    lhs: MapOperand::Step(0),
                    rhs: MapOperand::Input(1),
                };
                let mut epi = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                epi[0] = MapStep {
                    op: MapStepOp::Mul,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Input(1),
                };
                epi[1] = MapStep {
                    op: MapStepOp::Mul,
                    lhs: MapOperand::Step(0),
                    rhs: MapOperand::Input(2),
                };
                RowReduceProgram {
                    monoid: Monoid::Sum,
                    load: None,
                    writes_held: false,
                    writes_amax: false,
                    prologue: MapProgram {
                        input_count: 1,
                        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                        step_count: 1,
                        steps: pro,
                        output_step_index: 0,
                        has_scalar_input: false,
                    },
                    scalar_post: MapProgram {
                        input_count: 3,
                        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                        step_count: 2,
                        steps: post,
                        output_step_index: 1,
                        has_scalar_input: true,
                    },
                    epilogue: MapProgram {
                        input_count: 3,
                        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                        step_count: 2,
                        steps: epi,
                        output_step_index: 1,
                        has_scalar_input: false,
                    },
                    has_aux_input: true,
                    has_scalar_input: true,
                }
            }
            Self::MaxCenter => {
                let mut id = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                id[0] = MapStep {
                    op: MapStepOp::Identity,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Unused,
                };
                let identity = MapProgram {
                    input_count: 1,
                    inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                    step_count: 1,
                    steps: id,
                    output_step_index: 0,
                    has_scalar_input: false,
                };
                let mut epi = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
                epi[0] = MapStep {
                    op: MapStepOp::Sub,
                    lhs: MapOperand::Input(0),
                    rhs: MapOperand::Input(1),
                };
                RowReduceProgram {
                    monoid: Monoid::Max,
                    load: None,
                    writes_held: false,
                    writes_amax: false,
                    prologue: identity,
                    scalar_post: MapProgram {
                        input_count: 3,
                        ..identity
                    },
                    epilogue: MapProgram {
                        input_count: 2,
                        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
                        step_count: 1,
                        steps: epi,
                        output_step_index: 0,
                        has_scalar_input: false,
                    },
                    has_aux_input: false,
                    has_scalar_input: false,
                }
            }
        }
    }
}

fn add_program() -> MapProgram {
    let mut steps = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    steps[0] = MapStep {
        op: MapStepOp::Add,
        lhs: MapOperand::Input(0),
        rhs: MapOperand::Input(1),
    };
    MapProgram {
        input_count: 2,
        inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
        step_count: 1,
        steps,
        output_step_index: 0,
        has_scalar_input: false,
    }
}

pub struct RowReduceChecker {
    pub hw: Hardware,
}

#[derive(Debug, Clone, Copy)]
pub struct RowReduceCase {
    pub kind: RowReduceProgramKind,
    pub element: ElemType,
    pub batch: RowBatch,
    pub settings: RowReduceSettings,
    pub planned: Lines,
    pub bound: Lines,
}

impl RowReduceCase {
    pub fn every_shape(settings: impl IntoIterator<Item = RowReduceSettings>) -> Vec<Self> {
        let [one, widest] = Lines::EVERY.map(|lines| (lines, lines));
        let widths = [one, widest, (Lines::Widest, Lines::One)];
        let settings: Vec<_> = settings.into_iter().collect();
        let summed = settings.clone().into_iter().flat_map(Self::summed);
        [
            RowReduceProgramKind::RmsNorm,
            RowReduceProgramKind::MaxCenter,
        ]
        .into_iter()
        .flat_map(|kind| {
            settings.iter().copied().flat_map(move |settings| {
                [F16, F32].into_iter().flat_map(move |element| {
                    widths.into_iter().flat_map(move |(planned, bound)| {
                        RowBatch::SHAPES.map(move |batch| Self {
                            kind,
                            element,
                            batch,
                            settings,
                            planned,
                            bound,
                        })
                    })
                })
            })
        })
        .chain(summed)
        .collect()
    }

    /// A row the units divide and one they do not, its sum rounded to `f16`.
    fn summed(settings: RowReduceSettings) -> impl Iterator<Item = Self> {
        let [divided, undivided, _] = RowBatch::SHAPES;
        [divided, undivided].into_iter().map(move |batch| Self {
            kind: RowReduceProgramKind::ResidualRmsNorm,
            element: F16,
            batch,
            settings,
            planned: Lines::Widest,
            bound: Lines::Widest,
        })
    }
}

impl ScopeChecker for RowReduceChecker {
    type Case = RowReduceCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let program = case.kind.program();
        let launch = RowReduceLaunch::new(
            &self.hw,
            program,
            case.element,
            case.batch,
            &case.settings,
            case.planned,
            case.bound,
        )?;
        let RowBatch { rows, dim } = case.batch;
        let tensor = |values: Vec<f32>, shape| {
            TestInput::builder(client.clone(), shape)
                .dtype(case.element)
                .custom(values)
                .generate_without_host_data()
        };
        let input = tensor(RowBatch::eighths(rows * dim), shape![1, rows, dim]);
        let aux = match program.has_aux_input {
            true => {
                let weight: Vec<f32> = (0..dim).map(|i| ((i * 11) % 17) as f32 / 8.0).collect();
                Some(tensor(weight, shape![dim]))
            }
            false => None,
        };
        let out = tensor(vec![-7.0; rows * dim], shape![1, rows, dim]);
        let residual = program.load.map(|_| {
            let addend = tensor(addend(rows * dim), shape![1, rows, dim]);
            (addend, tensor(vec![-7.0; rows * dim], shape![1, rows, dim]))
        });
        let scalar0 = match program.has_scalar_input {
            true => Some(EPSILON),
            false => None,
        };
        launch.launch(
            client,
            input.binding(),
            residual
                .as_ref()
                .map(|(addend, _)| addend.clone().binding()),
            aux.as_ref().map(|t| t.clone().binding()),
            out.clone().binding(),
            residual.as_ref().map(|(_, sum)| sum.clone().binding()),
            scalar0,
            None,
        )?;
        let written = |name, tensor| Written {
            name,
            tensor,
            host: HostDataType::F32,
        };
        let sum = residual.map(|(_, sum)| written("sum", sum));
        Ok([written("out", out)].into_iter().chain(sum).collect())
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let RowBatch { rows, dim } = case.batch;
        let mut input = RowBatch::eighths(rows * dim);
        let sum = case.kind.program().load.map(|_| {
            input
                .iter_mut()
                .zip(addend(rows * dim))
                .for_each(|(x, r)| *x = f16::from_f32(*x + r).to_f32());
            input.clone()
        });
        let out: Vec<f32> = match case.kind {
            RowReduceProgramKind::RmsNorm | RowReduceProgramKind::ResidualRmsNorm => {
                rms_norm(&input, dim)
            }
            RowReduceProgramKind::MaxCenter => input
                .chunks(dim)
                .flat_map(|row| {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    row.iter().map(move |&x| x - max)
                })
                .collect(),
        };
        [out]
            .into_iter()
            .chain(sum)
            .map(|values| HostData::row_major(HostDataVec::F32(values), shape![1, rows, dim]))
            .collect()
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-4,
            _ => 4e-3,
        }
    }

    fn tolerance_of(&self, case: &Self::Case, name: &'static str) -> f32 {
        match name {
            "sum" => 0.0,
            _ => self.tolerance(case),
        }
    }
}
