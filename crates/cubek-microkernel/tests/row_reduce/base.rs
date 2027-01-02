//! Host references and `ScopeChecker` for generic row-reduce microkernels (`Plane`, `Cube`,
//! `CubeGroups`) across RMS-norm, max-centering, 2-input residual-add RMS-norm (scaled and
//! unscaled) with live side output, and global finite `amax`.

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
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, TestOutcome, ValidationResult,
    Written,
};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

const EPSILON: f32 = 1e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReduceProgramKind {
    /// `out = x / sqrt(mean(x^2) + eps) * weight` (uses `aux` + `scalar0`).
    RmsNorm,
    /// `out = x - max(x)` (no `aux`, no `scalar0`).
    MaxCenter,
    /// `side = x + r; out = side / sqrt(mean(side^2) + eps) * weight` (2-in + `side_out` + `aux`).
    AddRmsNormScaled,
    /// `side = x + r; out = side / sqrt(mean(side^2) + eps)` (2-in + `side_out`, no `aux`).
    AddRmsNormUnscaled,
    /// As `AddRmsNormScaled`, also publishing finite `amax` of `out`.
    AddRmsNormScaledAmax,
    /// As `AddRmsNormUnscaled`, also publishing finite `amax` of `out`.
    AddRmsNormUnscaledAmax,
}

impl RowReduceProgramKind {
    pub fn program(self) -> RowReduceProgram {
        match self {
            Self::RmsNorm => rms_norm_program(false, true, false, false),
            Self::AddRmsNormScaled => rms_norm_program(true, true, true, false),
            Self::AddRmsNormUnscaled => rms_norm_program(true, false, true, false),
            Self::AddRmsNormScaledAmax => rms_norm_program(true, true, true, true),
            Self::AddRmsNormUnscaledAmax => rms_norm_program(true, false, true, true),
            Self::MaxCenter => max_center_program(),
        }
    }
}

fn rms_norm_program(
    has_second_input: bool,
    has_aux_input: bool,
    has_side_output: bool,
    has_amax_output: bool,
) -> RowReduceProgram {
    let mut pro = [MapStep::UNUSED; MAX_MAP_STEP_COUNT];
    let (pro_input_count, pro_step_count, pro_out_idx, held_step_index) = match has_second_input {
        true => {
            pro[0] = MapStep {
                op: MapStepOp::Add,
                lhs: MapOperand::Input(0),
                rhs: MapOperand::Input(1),
            };
            pro[1] = MapStep {
                op: MapStepOp::Mul,
                lhs: MapOperand::Step(0),
                rhs: MapOperand::Step(0),
            };
            (2, 2, 1u8, Some(0u8))
        }
        false => {
            pro[0] = MapStep {
                op: MapStepOp::Mul,
                lhs: MapOperand::Input(0),
                rhs: MapOperand::Input(0),
            };
            (1, 1, 0u8, None)
        }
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
    let (epi_input_count, epi_step_count, epi_out_idx) = match has_aux_input {
        true => {
            epi[1] = MapStep {
                op: MapStepOp::Mul,
                lhs: MapOperand::Step(0),
                rhs: MapOperand::Input(2),
            };
            (3, 2, 1u8)
        }
        false => (2, 1, 0u8),
    };
    RowReduceProgram {
        monoid: Monoid::Sum,
        prologue: MapProgram {
            input_count: pro_input_count,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: pro_step_count,
            steps: pro,
            output_step_index: pro_out_idx,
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
            input_count: epi_input_count,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: epi_step_count,
            steps: epi,
            output_step_index: epi_out_idx,
            has_scalar_input: false,
        },
        held_step_index,
        has_second_input,
        has_aux_input,
        has_scalar_input: true,
        has_side_output,
        has_amax_output,
    }
}

fn max_center_program() -> RowReduceProgram {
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
        held_step_index: None,
        has_second_input: false,
        has_aux_input: false,
        has_scalar_input: false,
        has_side_output: false,
        has_amax_output: false,
    }
}

fn residual_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) / 8.0)
        .collect()
}

fn round_elem(value: f32, element: ElemType) -> f32 {
    match element {
        F16 => half::f16::from_f32(value).to_f32(),
        _ => value,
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
        .collect()
    }

    pub fn generalized_cases(settings: impl IntoIterator<Item = RowReduceSettings>) -> Vec<Self> {
        let settings: Vec<_> = settings.into_iter().collect();
        let shapes = [
            RowBatch { rows: 5, dim: 111 },
            RowBatch { rows: 3, dim: 320 },
        ];
        [
            RowReduceProgramKind::AddRmsNormScaled,
            RowReduceProgramKind::AddRmsNormUnscaled,
            RowReduceProgramKind::AddRmsNormScaledAmax,
            RowReduceProgramKind::AddRmsNormUnscaledAmax,
        ]
        .into_iter()
        .flat_map(|kind| {
            settings.iter().copied().flat_map(move |settings| {
                [F16, F32].into_iter().flat_map(move |element| {
                    shapes.into_iter().map(move |batch| Self {
                        kind,
                        element,
                        batch,
                        settings,
                        planned: Lines::Widest,
                        bound: Lines::Widest,
                    })
                })
            })
        })
        .collect()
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
        let input1 = program
            .has_second_input
            .then(|| tensor(residual_values(rows * dim), shape![1, rows, dim]));
        let aux = program.has_aux_input.then(|| {
            let weight: Vec<f32> = (0..dim).map(|i| ((i * 11) % 17) as f32 / 8.0).collect();
            tensor(weight, shape![dim])
        });
        let out = tensor(vec![-7.0; rows * dim], shape![1, rows, dim]);
        let side_out = program
            .has_side_output
            .then(|| tensor(vec![-9.0; rows * dim], shape![1, rows, dim]));
        let amax = program.has_amax_output.then(|| {
            TestInput::builder(client.clone(), shape![1])
                .dtype(F32)
                .zeros()
                .generate_without_host_data()
        });
        // SAFETY: `amax` holds one 4-byte `f32` word initialized to zero.
        let amax_arg = amax
            .as_ref()
            .map(|t| unsafe { BufferArg::from_raw_parts(t.handle.clone(), 1) });
        let scalar0 = program.has_scalar_input.then_some(EPSILON);
        launch.launch(
            client,
            input.binding().into_tensor_arg(),
            input1
                .as_ref()
                .map(|t| t.clone().binding().into_tensor_arg()),
            aux.as_ref().map(|t| t.clone().binding().into_tensor_arg()),
            out.clone().binding().into_tensor_arg(),
            side_out
                .as_ref()
                .map(|t| t.clone().binding().into_tensor_arg()),
            amax_arg,
            scalar0,
        )?;
        let mut written = vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }];
        if let Some(side) = side_out {
            written.push(Written {
                name: "side_out",
                tensor: side,
                host: HostDataType::F32,
            });
        }
        if let Some(amax_tensor) = amax {
            written.push(Written {
                name: "amax",
                tensor: amax_tensor,
                host: HostDataType::F32,
            });
        }
        Ok(written)
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let RowBatch { rows, dim } = case.batch;
        let program = case.kind.program();
        let input = RowBatch::eighths(rows * dim);
        let residual = residual_values(rows * dim);
        let held: Vec<f32> = match program.has_second_input {
            true => input
                .iter()
                .zip(&residual)
                .map(|(&x, &r)| {
                    round_elem(
                        round_elem(x, case.element) + round_elem(r, case.element),
                        case.element,
                    )
                })
                .collect(),
            false => input.iter().map(|&x| round_elem(x, case.element)).collect(),
        };
        let out: Vec<f32> = match case.kind {
            RowReduceProgramKind::MaxCenter => held
                .chunks(dim)
                .flat_map(|row| {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    row.iter().map(move |&x| round_elem(x - max, case.element))
                })
                .collect(),
            RowReduceProgramKind::RmsNorm
            | RowReduceProgramKind::AddRmsNormScaled
            | RowReduceProgramKind::AddRmsNormScaledAmax => {
                let weight: Vec<f32> = (0..dim).map(|i| ((i * 11) % 17) as f32 / 8.0).collect();
                held.chunks(dim)
                    .flat_map(|row| {
                        let mean = row.iter().map(|&x| f64::from(x * x)).sum::<f64>() / dim as f64;
                        let factor = (1.0 / (mean + f64::from(EPSILON)).sqrt()) as f32;
                        row.iter()
                            .zip(&weight)
                            .map(move |(&x, &w)| round_elem(x * factor * w, case.element))
                    })
                    .collect()
            }
            RowReduceProgramKind::AddRmsNormUnscaled
            | RowReduceProgramKind::AddRmsNormUnscaledAmax => held
                .chunks(dim)
                .flat_map(|row| {
                    let mean = row.iter().map(|&x| f64::from(x * x)).sum::<f64>() / dim as f64;
                    let factor = (1.0 / (mean + f64::from(EPSILON)).sqrt()) as f32;
                    row.iter()
                        .map(move |&x| round_elem(x * factor, case.element))
                })
                .collect(),
        };
        let mut refs = vec![HostData::row_major(
            HostDataVec::F32(out.clone()),
            shape![1, rows, dim],
        )];
        if program.has_side_output {
            refs.push(HostData::row_major(
                HostDataVec::F32(held),
                shape![1, rows, dim],
            ));
        }
        if program.has_amax_output {
            let max_abs = out
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(0.0f32, |acc, v| acc.max(v.abs()));
            refs.push(HostData::row_major(
                HostDataVec::F32(vec![max_abs]),
                shape![1],
            ));
        }
        refs
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-4,
            _ => 4e-3,
        }
    }
}

/// Launches `settings` with non-finite values (`+Inf`, `-Inf`, `NaN`) in row 0 and finite values
/// in remaining overhanging rows, asserting `amax` equals the exact largest finite output magnitude.
pub fn assert_amax_ignores_non_finite_and_overhang(settings: RowReduceSettings) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let program = RowReduceProgramKind::AddRmsNormUnscaledAmax.program();
    let batch = RowBatch { rows: 5, dim: 64 };
    let launch = match RowReduceLaunch::new(
        &hw,
        program,
        F32,
        batch,
        &settings,
        Lines::Widest,
        Lines::Widest,
    ) {
        Ok(launch) => launch,
        Err(err) if err.is_broken() => panic!("unexpected broken decline: {err}"),
        Err(err) => {
            TestOutcome::Validated(ValidationResult::Skipped(err.to_string())).enforce();
            return;
        }
    };

    let mut x_vals = vec![0.0f32; batch.rows * batch.dim];
    let mut r_vals = vec![0.0f32; batch.rows * batch.dim];
    x_vals[0] = f32::INFINITY;
    x_vals[1] = f32::NEG_INFINITY;
    x_vals[2] = f32::NAN;
    for row in 1..batch.rows {
        for col in 0..batch.dim {
            let idx = row * batch.dim + col;
            x_vals[idx] = ((row * 5 + col * 3) % 13) as f32 / 4.0 - 1.5;
            r_vals[idx] = ((row * 2 + col) % 7) as f32 / 8.0;
        }
    }

    let make = |values: Vec<f32>| {
        TestInput::builder(client.clone(), shape![1, batch.rows, batch.dim])
            .dtype(F32)
            .custom(values)
            .generate_without_host_data()
    };
    let input = make(x_vals);
    let input1 = make(r_vals);
    let out = make(vec![0.0; batch.rows * batch.dim]);
    let side_out = make(vec![0.0; batch.rows * batch.dim]);
    let amax = TestInput::builder(client.clone(), shape![1])
        .dtype(F32)
        .zeros()
        .generate_without_host_data();
    // SAFETY: `amax` holds one 4-byte `f32` word initialized to zero.
    let amax_arg = unsafe { BufferArg::from_raw_parts(amax.handle.clone(), 1) };

    launch
        .launch(
            &client,
            input.binding().into_tensor_arg(),
            Some(input1.binding().into_tensor_arg()),
            None,
            out.clone().binding().into_tensor_arg(),
            Some(side_out.binding().into_tensor_arg()),
            Some(amax_arg),
            Some(EPSILON),
        )
        .expect("launch succeeds");

    let out_host = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    let mut expected_max = 0.0f32;
    for row in 0..batch.rows {
        for col in 0..batch.dim {
            let v = out_host.get_f32(&[0, row, col]);
            if v.is_finite() {
                expected_max = expected_max.max(v.abs());
            }
        }
    }
    let got = HostData::from_tensor_handle(&client, amax, HostDataType::F32).get_f32(&[0]);
    assert!(expected_max > 0.0);
    assert_eq!(got.to_bits(), expected_max.to_bits());
}

/// Launches `settings` with an epilogue that maps masked `0.0` overhanging rows to a large
/// nonzero value (`rsqrt(0 + 1e-6) = 1000.0`) while in-bounds rows evaluate to `~0.5`, proving
/// that overhanging rows never pollute `amax`.
pub fn assert_amax_overhang_masks_nonzero_on_zero_epilogue(settings: RowReduceSettings) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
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
        op: MapStepOp::Identity,
        lhs: MapOperand::Input(1),
        rhs: MapOperand::Unused,
    };
    let program = RowReduceProgram {
        monoid: Monoid::Sum,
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
            input_count: 2,
            inputs: [MapInputView::UNUSED; MAX_MAP_INPUT_COUNT],
            step_count: 1,
            steps: epi,
            output_step_index: 0,
            has_scalar_input: false,
        },
        held_step_index: None,
        has_second_input: false,
        has_aux_input: false,
        has_scalar_input: true,
        has_side_output: false,
        has_amax_output: true,
    };
    let batch = RowBatch { rows: 5, dim: 64 };
    let launch = match RowReduceLaunch::new(
        &hw,
        program,
        F32,
        batch,
        &settings,
        Lines::Widest,
        Lines::Widest,
    ) {
        Ok(launch) => launch,
        Err(err) if err.is_broken() => panic!("unexpected broken decline: {err}"),
        Err(err) => {
            TestOutcome::Validated(ValidationResult::Skipped(err.to_string())).enforce();
            return;
        }
    };

    let eps = 1e-6f32;
    let input = TestInput::builder(client.clone(), shape![1, batch.rows, batch.dim])
        .dtype(F32)
        .custom(vec![2.0f32; batch.rows * batch.dim])
        .generate_without_host_data();
    let out = TestInput::builder(client.clone(), shape![1, batch.rows, batch.dim])
        .dtype(F32)
        .zeros()
        .generate_without_host_data();
    let amax = TestInput::builder(client.clone(), shape![1])
        .dtype(F32)
        .zeros()
        .generate_without_host_data();
    // SAFETY: `amax` holds one 4-byte `f32` word initialized to zero.
    let amax_arg = unsafe { BufferArg::from_raw_parts(amax.handle.clone(), 1) };

    launch
        .launch(
            &client,
            input.binding().into_tensor_arg(),
            None,
            None,
            out.clone().binding().into_tensor_arg(),
            None,
            Some(amax_arg),
            Some(eps),
        )
        .expect("launch succeeds");

    let out_host = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    let mut expected_max = 0.0f32;
    for row in 0..batch.rows {
        for col in 0..batch.dim {
            let v = out_host.get_f32(&[0, row, col]);
            expected_max = expected_max.max(v.abs());
        }
    }
    let got = HostData::from_tensor_handle(&client, amax, HostDataType::F32).get_f32(&[0]);
    assert!(
        expected_max < 1.0,
        "in-bounds rsqrt(4.0 + 1e-6) should be ~0.5, got {expected_max}"
    );
    assert_eq!(got.to_bits(), expected_max.to_bits());
}
