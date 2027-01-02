//! End-to-end reference tests for generalized `cubek-compose` `RowReduce` compositions:
//! 2-input prologue with held intermediate, optional live side output (`aux_out`), optional
//! auxiliary weight, optional global finite `amax` (`ClosedReduction`), non-power-of-two shapes,
//! `d = 5120` unrolled rows, non-finite + overhanging-row `amax` guarding, and encoded
//! `RowStore::Scaled` with live plain `side_out`.

use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::*;
use cubecl::quant::scheme::{
    BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, StoredTileOperand};
use cubecl::tile::{Dimension, Monoid};
use cubecl::zspace::shape;
use cubek_compose::problem::MapOp;
use cubek_compose::settings::{
    CubeCompositionSettings, CubeRowReduceMode, PlaneCompositionSettings, ScopeSettings,
};
use cubek_compose::{
    Composable, CompositionRecorder, KernelOperandsLaunch, LaunchOperands, PreparedLaunch,
    RawOutputsLaunch,
};
use cubek_microkernel::row_reduce::{B, D, R};
use cubek_microkernel::row_store::EncodedDestination;
use cubek_std::Hardware;
use cubek_std::algebra::Algebra;
use cubek_std::operand::OperandBindingSpec;
use cubek_test_utils::{HostData, HostDataType, TestInput, TestOutcome, ValidationResult};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
const U32: ElemType = ElemType::UInt(UIntKind::U32);
const EPSILON: f32 = 1e-5;

const ROW_DIM: Dimension = Dimension(0);
const COL_DIM: Dimension = Dimension(1);

struct AddRmsNormProblem {
    rows: usize,
    dim: usize,
    element: ElemType,
    with_weight: bool,
    with_side_out: bool,
    with_amax: bool,
    out_scheme: QuantScheme,
}

impl Composable for AddRmsNormProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(ROW_DIM, self.rows), (COL_DIM, self.dim)]);
        let x = recorder.input(&[ROW_DIM, COL_DIM]);
        let residual = recorder.input(&[ROW_DIM, COL_DIM]);
        let weight = self.with_weight.then(|| recorder.input(&[COL_DIM]));
        let eps = recorder.scalar();
        let added = recorder.map(MapOp::Add, &[x, residual]);
        let sq = recorder.map(MapOp::Mul, &[added, added]);
        let sum = recorder.reduce(sq, Algebra::Monoid(Monoid::Sum), &[COL_DIM]);
        let mean = recorder.map(MapOp::DivExtent { dim: COL_DIM }, &[sum]);
        let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = recorder.map(MapOp::Mul, &[added, rsqrt]);
        let out = match weight {
            Some(w) => recorder.map(MapOp::Mul, &[norm, w]),
            None => norm,
        };
        let amax = self
            .with_amax
            .then(|| recorder.reduce(out, Algebra::MaxAbs, &[ROW_DIM, COL_DIM]));
        for id in self
            .with_side_out
            .then_some(added)
            .into_iter()
            .chain(core::iter::once(out))
            .chain(amax)
        {
            recorder.output(id);
        }
        recorder.dynamic(&[ROW_DIM]);

        let out_elem = match self.out_scheme.store == QuantStore::Native {
            true if self.out_scheme.value == QuantValue::E4M3 => E4M3,
            true => self.element,
            false => U32,
        };
        for binding in [
            OperandBindingSpec::plain(x, self.element),
            OperandBindingSpec::plain(residual, self.element),
            OperandBindingSpec::stored(out, out_elem, self.out_scheme),
        ]
        .into_iter()
        .chain(weight.map(|w| OperandBindingSpec::plain(w, self.element)))
        .chain(
            self.with_side_out
                .then(|| OperandBindingSpec::plain(added, self.element)),
        )
        .chain(amax.map(|a| OperandBindingSpec::plain(a, U32)))
        {
            recorder.bind(binding);
        }
    }
}

fn prepare_or_skip<P: Composable>(
    hw: &Hardware,
    problem: &P,
    settings: &ScopeSettings,
) -> Option<PreparedLaunch> {
    match PreparedLaunch::prepare_composable(hw, problem, settings) {
        Ok(prepared) => Some(prepared),
        Err(err) if err.is_broken() => panic!("unexpected broken decline: {err}"),
        Err(err) => {
            TestOutcome::Validated(ValidationResult::Skipped(err.to_string())).enforce();
            None
        }
    }
}

fn plain_scheme(element: ElemType) -> QuantScheme {
    let value = match element {
        F16 => QuantValue::F16,
        _ => QuantValue::F32,
    };
    QuantScheme::new(value, QuantStore::Native)
}

fn round_elem(value: f32, element: ElemType) -> f32 {
    match element {
        F16 => half::f16::from_f32(value).to_f32(),
        _ => value,
    }
}

fn all_row_reduce_settings() -> [ScopeSettings; 4] {
    [
        ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: 4,
            ..PlaneCompositionSettings::DEFAULT
        }),
        ScopeSettings::Cube(CubeCompositionSettings {
            row_reduce: CubeRowReduceMode::Plane,
            ..CubeCompositionSettings::DEFAULT
        }),
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: 1,
            row_reduce: CubeRowReduceMode::Groups,
            ..CubeCompositionSettings::DEFAULT
        }),
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: 4,
            row_reduce: CubeRowReduceMode::Groups,
            ..CubeCompositionSettings::DEFAULT
        }),
    ]
}

#[allow(clippy::too_many_arguments)]
fn run_plain_add_rms_norm_case(
    rows: usize,
    dim: usize,
    element: ElemType,
    with_weight: bool,
    with_side_out: bool,
    with_amax: bool,
    x_data: &[f32],
    r_data: &[f32],
    settings: &ScopeSettings,
) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let problem = AddRmsNormProblem {
        rows,
        dim,
        element,
        with_weight,
        with_side_out,
        with_amax,
        out_scheme: plain_scheme(element),
    };
    let Some(prepared) = prepare_or_skip(&hw, &problem, settings) else {
        return;
    };
    let launcher = prepared.launcher(&client).expect("launcher builds");
    let width = prepared.width();

    let make = |values: Vec<f32>, shape| {
        TestInput::builder(client.clone(), shape)
            .dtype(element)
            .custom(values)
            .generate_without_host_data()
    };
    let x = make(x_data.to_vec(), shape![1, rows, dim]);
    let residual = make(r_data.to_vec(), shape![1, rows, dim]);
    let w_data: Vec<f32> = (0..dim)
        .map(|i| ((i * 11) % 17) as f32 / 8.0 + 0.25)
        .collect();
    let weight = with_weight.then(|| make(w_data.clone(), shape![dim]));
    let out = make(vec![0.0; rows * dim], shape![1, rows, dim]);
    let side_out = with_side_out.then(|| make(vec![-5.0; rows * dim], shape![1, rows, dim]));
    let amax = with_amax.then(|| {
        TestInput::builder(client.clone(), shape![1])
            .dtype(F32)
            .zeros()
            .generate_without_host_data()
    });

    let x_bound = launcher
        .arg(x.binding(), element)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind x");
    let r_bound = launcher
        .arg(residual.binding(), element)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind residual");
    let out_bound = launcher
        .arg(out.clone().binding(), element)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind out");
    let side_bound = side_out.as_ref().map(|t| {
        launcher
            .arg(t.clone().binding(), element)
            .dimensions(&[B, R, D])
            .vectorize(width)
            .build()
            .expect("bind side_out")
            .arg()
    });

    let kernel_operands = build_add_rms_norm_operands(
        &launcher,
        element,
        width,
        x_bound.arg(),
        r_bound.arg(),
        weight.as_ref(),
    );
    let raw_outputs = amax.as_ref().map(|t| {
        // SAFETY: `amax` holds one 4-byte `f32` word initialized to zero.
        let buf = unsafe { BufferArg::from_raw_parts(t.handle.clone(), 1) };
        RawOutputsLaunch::atomic_u32(buf)
    });

    prepared
        .execute_raw::<Buffered, StoredTileOperand>(
            &client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands: kernel_operands,
                elements: [F32, element, element, element],
                output_width_count: width,
            },
            None,
            (out_bound, Write::Replace),
            side_bound,
            raw_outputs,
            None,
        )
        .expect("execute succeeds");

    let out_host = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    let side_host = side_out.map(|t| HostData::from_tensor_handle(&client, t, HostDataType::F32));
    let expected_amax = verify_plain_rows(
        rows,
        dim,
        element,
        with_weight.then_some(w_data.as_slice()),
        x_data,
        r_data,
        &out_host,
        side_host.as_ref(),
    );

    if let Some(amax_tensor) = amax {
        let got_amax =
            HostData::from_tensor_handle(&client, amax_tensor, HostDataType::F32).get_f32(&[0]);
        assert_eq!(
            got_amax.to_bits(),
            expected_amax.to_bits(),
            "amax mismatch: got {got_amax}, expected {expected_amax}"
        );
    }
}

fn build_add_rms_norm_operands(
    launcher: &cubecl::tile::Launcher,
    element: ElemType,
    width: usize,
    x_arg: cubecl::tile::TileTensorLaunch,
    r_arg: cubecl::tile::TileTensorLaunch,
    weight: Option<&cubecl::std::tensor::TensorHandle>,
) -> KernelOperandsLaunch {
    let Some(w) = weight else {
        return KernelOperandsLaunch::two_inputs_with_f32_scalar(x_arg, r_arg, EPSILON);
    };
    let w_bound = launcher
        .arg(w.clone().binding(), element)
        .dimensions(&[D])
        .vectorize(width)
        .build()
        .expect("bind weight");
    KernelOperandsLaunch::three_inputs_with_f32_scalar(x_arg, r_arg, w_bound.arg(), EPSILON)
}

#[allow(clippy::too_many_arguments)]
fn verify_plain_rows(
    rows: usize,
    dim: usize,
    element: ElemType,
    weight: Option<&[f32]>,
    x_data: &[f32],
    r_data: &[f32],
    out_host: &HostData,
    side_host: Option<&HostData>,
) -> f32 {
    let tol = match element {
        F32 => 1e-4,
        _ => 6e-3,
    };
    let mut expected_amax = 0.0f32;
    for row in 0..rows {
        let held_row =
            compute_and_check_held_row(row, dim, element, tol, x_data, r_data, side_host);
        let mean = held_row.iter().map(|&v| f64::from(v * v)).sum::<f64>() / dim as f64;
        let factor = (1.0 / (mean + f64::from(EPSILON)).sqrt()) as f32;
        for (col, &held_val) in held_row.iter().enumerate() {
            let got = out_host.get_f32(&[0, row, col]);
            expected_amax = match got.is_finite() {
                true => expected_amax.max(got.abs()),
                false => expected_amax,
            };
            let expected = match weight {
                Some(w) => round_elem(held_val * factor * w[col], element),
                None => round_elem(held_val * factor, element),
            };
            assert_finite_close("out", row, col, got, expected, tol);
        }
    }
    expected_amax
}

fn compute_and_check_held_row(
    row: usize,
    dim: usize,
    element: ElemType,
    tol: f32,
    x_data: &[f32],
    r_data: &[f32],
    side_host: Option<&HostData>,
) -> Vec<f32> {
    let mut held_row = Vec::with_capacity(dim);
    for col in 0..dim {
        let idx = row * dim + col;
        let sum_val = round_elem(
            round_elem(x_data[idx], element) + round_elem(r_data[idx], element),
            element,
        );
        held_row.push(sum_val);
        if let Some(side) = side_host {
            assert_finite_close(
                "side_out",
                row,
                col,
                side.get_f32(&[0, row, col]),
                sum_val,
                tol,
            );
        }
    }
    held_row
}

fn assert_finite_close(label: &str, row: usize, col: usize, got: f32, expected: f32, tol: f32) {
    if expected.is_finite() {
        assert!(
            (got - expected).abs() <= tol,
            "{label} mismatch at ({row}, {col}): got {got}, expected {expected}"
        );
    }
}

fn synthetic_inputs(rows: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) / 8.0)
        .collect();
    let r: Vec<f32> = (0..rows * dim)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) / 8.0)
        .collect();
    (x, r)
}

#[test]
fn add_rms_norm_non_power_of_two_shapes_scaled_unscaled_side_out_and_amax() {
    let (x_111, r_111) = synthetic_inputs(5, 111);
    let (x_320, r_320) = synthetic_inputs(3, 320);

    for settings in all_row_reduce_settings() {
        for (with_weight, with_side_out, with_amax) in [
            (true, true, true),
            (false, true, true),
            (true, false, true),
            (false, true, false),
        ] {
            run_plain_add_rms_norm_case(
                5,
                111,
                F32,
                with_weight,
                with_side_out,
                with_amax,
                &x_111,
                &r_111,
                &settings,
            );
            run_plain_add_rms_norm_case(
                3,
                320,
                F16,
                with_weight,
                with_side_out,
                with_amax,
                &x_320,
                &r_320,
                &settings,
            );
        }
    }
}

#[test]
fn add_rms_norm_5120_dim_f16_runs_unrolled_with_side_out_and_amax() {
    let (x, r) = synthetic_inputs(1, 5120);
    for settings in all_row_reduce_settings() {
        run_plain_add_rms_norm_case(1, 5120, F16, true, true, true, &x, &r, &settings);
    }
}

#[test]
fn add_rms_norm_amax_ignores_nan_and_infinities_with_overhanging_rows() {
    let (mut x, r) = synthetic_inputs(5, 96);
    x[0] = f32::INFINITY;
    x[1] = f32::NEG_INFINITY;
    x[2] = f32::NAN;

    for settings in all_row_reduce_settings() {
        run_plain_add_rms_norm_case(5, 96, F32, true, true, true, &x, &r, &settings);
    }
}

#[test]
fn overhanging_row_nonzero_on_zero_epilogue_does_not_pollute_amax() {
    struct RsqrtBroadcastProblem {
        rows: usize,
        dim: usize,
    }
    impl Composable for RsqrtBroadcastProblem {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[(ROW_DIM, self.rows), (COL_DIM, self.dim)]);
            let x = recorder.input(&[ROW_DIM, COL_DIM]);
            let eps = recorder.scalar();
            let sq = recorder.map(MapOp::Mul, &[x, x]);
            let sum = recorder.reduce(sq, Algebra::Monoid(Monoid::Sum), &[COL_DIM]);
            let mean = recorder.map(MapOp::DivExtent { dim: COL_DIM }, &[sum]);
            let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
            let zero_x = recorder.map(MapOp::Sub, &[x, x]);
            let out = recorder.map(MapOp::Add, &[zero_x, rsqrt]);
            let amax = recorder.reduce(out, Algebra::MaxAbs, &[ROW_DIM, COL_DIM]);
            recorder.output(out).output(amax).dynamic(&[ROW_DIM]);
            recorder.bind(OperandBindingSpec::plain(x, F32));
            recorder.bind(OperandBindingSpec::plain(out, F32));
            recorder.bind(OperandBindingSpec::plain(amax, U32));
        }
    }

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let rows = 5;
    let dim = 64;
    let eps = 1e-6f32;
    let problem = RsqrtBroadcastProblem { rows, dim };

    for settings in [
        ScopeSettings::Plane(PlaneCompositionSettings {
            planes_per_cube_count: 4,
            ..PlaneCompositionSettings::DEFAULT
        }),
        ScopeSettings::Cube(CubeCompositionSettings {
            planes_per_cube_count: 4,
            row_reduce: CubeRowReduceMode::Groups,
            ..CubeCompositionSettings::DEFAULT
        }),
    ] {
        let Some(prepared) = prepare_or_skip(&hw, &problem, &settings) else {
            continue;
        };
        let launcher = prepared.launcher(&client).expect("launcher builds");
        let width = prepared.width();

        let x = TestInput::builder(client.clone(), shape![1, rows, dim])
            .dtype(F32)
            .custom(vec![2.0f32; rows * dim])
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![1, rows, dim])
            .dtype(F32)
            .zeros()
            .generate_without_host_data();
        let amax = TestInput::builder(client.clone(), shape![1])
            .dtype(F32)
            .zeros()
            .generate_without_host_data();

        let x_bound = launcher
            .arg(x.binding(), F32)
            .dimensions(&[B, R, D])
            .vectorize(width)
            .build()
            .expect("bind x");
        let out_bound = launcher
            .arg(out.clone().binding(), F32)
            .dimensions(&[B, R, D])
            .vectorize(width)
            .build()
            .expect("bind out");
        // SAFETY: `amax` holds one 4-byte `f32` word initialized to zero.
        let amax_buf = unsafe { BufferArg::from_raw_parts(amax.handle.clone(), 1) };

        prepared
            .execute_raw::<Buffered, StoredTileOperand>(
                &client,
                LaunchOperands {
                    partitioning: launcher.partitioning_arg(),
                    operands: KernelOperandsLaunch::one_input_with_f32_scalar(x_bound.arg(), eps),
                    elements: [F32, F32, F32, F32],
                    output_width_count: width,
                },
                None,
                (out_bound, Write::Replace),
                None,
                Some(RawOutputsLaunch::atomic_u32(amax_buf)),
                None,
            )
            .expect("execute succeeds");

        let out_host = HostData::from_tensor_handle(&client, out, HostDataType::F32);
        let mut expected_max = 0.0f32;
        for row in 0..rows {
            for col in 0..dim {
                expected_max = expected_max.max(out_host.get_f32(&[0, row, col]).abs());
            }
        }
        let got_amax = HostData::from_tensor_handle(&client, amax, HostDataType::F32).get_f32(&[0]);
        assert!(
            expected_max < 1.0,
            "in-bounds rsqrt(4.0 + 1e-6) should be ~0.5, got {expected_max}"
        );
        assert_eq!(got_amax.to_bits(), expected_max.to_bits());
    }
}

#[test]
fn encoded_scaled_row_store_writes_plain_side_output_alongside_fp8_rows() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    if !hw
        .properties
        .features
        .type_usage(E4M3)
        .contains(TypeUsage::Conversion)
    {
        TestOutcome::Validated(ValidationResult::Skipped(
            "the test device lacks E4M3 float conversion".to_string(),
        ))
        .enforce();
        return;
    }

    let rows = 5;
    let dim = 128;
    let (x_data, r_data) = synthetic_inputs(rows, dim);
    let w_data: Vec<f32> = (0..dim)
        .map(|i| ((i * 11) % 17) as f32 / 8.0 + 0.25)
        .collect();
    let fp8_per_row = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
        .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
    let problem = AddRmsNormProblem {
        rows,
        dim,
        element: F16,
        with_weight: true,
        with_side_out: true,
        with_amax: false,
        out_scheme: fp8_per_row,
    };
    let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
    let Some(prepared) = prepare_or_skip(&hw, &problem, &settings) else {
        return;
    };
    let launcher = prepared.launcher(&client).expect("launcher builds");
    let width = prepared.width();

    let make_f16 = |values: Vec<f32>, shape| {
        TestInput::builder(client.clone(), shape)
            .dtype(F16)
            .custom(values)
            .generate_without_host_data()
    };
    let x = make_f16(x_data.clone(), shape![1, rows, dim]);
    let residual = make_f16(r_data.clone(), shape![1, rows, dim]);
    let weight = make_f16(w_data.clone(), shape![dim]);
    let side_out = make_f16(vec![-5.0; rows * dim], shape![1, rows, dim]);
    let out_values = TestInput::builder(client.clone(), shape![1, rows, dim])
        .dtype(E4M3)
        .zeros()
        .generate_without_host_data();
    let out_scales = TestInput::builder(client.clone(), shape![rows])
        .dtype(F32)
        .zeros()
        .generate_without_host_data();

    let x_bound = launcher
        .arg(x.binding(), F16)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind x");
    let r_bound = launcher
        .arg(residual.binding(), F16)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind residual");
    let w_bound = launcher
        .arg(weight.binding(), F16)
        .dimensions(&[D])
        .vectorize(width)
        .build()
        .expect("bind weight");
    let side_bound = launcher
        .arg(side_out.clone().binding(), F16)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind side_out");
    let out_vals_bound = launcher
        .arg(out_values.clone().binding(), E4M3)
        .dimensions(&[B, R, D])
        .vectorize(width)
        .build()
        .expect("bind fp8 values");
    let out_scales_bound = launcher
        .arg(out_scales.clone().binding(), F32)
        .dimensions(&[R])
        .build()
        .expect("bind fp8 scales");
    let out_launch = out_vals_bound.arg().scales(out_scales_bound.arg());

    prepared
        .execute_with_input::<EncodedDestination, StoredTileOperand>(
            &client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::three_inputs_with_f32_scalar(
                    x_bound.arg(),
                    r_bound.arg(),
                    w_bound.arg(),
                    EPSILON,
                ),
                elements: [F32, F16, F16, E4M3],
                output_width_count: width,
            },
            None,
            out_launch,
            Some(side_bound.arg()),
            None,
        )
        .expect("encoded execute succeeds");

    let side_host = HostData::from_tensor_handle(&client, side_out, HostDataType::F32);
    let scales_host = HostData::from_tensor_handle(&client, out_scales, HostDataType::F32);
    for row in 0..rows {
        let mut expected_row_max = 0.0f32;
        let mut held_row = Vec::with_capacity(dim);
        for col in 0..dim {
            let idx = row * dim + col;
            let sum_val = round_elem(
                round_elem(x_data[idx], F16) + round_elem(r_data[idx], F16),
                F16,
            );
            held_row.push(sum_val);
            let got_side = side_host.get_f32(&[0, row, col]);
            assert!(
                (got_side - sum_val).abs() <= 1e-3,
                "side_out mismatch at ({row}, {col}): got {got_side}, expected {sum_val}"
            );
        }
        let mean = held_row.iter().map(|&v| f64::from(v * v)).sum::<f64>() / dim as f64;
        let factor = (1.0 / (mean + f64::from(EPSILON)).sqrt()) as f32;
        for (col, &held_val) in held_row.iter().enumerate() {
            expected_row_max = expected_row_max.max((held_val * factor * w_data[col]).abs());
        }
        let scale = scales_host.get_f32(&[row]);
        assert!(scale > 0.0 && scale.is_finite());
        let expected_scale = expected_row_max / 448.0;
        assert!(
            (scale - expected_scale).abs() <= 0.02 * expected_scale.max(1e-3),
            "fp8 row scale mismatch at row {row}: got {scale}, expected {expected_scale}"
        );
    }
}
