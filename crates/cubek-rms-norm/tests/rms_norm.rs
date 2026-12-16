//! End-to-end GPU tests for compositional `cubek-rms-norm`:
//! - All 9 awkward shapes (including 8192-wide rows, prime widths, and per-row weights) in `f32` and `f16`
//! - Fused `AddRmsNorm` returning both updated residual and normalized output
//! - Validation declines

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{CompositionReference, HostTensor, Strategy};
use cubek_rms_norm::{
    AddRmsNormTensors, D, R, RMS_NORM_NON_FLOAT, RMS_NORM_SHAPE_MISMATCH, RmsNorm, RmsNormProblem,
    WeightRows,
};
use cubek_std::tensor::PlainTensor;
use half::f16;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);
const EPSILON: f32 = 1e-6;

fn wobble(i: usize, salt: u64) -> f32 {
    let x = (((i as u64).wrapping_mul(2654435761).wrapping_add(salt) >> 16) & 0xffff) as f32
        / 65536.0;
    (x - 0.5) * 3.0
}

fn upload(client: &Client, shape: &[usize], data: &[f32], elem: ElemType) -> PlainTensor {
    let bytes: Vec<u8> = match elem {
        F32 => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        F16 => data
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect(),
        _ => unreachable!(),
    };
    let handle = client.create_from_slice(&bytes);
    let strides = row_major_contiguous_strides(shape);
    let meta = Metadata::new(shape.to_vec(), strides);
    PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
        handle, meta, elem,
    ))
}

fn download_as_f32(client: &Client, handle: &cubecl::std::tensor::TensorHandle) -> Vec<f32> {
    let bytes = client
        .read_one(handle.handle.clone())
        .expect("GPU read_one succeeds");
    match handle.dtype {
        F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn assert_close(actual: &[f32], expected: &[f64], atol: f64, rtol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (f64::from(a) - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label} mismatch at index {i}: actual={a}, expected={e}, diff={diff}, tol={tol}"
        );
    }
}

#[test]
fn rms_norm_matches_reference_on_all_awkward_shapes_in_f32_and_f16() {
    let client = cubecl::test_device().client();
    let rms = RmsNorm::new(Strategy::Heuristic);

    let awkward: [(usize, usize, WeightRows); 9] = [
        (1, 2560, WeightRows::Shared),
        (16, 128, WeightRows::Shared),
        (37, 1024, WeightRows::Shared),
        (300, 128, WeightRows::Shared),
        (3, 96, WeightRows::Shared),
        (2, 111, WeightRows::Shared),
        (1, 4100, WeightRows::Shared),
        (2, 8192, WeightRows::Shared),
        (6, 128, WeightRows::PerRow),
    ];

    for elem in [F32, F16] {
        let tol = if elem == F16 { 2e-2 } else { 1e-4 };
        for (rows, dim, weight_mode) in awkward {
            let x_raw: Vec<f32> = (0..rows * dim).map(|i| wobble(i, 1)).collect();
            let w_rows = match weight_mode {
                WeightRows::Shared => 1,
                WeightRows::PerRow => rows,
            };
            let w_raw: Vec<f32> = (0..w_rows * dim).map(|i| wobble(i, 2) * 0.5).collect();

            let x = upload(&client, &[rows, dim], &x_raw, elem);
            let w = match weight_mode {
                WeightRows::Shared => upload(&client, &[dim], &w_raw, elem),
                WeightRows::PerRow => upload(&client, &[rows, dim], &w_raw, elem),
            };

            let out_handle = rms
                .execute(&client, x, w, EPSILON)
                .unwrap_or_else(|e| panic!("RMSNorm failed at ({rows}, {dim}) {elem:?}: {e}"));
            let actual = download_as_f32(&client, &out_handle);

            let rounded = |v: f32| match elem {
                F16 => f64::from(f16::from_f32(v).to_f32()),
                _ => f64::from(v),
            };
            let mut expected = Vec::with_capacity(rows * dim);
            for row in 0..rows {
                let row_vals: Vec<f64> = x_raw[row * dim..(row + 1) * dim]
                    .iter()
                    .map(|&v| rounded(v))
                    .collect();
                let mean_sq = row_vals.iter().map(|&v| v * v).sum::<f64>() / (dim as f64);
                let scale = 1.0 / (mean_sq + f64::from(EPSILON)).sqrt();
                let w_row = match weight_mode {
                    WeightRows::Shared => 0,
                    WeightRows::PerRow => row,
                };
                for col in 0..dim {
                    expected.push(row_vals[col] * scale * rounded(w_raw[w_row * dim + col]));
                }
            }
            assert_close(
                &actual,
                &expected,
                tol,
                tol,
                &format!("rms_norm_{rows}x{dim}_{weight_mode:?}_{elem:?}"),
            );
        }
    }
}

#[test]
fn fused_add_rms_norm_matches_reference() {
    let client = cubecl::test_device().client();
    let (rows, dim) = (13usize, 111usize);
    let problem = RmsNormProblem {
        rows,
        dim,
        eps: EPSILON,
        elem: F32,
        weight: WeightRows::Shared,
    };

    let res_raw: Vec<f32> = (0..rows * dim).map(|i| wobble(i, 3)).collect();
    let x_raw: Vec<f32> = (0..rows * dim).map(|i| wobble(i, 4)).collect();
    let w_raw: Vec<f32> = (0..dim).map(|i| wobble(i, 5) * 0.5).collect();

    let comp = problem.add_rms_norm_composition();
    let ref_outs = CompositionReference::eval(
        &comp,
        &[
            HostTensor::new(vec![R, D], vec![rows, dim], res_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::new(vec![R, D], vec![rows, dim], x_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::new(vec![D], vec![dim], w_raw.iter().map(|&v| f64::from(v)).collect()),
        ],
        &[],
    )
    .expect("reference eval succeeds");

    let res = upload(&client, &[rows, dim], &res_raw, F32);
    let x = upload(&client, &[rows, dim], &x_raw, F32);
    let w = upload(&client, &[dim], &w_raw, F32);
    let (sum_h, sum_p) = PlainTensor::empty_contiguous(&client, vec![rows, dim].into(), F32);
    let (norm_h, norm_p) = PlainTensor::empty_contiguous(&client, vec![rows, dim].into(), F32);

    RmsNorm::default()
        .execute_add_rms_norm(
            &client,
            AddRmsNormTensors {
                residual: res,
                x,
                weight: w,
                sum_out: sum_p,
                norm_out: norm_p,
            },
            EPSILON,
        )
        .expect("Add+RMSNorm launch succeeds");

    assert_close(
        &download_as_f32(&client, &sum_h),
        &ref_outs[0].data,
        1e-4,
        1e-4,
        "add_rms_norm_sum",
    );
    assert_close(
        &download_as_f32(&client, &norm_h),
        &ref_outs[1].data,
        1e-4,
        1e-4,
        "add_rms_norm_out",
    );
}

#[test]
fn declines_invalid_inputs_cleanly() {
    let client = cubecl::test_device().client();
    let rms = RmsNorm::default();

    let x_int = PlainTensor::zeros(&client, &[2, 8], vec![8, 1], ElemType::Int(IntKind::I32));
    let w_int = PlainTensor::zeros(&client, &[8], vec![1], ElemType::Int(IntKind::I32));
    assert_eq!(
        rms.execute(&client, x_int, w_int, EPSILON).unwrap_err(),
        RMS_NORM_NON_FLOAT
    );

    let x = upload(&client, &[2, 8], &[0.0; 16], F32);
    let bad_w = upload(&client, &[7], &[0.0; 7], F32);
    assert_eq!(
        rms.execute(&client, x, bad_w, EPSILON).unwrap_err(),
        RMS_NORM_SHAPE_MISMATCH
    );
}
