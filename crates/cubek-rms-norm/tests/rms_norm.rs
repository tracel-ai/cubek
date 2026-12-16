//! End-to-end GPU tests for compositional `cubek-rms-norm`:
//! - All 9 awkward shapes (including 8192-wide rows, prime widths, and per-row weights) in `f32` and `f16`
//! - Fused `AddRmsNorm` returning both updated residual and normalized output

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{CompositionReference, HostTensor, Strategy};
use cubek_rms_norm::{AddRmsNormTensors, D, R, RmsNorm, RmsNormProblem, WeightRows};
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

fn round_for_elem(v: f32, elem: ElemType) -> f64 {
    match elem {
        F16 => f64::from(f16::from_f32(v).to_f32()),
        _ => f64::from(v),
    }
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
        for (row_count, dim_count, weight_mode) in awkward {
            let problem = RmsNormProblem {
                row_count,
                dim_count,
                eps: EPSILON,
                elem,
                weight: weight_mode,
            };
            let x_raw: Vec<f32> = (0..row_count * dim_count).map(|i| wobble(i, 1)).collect();
            let w_rows = match weight_mode {
                WeightRows::Shared => 1,
                WeightRows::PerRow => row_count,
            };
            let w_raw: Vec<f32> = (0..w_rows * dim_count)
                .map(|i| wobble(i, 2) * 0.5)
                .collect();

            let x = upload(&client, &[row_count, dim_count], &x_raw, elem);
            let w = match weight_mode {
                WeightRows::Shared => upload(&client, &[dim_count], &w_raw, elem),
                WeightRows::PerRow => upload(&client, &[row_count, dim_count], &w_raw, elem),
            };

            let out_handle = match rms.execute(&client, x, w, EPSILON) {
                Ok(handle) => handle,
                Err(broken @ Decline::Broken { .. }) => {
                    panic!("RMSNorm broken at ({row_count}, {dim_count}) {elem:?}: {broken}")
                }
                Err(_) => continue,
            };
            let actual = download_as_f32(&client, &out_handle);

            let comp = problem.composition().expect("valid composition");
            let x_host = HostTensor::from_data(
                vec![R, D],
                vec![row_count, dim_count],
                x_raw.iter().map(|&v| round_for_elem(v, elem)).collect(),
            );
            let w_host = match weight_mode {
                WeightRows::Shared => HostTensor::from_data(
                    vec![D],
                    vec![dim_count],
                    w_raw.iter().map(|&v| round_for_elem(v, elem)).collect(),
                ),
                WeightRows::PerRow => HostTensor::from_data(
                    vec![R, D],
                    vec![row_count, dim_count],
                    w_raw.iter().map(|&v| round_for_elem(v, elem)).collect(),
                ),
            };
            let scalars: Vec<f64> = problem.scalars().iter().map(|&s| f64::from(s)).collect();
            let ref_outs =
                CompositionReference::eval(&comp, &[x_host, w_host], &scalars).expect("reference");
            assert_close(
                &actual,
                &ref_outs[0].data,
                tol,
                tol,
                &format!("rms_norm_{row_count}x{dim_count}_{weight_mode:?}_{elem:?}"),
            );
        }
    }
}

#[test]
fn fused_add_rms_norm_matches_reference() {
    let client = cubecl::test_device().client();
    let (row_count, dim_count) = (13usize, 111usize);
    let problem = RmsNormProblem {
        row_count,
        dim_count,
        eps: EPSILON,
        elem: F32,
        weight: WeightRows::Shared,
    };

    let res_raw: Vec<f32> = (0..row_count * dim_count).map(|i| wobble(i, 3)).collect();
    let x_raw: Vec<f32> = (0..row_count * dim_count).map(|i| wobble(i, 4)).collect();
    let w_raw: Vec<f32> = (0..dim_count).map(|i| wobble(i, 5) * 0.5).collect();

    let comp = problem.add_rms_norm_composition().expect("valid");
    let scalars: Vec<f64> = problem.scalars().iter().map(|&s| f64::from(s)).collect();
    let ref_outs = CompositionReference::eval(
        &comp,
        &[
            HostTensor::from_data(
                vec![R, D],
                vec![row_count, dim_count],
                res_raw.iter().map(|&v| f64::from(v)).collect(),
            ),
            HostTensor::from_data(
                vec![R, D],
                vec![row_count, dim_count],
                x_raw.iter().map(|&v| f64::from(v)).collect(),
            ),
            HostTensor::from_data(
                vec![D],
                vec![dim_count],
                w_raw.iter().map(|&v| f64::from(v)).collect(),
            ),
        ],
        &scalars,
    )
    .expect("reference eval succeeds");

    let res = upload(&client, &[row_count, dim_count], &res_raw, F32);
    let x = upload(&client, &[row_count, dim_count], &x_raw, F32);
    let w = upload(&client, &[dim_count], &w_raw, F32);
    let (sum_h, sum_p) = PlainTensor::empty_contiguous(&client, vec![row_count, dim_count].into(), F32);
    let (norm_h, norm_p) =
        PlainTensor::empty_contiguous(&client, vec![row_count, dim_count].into(), F32);

    match RmsNorm::default().execute_add_rms_norm(
        &client,
        AddRmsNormTensors {
            residual: res,
            x,
            weight: w,
            sum_out: sum_p,
            norm_out: norm_p,
        },
        EPSILON,
    ) {
        Ok(()) => {}
        Err(broken @ Decline::Broken { .. }) => panic!("Add+RMSNorm broken: {broken}"),
        Err(_) => return,
    }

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
