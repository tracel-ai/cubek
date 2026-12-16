//! End-to-end GPU tests for compositional `cubek-swiglu`:
//! - All 9 awkward shapes (decode steps, prompts, prime widths, unroll-exceeding widths) in `f32` and `f16`
//! - Split-input SwiGLU
//! - Fused paired SwiGLU FFN (`Contract + Map`)
//! - Fused paired SwiGLU FFN + per-row `amax` (`Contract + Map + Reduce(MaxAbs)`)
//! - Full 3-projection SwiGLU FFN (testing both 1-launch fused and 2-launch cut plans)
//! - Domain validation declines

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{
    ComposedOp, CompositionReference, GraphInputs, HostTensor, Strategy,
};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;
use cubek_swiglu::{
    K, M, N, O, S, SWIGLU_NON_FLOAT, SWIGLU_ODD_WIDTH, Swiglu, SwigluFfn, SwigluFfnProblem,
};
use half::f16;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);

fn wobble(i: usize) -> f32 {
    let x = (((i as u64).wrapping_mul(2654435761) >> 16) & 0xffff) as f32 / 65536.0;
    (x - 0.5) * 4.0
}

fn upload_f32(client: &Client, shape: &[usize], data: &[f32]) -> PlainTensor {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let handle = client.create_from_slice(&bytes);
    let strides = row_major_contiguous_strides(shape);
    let meta = Metadata::new(shape.to_vec(), strides);
    PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
        handle, meta, F32,
    ))
}

fn upload_f16(client: &Client, shape: &[usize], data: &[f32]) -> PlainTensor {
    let bytes: Vec<u8> = data
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let handle = client.create_from_slice(&bytes);
    let strides = row_major_contiguous_strides(shape);
    let meta = Metadata::new(shape.to_vec(), strides);
    PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
        handle, meta, F16,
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
fn paired_swiglu_matches_reference_on_all_awkward_shapes_in_f32_and_f16() {
    let client = cubecl::test_device().client();
    let swiglu = Swiglu::new(Strategy::Heuristic);

    let awkward: [(usize, usize); 9] = [
        (1, 8192),
        (1, 9728),
        (4, 2816),
        (37, 1024),
        (3, 96),
        (2, 111),
        (2, 1028),
        (2, 2 * 1031),
        (2, 5003),
    ];

    for elem in [F32, F16] {
        let tol = if elem == F16 { 1e-2 } else { 1e-4 };
        for (rows, dim) in awkward {
            let raw: Vec<f32> = (0..rows * 2 * dim).map(wobble).collect();
            let input = match elem {
                F32 => upload_f32(&client, &[rows, 2 * dim], &raw),
                F16 => upload_f16(&client, &[rows, 2 * dim], &raw),
                _ => unreachable!(),
            };
            let out_handle = swiglu
                .execute(&client, input)
                .unwrap_or_else(|e| panic!("SwiGLU failed at ({rows}, {dim}) {elem:?}: {e}"));
            let actual = download_as_f32(&client, &out_handle);

            let mut expected = Vec::with_capacity(rows * dim);
            for r in 0..rows {
                for d in 0..dim {
                    let g_raw = raw[r * 2 * dim + d];
                    let u_raw = raw[r * 2 * dim + dim + d];
                    let (g, u) = if elem == F16 {
                        (
                            f64::from(f16::from_f32(g_raw).to_f32()),
                            f64::from(f16::from_f32(u_raw).to_f32()),
                        )
                    } else {
                        (f64::from(g_raw), f64::from(u_raw))
                    };
                    expected.push((g / (1.0 + (-g).exp())) * u);
                }
            }
            assert_close(
                &actual,
                &expected,
                tol,
                tol,
                &format!("paired_swiglu_{rows}x{dim}_{elem:?}"),
            );
        }
    }
}

#[test]
fn split_swiglu_matches_reference() {
    let client = cubecl::test_device().client();
    let (rows, dim) = (13usize, 37usize);
    let gate_data: Vec<f32> = (0..rows * dim).map(wobble).collect();
    let up_data: Vec<f32> = (0..rows * dim).map(|i| wobble(i + 997)).collect();

    let gate = upload_f32(&client, &[rows, dim], &gate_data);
    let up = upload_f32(&client, &[rows, dim], &up_data);
    let (out_handle, out_plain) = PlainTensor::empty_contiguous(&client, vec![rows, dim].into(), F32);

    Swiglu::default()
        .execute_split_into(&client, gate, up, out_plain)
        .expect("split SwiGLU succeeds");

    let actual = download_as_f32(&client, &out_handle);
    let expected: Vec<f64> = gate_data
        .iter()
        .zip(&up_data)
        .map(|(&g, &u)| {
            let g = f64::from(g);
            (g / (1.0 + (-g).exp())) * f64::from(u)
        })
        .collect();
    assert_close(&actual, &expected, 1e-4, 1e-4, "split_swiglu");
}

#[test]
fn fused_paired_ffn_with_row_amax_matches_reference() {
    let client = cubecl::test_device().client();
    let (m, k, hidden) = (11usize, 17usize, 13usize);
    let problem = SwigluFfnProblem {
        rows: m,
        k,
        hidden,
        out_dim: None,
        elem: F32,
    };

    let x_data: Vec<f32> = (0..m * k).map(|i| wobble(i) * 0.25).collect();
    let w_data: Vec<f32> = (0..k * 2 * hidden).map(|i| wobble(i + 503) * 0.25).collect();

    let comp = problem.paired_with_row_amax_composition();
    let ref_outs = CompositionReference::eval(
        &comp,
        &[
            HostTensor::from_data(
                vec![M, K],
                vec![m, k],
                x_data.iter().map(|&v| f64::from(v)).collect(),
            ),
            HostTensor::from_data(
                vec![K, S, N],
                vec![k, 2, hidden],
                w_data.iter().map(|&v| f64::from(v)).collect(),
            ),
        ],
        &[],
    )
    .expect("reference eval succeeds");

    let x = upload_f32(&client, &[m, k], &x_data);
    let w = upload_f32(&client, &[k, 2, hidden], &w_data);
    let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![m, hidden].into(), F32);
    let (amax_h, amax_p) = PlainTensor::empty_contiguous(&client, vec![m].into(), F32);

    SwigluFfn::default()
        .execute_paired_with_row_amax(&client, x, w, out_p, amax_p)
        .expect("fused paired SwiGLU FFN + amax succeeds");

    assert_close(
        &download_as_f32(&client, &out_h),
        &ref_outs[0].data,
        1e-3,
        1e-3,
        "ffn_paired_out",
    );
    assert_close(
        &download_as_f32(&client, &amax_h),
        &ref_outs[1].data,
        1e-3,
        1e-3,
        "ffn_paired_row_amax",
    );
}

#[test]
fn full_three_projection_swiglu_ffn_matches_reference_for_both_1_launch_and_2_launch_cuts() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (m, k, hidden, out_dim) = (7usize, 11usize, 13usize, 9usize);
    let problem = SwigluFfnProblem {
        rows: m,
        k,
        hidden,
        out_dim: Some(out_dim),
        elem: F32,
    };

    let x_data: Vec<f32> = (0..m * k).map(|i| wobble(i) * 0.25).collect();
    let wg_data: Vec<f32> = (0..k * hidden).map(|i| wobble(i + 101) * 0.25).collect();
    let wu_data: Vec<f32> = (0..k * hidden).map(|i| wobble(i + 211) * 0.25).collect();
    let wd_data: Vec<f32> = (0..hidden * out_dim).map(|i| wobble(i + 307) * 0.25).collect();

    let comp = problem.full_ffn_composition();
    let ref_outs = CompositionReference::eval(
        &comp,
        &[
            HostTensor::from_data(vec![M, K], vec![m, k], x_data.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![K, N], vec![k, hidden], wg_data.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![K, N], vec![k, hidden], wu_data.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![N, O], vec![hidden, out_dim], wd_data.iter().map(|&v| f64::from(v)).collect()),
        ],
        &[],
    )
    .expect("reference eval succeeds");

    let op = ComposedOp::<()>::new(comp).expect("valid full FFN composition");
    let formats = cubek_compose::ProblemFormats::uniform(4, 1, F32);
    let candidates = op
        .candidates(&hw, &formats, &Strategy::Heuristic)
        .expect("candidates prepared");

    let x = upload_f32(&client, &[m, k], &x_data);
    let wg = upload_f32(&client, &[k, hidden], &wg_data);
    let wu = upload_f32(&client, &[k, hidden], &wu_data);
    let wd = upload_f32(&client, &[hidden, out_dim], &wd_data);

    // Verify a 1-launch fused candidate AND a 2-launch Workspace-cut candidate.
    for launch_count in [1usize, 2usize] {
        let cand = candidates
            .iter()
            .find(|c| c.plan().launches.len() == launch_count)
            .unwrap_or_else(|| panic!("expected a {launch_count}-launch candidate for full FFN"));
        let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![m, out_dim].into(), F32);
        cand.launch(
            &client,
            &GraphInputs::new(
                vec![x.clone(), wg.clone(), wu.clone(), wd.clone()],
                vec![out_p],
            ),
        )
        .unwrap_or_else(|e| panic!("{launch_count}-launch full FFN failed: {e}"));
        assert_close(
            &download_as_f32(&client, &out_h),
            &ref_outs[0].data,
            1e-3,
            1e-3,
            &format!("full_ffn_{launch_count}_launch"),
        );
    }
}

#[test]
fn declines_invalid_inputs_cleanly() {
    let client = cubecl::test_device().client();
    let swiglu = Swiglu::default();

    let odd = upload_f32(&client, &[2, 7], &[0.0; 14]);
    assert_eq!(swiglu.execute(&client, odd).unwrap_err(), SWIGLU_ODD_WIDTH);

    let int_tensor = PlainTensor::zeros(&client, &[2, 8], vec![8, 1], ElemType::Int(IntKind::I32));
    assert_eq!(
        swiglu.execute(&client, int_tensor).unwrap_err(),
        SWIGLU_NON_FLOAT
    );
}
