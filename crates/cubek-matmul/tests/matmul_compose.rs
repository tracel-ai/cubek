//! End-to-end Metal GPU tests for compositional tiled `cubek-matmul` on `cubek-compose`.

#![cfg(feature = "tiled")]

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Dimension;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{CompositionReference, HostTensor};
use cubek_matmul::{
    ComposeStrategy, ComposedOp, ComposedSink, K, M, MATMUL_SHAPE_MISMATCH, Matmul, MatmulError,
    MatmulProblem, MatmulStrategy, N, PlainTensor, Relayout,
};
use cubek_std::Hardware;
use cubek_std::expr::ExprTree;
use half::f16;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);

fn gen_data(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit - 0.5) * 1.4
        })
        .collect()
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

fn download_f32(client: &Client, handle: &cubecl::std::tensor::TensorHandle) -> Vec<f32> {
    let bytes = client.read_one(handle.handle.clone()).expect("read");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn download_f16(client: &Client, handle: &cubecl::std::tensor::TensorHandle) -> Vec<f32> {
    let bytes = client.read_one(handle.handle.clone()).expect("read");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16::from_le_bytes(c).to_f32())
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (f64::from(a) - e).abs();
        let bound = tol + tol * e.abs();
        assert!(
            diff <= bound,
            "{label} mismatch at {i}: actual={a}, expected={e}, diff={diff}, bound={bound}"
        );
    }
}

#[test]
fn matmul_2d_gemv_and_non_pow2_f32_and_f16() {
    let client = cubecl::test_device().client();
    let shapes = [
        (1usize, 37usize, 19usize),
        (13, 29, 1),
        (7, 17, 11),
        (32, 64, 48),
        (65, 33, 25),
    ];

    for &(m, k, n) in &shapes {
        let a = gen_data(m * k, 11 + m as u64);
        let b = gen_data(k * n, 23 + n as u64);

        let prob = MatmulProblem::matrix(m, k, n, F32);
        let ref_f32 = CompositionReference::eval(
            &prob.composition(),
            &[
                HostTensor::from_data(vec![M, K], vec![m, k], a.iter().map(|&v| f64::from(v)).collect()),
                HostTensor::from_data(vec![K, N], vec![k, n], b.iter().map(|&v| f64::from(v)).collect()),
            ],
            &[],
        )
        .expect("ref f32");

        let lhs = upload_f32(&client, &[m, k], &a);
        let rhs = upload_f32(&client, &[k, n], &b);
        let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
        Matmul::new(MatmulStrategy::Heuristic)
            .execute(&client, lhs, rhs, out_p)
            .unwrap_or_else(|e| panic!("f32 matmul {m}x{k}x{n} failed: {e}"));
        assert_close(&download_f32(&client, &out_h), &ref_f32[0].data, 1e-3, &format!("f32_{m}x{k}x{n}"));

        let a16: Vec<f64> = a.iter().map(|&v| f64::from(f16::from_f32(v).to_f32())).collect();
        let b16: Vec<f64> = b.iter().map(|&v| f64::from(f16::from_f32(v).to_f32())).collect();
        let ref_f16 = CompositionReference::eval(
            &MatmulProblem::matrix(m, k, n, F16).composition(),
            &[
                HostTensor::from_data(vec![M, K], vec![m, k], a16),
                HostTensor::from_data(vec![K, N], vec![k, n], b16),
            ],
            &[],
        )
        .expect("ref f16");
        let lhs16 = upload_f16(&client, &[m, k], &a);
        let rhs16 = upload_f16(&client, &[k, n], &b);
        let (out16_h, out16_p) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F16);
        Matmul::new(MatmulStrategy::Heuristic)
            .execute(&client, lhs16, rhs16, out16_p)
            .unwrap_or_else(|e| panic!("f16 matmul {m}x{k}x{n} failed: {e}"));
        assert_close(&download_f16(&client, &out16_h), &ref_f16[0].data, 3e-2, &format!("f16_{m}x{k}x{n}"));
    }
}

#[test]
fn batched_matmul_with_fused_bias_and_transposed_rhs() {
    let client = cubecl::test_device().client();
    let (batch, m, k, n) = (3usize, 9usize, 15usize, 13usize);
    let a = gen_data(batch * m * k, 101);
    let b = gen_data(batch * k * n, 202);
    let bias = gen_data(n, 303);

    let prob = MatmulProblem::batched(vec![batch], m, k, n, F32).with_bias(true);
    let d0 = Dimension(0);
    let d1 = Dimension(1);
    let d2 = Dimension(2);
    let d3 = Dimension(3);
    let ref_out = CompositionReference::eval(
        &prob.composition(),
        &[
            HostTensor::from_data(vec![d0, d1, d2], vec![batch, m, k], a.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![d0, d2, d3], vec![batch, k, n], b.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![d3], vec![n], bias.iter().map(|&v| f64::from(v)).collect()),
        ],
        &[],
    )
    .expect("ref batched bias");

    // Store RHS transposed on GPU as [batch, n, k] with transposed strides -> [batch, k, n] view!
    let mut b_t = vec![0.0f32; batch * n * k];
    for bi in 0..batch {
        for ki in 0..k {
            for ni in 0..n {
                b_t[bi * n * k + ni * k + ki] = b[bi * k * n + ki * n + ni];
            }
        }
    }
    let bytes: Vec<u8> = b_t.iter().flat_map(|v| v.to_le_bytes()).collect();
    let handle = client.create_from_slice(&bytes);
    let rhs_meta = Metadata::new(vec![batch, k, n], vec![n * k, 1, k]);
    let rhs_transposed = PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
        handle, rhs_meta, F32,
    ));

    let lhs = upload_f32(&client, &[batch, m, k], &a);
    let bias_gpu = upload_f32(&client, &[n], &bias);
    let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![batch, m, n].into(), F32);

    Matmul::new(MatmulStrategy::Heuristic)
        .execute_with_bias(&client, lhs, rhs_transposed.clone(), bias_gpu, out_p)
        .expect("batched matmul + bias + transposed rhs succeeds");
    assert_close(&download_f32(&client, &out_h), &ref_out[0].data, 1e-3, "batched_bias_transposed");

    // Also verify Relayout materializes the transposed tensor into contiguous storage cleanly.
    let hw = Hardware::from_client(&client);
    let (rel_h, rel_p) = PlainTensor::empty_contiguous(&client, vec![batch, k, n].into(), F32);
    Relayout::run(&client, &hw, rhs_transposed, rel_p, &ComposeStrategy::Heuristic)
        .expect("relayout succeeds");
    let rel_data = download_f32(&client, &rel_h);
    for (i, (&got, &want)) in rel_data.iter().zip(&b).enumerate() {
        assert!((got - want).abs() < 1e-6, "relayout mismatch at {i}: {got} vs {want}");
    }
}

#[test]
fn matmul_composed_sink_epilogue_and_shape_decline() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (m, k, n) = (5usize, 9usize, 7usize);
    let a = gen_data(m * k, 71);
    let b = gen_data(k * n, 73);
    let g = gen_data(m * n, 79);

    let base = MatmulProblem::matrix(m, k, n, F32).composition();
    let base_out = base.outputs()[0];
    let mut e = ExprTree::builder();
    let e0 = e.input(0);
    let e1 = e.input(1);
    let s = e.silu(e0);
    let prod = e.mul(s, e1);
    let expr = e.finish(prod);

    let mut eb = cubek_compose::ProblemComposition::builder(cubecl::tile::Space::new(&[
        (M, m),
        (N, n),
    ]));
    let entry = eb.input(&[M, N], F32);
    let extra = eb.input(&[M, N], F32);
    let ep_out = eb.map(&[entry, extra], expr, &[M, N], F32);
    eb.output(ep_out);
    let epilogue = eb.build().expect("valid epilogue");

    let sink = ComposedSink::new(epilogue, entry).expect("valid sink");
    let fused = sink.splice_onto(&base, base_out).expect("valid splice");

    let ref_out = CompositionReference::eval(
        &fused,
        &[
            HostTensor::from_data(vec![M, K], vec![m, k], a.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![K, N], vec![k, n], b.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![M, N], vec![m, n], g.iter().map(|&v| f64::from(v)).collect()),
        ],
        &[],
    )
    .expect("ref sink");

    let lhs = upload_f32(&client, &[m, k], &a);
    let rhs = upload_f32(&client, &[k, n], &b);
    let up = upload_f32(&client, &[m, n], &g);
    let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);

    ComposedOp::<()>::new(fused)
        .expect("valid")
        .launch(
            &client,
            &hw,
            &ComposeStrategy::Heuristic,
            &cubek_compose::GraphInputs::new(vec![lhs.clone(), rhs.clone(), up], vec![out_p]),
        )
        .expect("fused sink succeeds");
    assert_close(&download_f32(&client, &out_h), &ref_out[0].data, 1e-3, "matmul_composed_sink");

    let (_, bad_out) = PlainTensor::empty_contiguous(&client, vec![m + 1, n].into(), F32);
    let err = Matmul::new(MatmulStrategy::Heuristic).execute(&client, lhs, rhs, bad_out);
    assert!(matches!(err, Err(MatmulError::Declined(d)) if d == MATMUL_SHAPE_MISMATCH));
}
