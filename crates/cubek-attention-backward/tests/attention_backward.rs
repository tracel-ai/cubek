//! End-to-end Metal GPU tests verifying `cubek-attention-backward` (`dQ`, `dK`, `dV`) against
//! `CompositionReference` on both full and causal attention at non-power-of-two shapes.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_attention::{Attention, AttentionScoring, AttentionTensors};
use cubek_attention_backward::{
    AttentionBackward, AttentionBackwardGradients, AttentionBackwardProblem,
    AttentionBackwardTensors, B, D, DV, H, KV, Q,
};
use cubek_compose::{CompositionReference, HostTensor, Strategy};
use cubek_std::tensor::PlainTensor;

const F32: ElemType = ElemType::Float(FloatKind::F32);

fn gen_data(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit - 0.5) * 1.2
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

fn download_f32(client: &Client, handle: &cubecl::std::tensor::TensorHandle) -> Vec<f32> {
    let bytes = client
        .read_one(handle.handle.clone())
        .expect("GPU read_one succeeds");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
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

fn run_backward_case(scoring: AttentionScoring, label: &str) {
    let client = cubecl::test_device().client();
    let (batch, heads, q_len, kv_len, head_dim, value_dim) = (1, 2, 5, 7, 8, 6);

    let q_raw = gen_data(batch * heads * q_len * head_dim, 10);
    let k_raw = gen_data(batch * heads * kv_len * head_dim, 20);
    let v_raw = gen_data(batch * heads * kv_len * value_dim, 30);
    let do_raw = gen_data(batch * heads * q_len * value_dim, 40);

    let q_gpu = upload_f32(&client, &[batch, heads, q_len, head_dim], &q_raw);
    let k_gpu = upload_f32(&client, &[batch, heads, kv_len, head_dim], &k_raw);
    let v_gpu = upload_f32(&client, &[batch, heads, kv_len, value_dim], &v_raw);
    let (out_h, out_p) = PlainTensor::empty_contiguous(
        &client,
        vec![batch, heads, q_len, value_dim].into(),
        F32,
    );
    let (lse_h, lse_p) =
        PlainTensor::empty_contiguous(&client, vec![batch, heads, q_len].into(), F32);

    // Run forward pass first to obtain `out` and `logsumexp`.
    Attention::new(Strategy::Heuristic)
        .execute(
            &client,
            AttentionTensors {
                query: q_gpu.clone(),
                key: k_gpu.clone(),
                value: v_gpu.clone(),
                out: out_p.clone(),
                logsumexp: Some(lse_p.clone()),
            },
            scoring,
        )
        .expect("forward attention succeeds");

    let out_raw = download_f32(&client, &out_h);
    let lse_raw = download_f32(&client, &lse_h);

    let problem = AttentionBackwardProblem {
        batch,
        heads,
        q_len,
        kv_len,
        head_dim,
        value_dim,
        elem: F32,
        scoring,
    };
    let ref_outs = CompositionReference::eval(
        &problem.composition(),
        &[
            HostTensor::from_data(vec![B, H, Q, D], vec![batch, heads, q_len, head_dim], q_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![B, H, KV, D], vec![batch, heads, kv_len, head_dim], k_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![B, H, KV, DV], vec![batch, heads, kv_len, value_dim], v_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![B, H, Q, DV], vec![batch, heads, q_len, value_dim], out_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![B, H, Q, DV], vec![batch, heads, q_len, value_dim], do_raw.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![B, H, Q], vec![batch, heads, q_len], lse_raw.iter().map(|&v| f64::from(v)).collect()),
        ],
        &[],
    )
    .expect("reference backward eval succeeds");

    let do_gpu = upload_f32(&client, &[batch, heads, q_len, value_dim], &do_raw);
    let (dq_h, dq_p) = PlainTensor::empty_contiguous(
        &client,
        vec![batch, heads, q_len, head_dim].into(),
        F32,
    );
    let (dk_h, dk_p) = PlainTensor::empty_contiguous(
        &client,
        vec![batch, heads, kv_len, head_dim].into(),
        F32,
    );
    let (dv_h, dv_p) = PlainTensor::empty_contiguous(
        &client,
        vec![batch, heads, kv_len, value_dim].into(),
        F32,
    );

    AttentionBackward::new(Strategy::Heuristic)
        .execute(
            &client,
            AttentionBackwardTensors {
                query: q_gpu,
                key: k_gpu,
                value: v_gpu,
                out: out_p,
                out_grad: do_gpu,
                logsumexp: lse_p,
            },
            AttentionBackwardGradients {
                query_grad: dq_p,
                key_grad: dk_p,
                value_grad: dv_p,
            },
            scoring,
        )
        .unwrap_or_else(|e| panic!("{label} backward failed: {e}"));

    assert_close(&download_f32(&client, &dq_h), &ref_outs[0].data, 2e-3, &format!("{label}_dQ"));
    assert_close(&download_f32(&client, &dk_h), &ref_outs[1].data, 2e-3, &format!("{label}_dK"));
    assert_close(&download_f32(&client, &dv_h), &ref_outs[2].data, 2e-3, &format!("{label}_dV"));
}

#[test]
fn full_attention_backward_matches_reference() {
    run_backward_case(AttentionScoring::scaled(8), "full_bwd");
}

#[test]
fn causal_attention_backward_matches_reference() {
    run_backward_case(AttentionScoring::causal(8, 2), "causal_bwd");
}
