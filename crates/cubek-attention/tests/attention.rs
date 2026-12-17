//! End-to-end Metal GPU tests for compositional `cubek-attention`:
//! - Full MHA at non-power-of-two shapes in `f32` and `f16`
//! - Causal GQA (grouped-query attention `H_q = 6, H_kv = 2`) with decode offset
//! - Sliding-window + logit softcap attention
//! - Training mode emitting both `logsumexp` and `out`

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_attention::{
    Attention, AttentionMask, AttentionProblem, AttentionScoring, AttentionTensors, B, D, DV, G,
    H_KV, KV, Q,
};
use cubek_compose::{CompositionReference, HostTensor, Strategy};
use cubek_std::tensor::PlainTensor;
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
            (unit - 0.5) * 1.5
        })
        .collect()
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

fn run_case(problem: AttentionProblem, label: &str) {
    let client = cubecl::test_device().client();
    let q_heads = problem.kv_heads * problem.group_size;

    let q_raw = gen_data(problem.batch * q_heads * problem.q_len * problem.head_dim, 1);
    let k_raw = gen_data(
        problem.batch * problem.kv_heads * problem.kv_len * problem.head_dim,
        2,
    );
    let v_raw = gen_data(
        problem.batch * problem.kv_heads * problem.kv_len * problem.value_dim,
        3,
    );

    let to_f64 = |xs: &[f32]| -> Vec<f64> {
        xs.iter()
            .map(|&x| match problem.elem {
                F16 => f64::from(f16::from_f32(x).to_f32()),
                _ => f64::from(x),
            })
            .collect()
    };

    let comp = problem.composition();
    let ref_outs = CompositionReference::eval(
        &comp,
        &[
            HostTensor::from_data(
                vec![B, H_KV, G, Q, D],
                vec![
                    problem.batch,
                    problem.kv_heads,
                    problem.group_size,
                    problem.q_len,
                    problem.head_dim,
                ],
                to_f64(&q_raw),
            ),
            HostTensor::from_data(
                vec![B, H_KV, KV, D],
                vec![
                    problem.batch,
                    problem.kv_heads,
                    problem.kv_len,
                    problem.head_dim,
                ],
                to_f64(&k_raw),
            ),
            HostTensor::from_data(
                vec![B, H_KV, KV, DV],
                vec![
                    problem.batch,
                    problem.kv_heads,
                    problem.kv_len,
                    problem.value_dim,
                ],
                to_f64(&v_raw),
            ),
        ],
        &[],
    )
    .expect("reference eval succeeds");

    let q = upload(
        &client,
        &[problem.batch, q_heads, problem.q_len, problem.head_dim],
        &q_raw,
        problem.elem,
    );
    let k = upload(
        &client,
        &[
            problem.batch,
            problem.kv_heads,
            problem.kv_len,
            problem.head_dim,
        ],
        &k_raw,
        problem.elem,
    );
    let v = upload(
        &client,
        &[
            problem.batch,
            problem.kv_heads,
            problem.kv_len,
            problem.value_dim,
        ],
        &v_raw,
        problem.elem,
    );
    let (out_h, out_p) = PlainTensor::empty_contiguous(
        &client,
        vec![problem.batch, q_heads, problem.q_len, problem.value_dim].into(),
        problem.elem,
    );
    let (lse_h, lse_p) = if problem.emit_logsumexp {
        let (h, p) = PlainTensor::empty_contiguous(
            &client,
            vec![problem.batch, q_heads, problem.q_len].into(),
            F32,
        );
        (Some(h), Some(p))
    } else {
        (None, None)
    };

    Attention::new(Strategy::Heuristic)
        .execute(
            &client,
            AttentionTensors {
                query: q,
                key: k,
                value: v,
                out: out_p,
                logsumexp: lse_p,
            },
            problem.scoring,
        )
        .unwrap_or_else(|e| panic!("{label} failed: {e}"));

    let tol = if problem.elem == F16 { 2e-2 } else { 1e-3 };
    if let Some(h) = lse_h {
        assert_close(
            &download_as_f32(&client, &h),
            &ref_outs[0].data,
            tol,
            tol,
            &format!("{label}_lse"),
        );
        assert_close(
            &download_as_f32(&client, &out_h),
            &ref_outs[1].data,
            tol,
            tol,
            &format!("{label}_out"),
        );
    } else {
        assert_close(
            &download_as_f32(&client, &out_h),
            &ref_outs[0].data,
            tol,
            tol,
            label,
        );
    }
}

#[test]
fn full_mha_non_pow2_f32_and_f16() {
    for elem in [F32, F16] {
        run_case(
            AttentionProblem {
                batch: 2,
                kv_heads: 3,
                group_size: 1,
                q_len: 7,
                kv_len: 11,
                head_dim: 13,
                value_dim: 9,
                elem,
                scoring: AttentionScoring::scaled(13),
                emit_logsumexp: false,
            },
            &format!("full_mha_{elem:?}"),
        );
    }
}

#[test]
fn causal_gqa_with_decode_offset() {
    run_case(
        AttentionProblem {
            batch: 2,
            kv_heads: 2,
            group_size: 3,
            q_len: 5,
            kv_len: 13,
            head_dim: 16,
            value_dim: 16,
            elem: F32,
            scoring: AttentionScoring::causal(16, 8),
            emit_logsumexp: false,
        },
        "causal_gqa",
    );
}

#[test]
fn sliding_window_with_softcap_and_logsumexp() {
    run_case(
        AttentionProblem {
            batch: 1,
            kv_heads: 2,
            group_size: 2,
            q_len: 9,
            kv_len: 9,
            head_dim: 12,
            value_dim: 12,
            elem: F32,
            scoring: AttentionScoring {
                scale: 1.0 / 12.0f32.sqrt(),
                mask: AttentionMask::SlidingWindow {
                    window: 4,
                    offset: 0,
                },
                softcap: Some(30.0),
            },
            emit_logsumexp: true,
        },
        "sliding_window_softcap_lse",
    );
}

#[test]
fn prefill_mma_f16_and_simt_f32_causal_and_full() {
    for (q_len, kv_len, elem, scoring, lse, label) in [
        (64, 64, F16, AttentionScoring::scaled(64), false, "mma_f16_full"),
        (64, 64, F16, AttentionScoring::causal(64, 0), true, "mma_f16_causal_lse"),
        (50, 70, F16, AttentionScoring::causal(64, 20), false, "mma_f16_overhang_causal"),
        (64, 64, F32, AttentionScoring::causal(64, 0), true, "simt_f32_causal_lse"),
    ] {
        run_case(
            AttentionProblem {
                batch: 1,
                kv_heads: 2,
                group_size: 1,
                q_len,
                kv_len,
                head_dim: 64,
                value_dim: 64,
                elem,
                scoring,
                emit_logsumexp: lse,
            },
            label,
        );
    }
}

#[test]
fn decode_kv_split_f16_and_f32() {
    for (kv_len, elem, scoring, lse, label) in [
        (64, F16, AttentionScoring::scaled(64), false, "decode_f16_full"),
        (64, F16, AttentionScoring::causal(64, 63), true, "decode_f16_causal_lse"),
        (128, F32, AttentionScoring::scaled(64), false, "decode_f32_full"),
    ] {
        run_case(
            AttentionProblem {
                batch: 1,
                kv_heads: 2,
                group_size: 2,
                q_len: 1,
                kv_len,
                head_dim: 64,
                value_dim: 64,
                elem,
                scoring,
                emit_logsumexp: lse,
            },
            label,
        );
    }
}
