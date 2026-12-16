//! Compositional microkernel throughput benchmark across anchor LLM workloads:
//! RMSNorm (decode & prefill), GEMV, GEMM (f16 MMA & f32 tiled), FlashAttention (prefill & decode),
//! and SwiGLU.

use std::io::Write;
use std::time::{Duration, Instant};

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_attention::{AttentionMask, AttentionProblem, AttentionScoring};
use cubek_compose::{ComposedOp, GraphInputs, ProblemFormats, Strategy};
use cubek_matmul::MatmulProblem;
use cubek_rms_norm::{RmsNormProblem, WeightRows};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;
use cubek_swiglu::SwigluProblem;
use half::f16;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);

fn alloc_filled(client: &Client, shape: &[usize], elem: ElemType, seed: u64) -> PlainTensor {
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut bytes = Vec::with_capacity(n * elem.size());
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        let v = (unit - 0.5) * 0.5;
        match elem {
            ElemType::Float(FloatKind::F16) => {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            _ => {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let handle = client.create_from_slice(&bytes);
    let meta = Metadata::new(shape.to_vec(), row_major_contiguous_strides(shape));
    PlainTensor::from_handle(cubecl::std::tensor::TensorHandle::from_metadata(
        handle, meta, elem,
    ))
}

fn measure_median_us(client: &Client, samples: usize, inner: usize, mut run: impl FnMut()) -> f64 {
    for _ in 0..5 {
        run();
    }
    cubecl::future::block_on(client.sync()).expect("warmup sync");

    let mut durations = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..inner {
            run();
        }
        cubecl::future::block_on(client.sync()).expect("sample sync");
        durations.push(start.elapsed() / (inner as u32));
    }
    durations.sort();
    let median: Duration = durations[durations.len() / 2];
    median.as_secs_f64() * 1e6
}

#[allow(clippy::too_many_arguments)]
fn bench_op(
    name: &str,
    client: &Client,
    hw: &Hardware,
    op: &ComposedOp<()>,
    formats: &ProblemFormats,
    inputs: &GraphInputs,
    bytes: f64,
    flops: f64,
    samples: usize,
    inner: usize,
) {
    let candidates = op
        .candidates(hw, formats, &Strategy::Heuristic)
        .expect("candidates");
    let heuristic_plan = candidates[0].plan();
    let launches = heuristic_plan.launches.len();
    let scratch = heuristic_plan.workspace.scratch_bytes;
    let scope = heuristic_plan.launches[0].blueprint.scope();

    let h_us = measure_median_us(client, samples, inner, || {
        candidates[0].launch(client, inputs).expect("heuristic launch");
    });

    // Also measure up to 3 additional non-Unit candidates to inspect heuristic accuracy vs best
    // admitted candidate (never benchmark the 1-unit floor on large workloads).
    let mut best_us = h_us;
    let mut best_idx = 0usize;
    let mut best_scope = scope;
    let mut checked = 0usize;
    for (idx, cand) in candidates.iter().enumerate().skip(1) {
        if checked >= 3 {
            break;
        }
        let cand_scope = cand.plan().launches[0].blueprint.scope();
        if matches!(cand_scope, cubek_std::scope::Scope::Unit) {
            continue;
        }
        if cand.launch(client, inputs).is_ok() {
            checked += 1;
            let t0 = Instant::now();
            let _ = cand.launch(client, inputs);
            cubecl::future::block_on(client.sync()).expect("probe sync");
            let probe_us = t0.elapsed().as_secs_f64() * 1e6;
            let us = if probe_us > 50_000.0 {
                probe_us
            } else {
                measure_median_us(client, samples.min(5), inner.min(3), || {
                    let _ = cand.launch(client, inputs);
                })
            };
            if us < best_us {
                best_us = us;
                best_idx = idx;
                best_scope = cand_scope;
            }
        }
    }

    let h_gb_s = bytes / (h_us * 1e3);
    let b_gb_s = bytes / (best_us * 1e3);
    let h_tf = flops / (h_us * 1e6);
    let b_tf = flops / (best_us * 1e6);
    println!(
        "{name:<38} | L={launches} scr={scratch:<7} {scope:?} | heur: {h_us:8.1} us ({h_gb_s:6.1} GB/s, {h_tf:5.2} TF/s) | best#{best_idx}({best_scope:?}): {best_us:8.1} us ({b_gb_s:6.1} GB/s, {b_tf:5.2} TF/s)"
    );
    let _ = std::io::stdout().flush();
}

fn main() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let samples: usize = std::env::var("CUBEK_BENCH_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);

    println!(
        "=== Compositional Microkernel Benchmark (planesize={:?}, smem={}B, samples={samples}) ===",
        hw.plane_size(),
        hw.shared_memory_budget(),
    );

    // 1. RMSNorm: decode [1, 4096] and prefill [512, 4096]
    for &(label, rows, dim, elem, inner) in &[
        ("rmsnorm_decode_1x4096_f16", 1usize, 4096usize, F16, 10usize),
        ("rmsnorm_decode_1x4096_f32", 1, 4096, F32, 10),
        ("rmsnorm_prefill_512x4096_f16", 512, 4096, F16, 5),
        ("rmsnorm_prefill_512x4096_f32", 512, 4096, F32, 5),
    ] {
        let prob = RmsNormProblem {
            row_count: rows,
            dim_count: dim,
            eps: 1e-6,
            elem,
            weight: WeightRows::Shared,
        };
        let op = ComposedOp::<()>::new(prob.composition().expect("rms comp")).expect("rms op");
        let x = alloc_filled(&client, &[rows, dim], elem, 11);
        let w = alloc_filled(&client, &[dim], elem, 13);
        let (_h, out) = PlainTensor::empty_contiguous(&client, vec![rows, dim].into(), elem);
        let inputs = GraphInputs::new(vec![x, w], vec![out]).with_scalars(prob.scalars().to_vec());
        let bytes = ((2 * rows * dim + dim) * elem.size()) as f64;
        let flops = (4 * rows * dim) as f64;
        bench_op(
            label,
            &client,
            &hw,
            &op,
            &prob.formats(),
            &inputs,
            bytes,
            flops,
            samples,
            inner,
        );
    }

    // 2. GEMV: [1, 4096] @ [4096, 4096] and [4, 4096] @ [4096, 4096]
    for &(label, m, k, n, elem, inner) in &[
        ("gemv_1x4096x4096_f16", 1usize, 4096usize, 4096usize, F16, 5usize),
        ("gemv_1x4096x4096_f32", 1, 4096, 4096, F32, 5),
        ("gemv_4x4096x4096_f16", 4, 4096, 4096, F16, 5),
    ] {
        let prob = MatmulProblem::matrix(m, k, n, elem);
        let op = ComposedOp::<()>::new(prob.composition()).expect("gemv op");
        let a = alloc_filled(&client, &[m, k], elem, 21);
        let b = alloc_filled(&client, &[k, n], elem, 23);
        let (_h, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), elem);
        let inputs = GraphInputs::new(vec![a, b], vec![out]);
        let bytes = ((m * k + k * n + m * n) * elem.size()) as f64;
        let flops = (2 * m * k * n) as f64;
        bench_op(
            label,
            &client,
            &hw,
            &op,
            &prob.formats(),
            &inputs,
            bytes,
            flops,
            samples,
            inner,
        );
    }

    // 3. GEMM: 1024^3 and 2048^3 (f16 MMA + f32 software tiled)
    for &(label, m, k, n, elem, inner) in &[
        ("gemm_1024x1024x1024_f16", 1024usize, 1024usize, 1024usize, F16, 5usize),
        ("gemm_2048x2048x2048_f16", 2048, 2048, 2048, F16, 3),
        ("gemm_1024x1024x1024_f32", 1024, 1024, 1024, F32, 3),
    ] {
        let prob = MatmulProblem::matrix(m, k, n, elem);
        let op = ComposedOp::<()>::new(prob.composition()).expect("gemm op");
        let a = alloc_filled(&client, &[m, k], elem, 31);
        let b = alloc_filled(&client, &[k, n], elem, 33);
        let (_h, out) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), elem);
        let inputs = GraphInputs::new(vec![a, b], vec![out]);
        let bytes = ((m * k + k * n + m * n) * elem.size()) as f64;
        let flops = (2 * m * k * n) as f64;
        bench_op(
            label,
            &client,
            &hw,
            &op,
            &prob.formats(),
            &inputs,
            bytes,
            flops,
            samples,
            inner,
        );
    }

    // 4. FlashAttention: prefill causal seq=1024/2048 and decode Q=1, KV=2048
    for &(label, heads, q_len, kv_len, head_dim, elem, mask, inner) in &[
        (
            "flash_attn_prefill_h8_s1024_d64_f16",
            8usize,
            1024usize,
            1024usize,
            64usize,
            F16,
            AttentionMask::Causal { offset: 0 },
            3usize,
        ),
        (
            "flash_attn_prefill_h8_s1024_d64_f32",
            8,
            1024,
            1024,
            64,
            F32,
            AttentionMask::Causal { offset: 0 },
            3,
        ),
        (
            "flash_attn_prefill_h8_s2048_d64_f16",
            8,
            2048,
            2048,
            64,
            F16,
            AttentionMask::Causal { offset: 0 },
            2,
        ),
        (
            "flash_attn_decode_h8_q1_kv2048_d64_f16",
            8,
            1,
            2048,
            64,
            F16,
            AttentionMask::Full,
            10,
        ),
    ] {
        let scoring = AttentionScoring {
            scale: 1.0 / (head_dim as f32).sqrt(),
            mask,
            softcap: None,
        };
        let prob = AttentionProblem {
            batch: 1,
            kv_heads: heads,
            group_size: 1,
            q_len,
            kv_len,
            head_dim,
            value_dim: head_dim,
            scoring,
            elem,
            emit_logsumexp: false,
        };
        let op = ComposedOp::<()>::new(prob.composition()).expect("attn op");
        let q = alloc_filled(&client, &[1, heads, 1, q_len, head_dim], elem, 41);
        let k = alloc_filled(&client, &[1, heads, kv_len, head_dim], elem, 43);
        let v = alloc_filled(&client, &[1, heads, kv_len, head_dim], elem, 47);
        let (_h, out) = PlainTensor::empty_contiguous(
            &client,
            vec![1, heads, 1, q_len, head_dim].into(),
            elem,
        );
        let inputs = GraphInputs::new(vec![q, k, v], vec![out]);
        let bytes =
            ((2 * heads * q_len * head_dim + 2 * heads * kv_len * head_dim) * elem.size()) as f64;
        let causal_factor = if matches!(mask, AttentionMask::Causal { .. }) {
            0.5
        } else {
            1.0
        };
        let flops = (4.0 * causal_factor) * (heads * q_len * kv_len * head_dim) as f64;
        bench_op(
            label,
            &client,
            &hw,
            &op,
            &prob.formats(),
            &inputs,
            bytes,
            flops,
            samples,
            inner,
        );
    }

    // 5. SwiGLU: paired [512, 2, 4096] -> [512, 4096]
    for &(label, rows, dim, elem, inner) in &[
        ("swiglu_512x4096_f16", 512usize, 4096usize, F16, 5usize),
        ("swiglu_512x4096_f32", 512, 4096, F32, 5),
    ] {
        let prob = SwigluProblem { rows, dim, elem };
        let op = ComposedOp::<()>::new(prob.paired_composition()).expect("swiglu op");
        let gu = alloc_filled(&client, &[rows, 2, dim], elem, 51);
        let (_h, out) = PlainTensor::empty_contiguous(&client, vec![rows, dim].into(), elem);
        let inputs = GraphInputs::new(vec![gu], vec![out]);
        let bytes = ((3 * rows * dim) * elem.size()) as f64;
        let flops = (5 * rows * dim) as f64;
        bench_op(
            label,
            &client,
            &hw,
            &op,
            &prob.paired_formats(),
            &inputs,
            bytes,
            flops,
            samples,
            inner,
        );
    }
}
