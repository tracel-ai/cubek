//! End-to-end GPU execution tests verifying `cubek-compose` against the canonical `f64`
//! [`CompositionReference`] at non-power-of-two shapes, large `KV`-streaming FlashAttention,
//! decode RMSNorm, hardware MMA GEMM, and non-contiguous layouts.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_compose::{
    ComposedOp, ComposedSink, CompositionReference, GraphInputs, HostTensor, ProblemComposition,
    ProblemFormats, Relayout, Strategy, ValueId,
};
use cubek_std::Hardware;
use cubek_std::expr::ReductionAlgebra;
use cubek_std::scope::Scope;
use cubek_std::tensor::PlainTensor;

const M: Dimension = Dimension(0);
const K: Dimension = Dimension(1);
const N: Dimension = Dimension(2);
const H: Dimension = Dimension(3);

const F32: ElemType = ElemType::Float(FloatKind::F32);

fn upload_f32(client: &Client, shape: &[usize], data: &[f32]) -> PlainTensor {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let handle = client.create_from_slice(&bytes);
    let strides = cubecl::zspace::striding::row_major_contiguous_strides(shape);
    let meta = cubecl::zspace::metadata::Metadata::new(shape.to_vec(), strides);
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
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect()
}

fn deterministic_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit - 0.5) * 2.0
        })
        .collect()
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

fn matmul_problem(m: usize, k: usize, n: usize) -> ProblemComposition {
    let mut pc = ProblemComposition::builder(Space::new(&[(M, m), (K, k), (N, n)]));
    let lhs = pc.input(&[M, K]);
    let rhs = pc.input(&[K, N]);
    let out = pc.contract(Semiring::SumProd, &[K], lhs, rhs);
    pc.output(out);
    pc.build().expect("valid matmul")
}

fn swiglu_paired_problem(rows: usize, d: usize) -> ProblemComposition {
    let mut pc = ProblemComposition::builder(Space::new(&[(M, rows), (H, 2), (N, d)]));
    let both = pc.input(&[M, H, N]);
    let out = pc.map(&[both], |e, [_]| {
        let gate = e.restrict(0, H, 0);
        let up = e.restrict(0, H, 1);
        let s = e.silu(gate);
        e.mul(s, up)
    });
    pc.output(out);
    pc.build().expect("valid swiglu")
}

#[test]
fn gpu_relayout_matches_reference_for_contiguous_and_transposed_inputs() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let shape = [17usize, 23usize];
    let data = deterministic_f32(shape[0] * shape[1], 11);
    let src = upload_f32(&client, &shape, &data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, shape.to_vec().into(), F32);

    match Relayout::run(&client, &hw, src.clone(), dst, &Strategy::Heuristic) {
        Ok(()) => {}
        Err(broken @ Decline::Broken { .. }) => panic!("Relayout broken: {broken}"),
        Err(_) => return,
    }
    let expected: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
    assert_close(&download_f32(&client, &handle), &expected, 1e-6, 1e-6, "relayout");

    let transposed_meta =
        cubecl::zspace::metadata::Metadata::new(vec![shape[1], shape[0]], vec![1, shape[1]]);
    let src_t = src.viewed(transposed_meta);
    let (t_handle, t_dst) =
        PlainTensor::empty_contiguous(&client, vec![shape[1], shape[0]].into(), F32);
    match Relayout::run(&client, &hw, src_t, t_dst, &Strategy::Heuristic) {
        Ok(()) => {}
        Err(broken @ Decline::Broken { .. }) => panic!("Transposed relayout broken: {broken}"),
        Err(_) => return,
    }
    let mut expected_t = Vec::with_capacity(data.len());
    for col in 0..shape[1] {
        for row in 0..shape[0] {
            expected_t.push(f64::from(data[row * shape[1] + col]));
        }
    }
    assert_close(
        &download_f32(&client, &t_handle),
        &expected_t,
        1e-6,
        1e-6,
        "transposed_relayout",
    );
}

#[test]
fn gpu_swiglu_paired_matches_reference_at_non_pow2_shape() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, d) = (17usize, 23usize);
    let problem = swiglu_paired_problem(rows, d);

    let data = deterministic_f32(rows * 2 * d, 22);
    let ref_inputs = vec![HostTensor::from_data(
        vec![M, H, N],
        vec![rows, 2, d],
        data.iter().map(|&v| f64::from(v)).collect(),
    )];
    let ref_outs =
        CompositionReference::eval(&problem, &ref_inputs, &[]).expect("reference eval succeeds");

    let src = upload_f32(&client, &[rows, 2, d], &data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![rows, d].into(), F32);

    let op = ComposedOp::<()>::new(problem).expect("valid SwiGLU composition");
    match op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![src], vec![dst]),
    ) {
        Ok(()) => {}
        Err(broken @ Decline::Broken { .. }) => panic!("SwiGLU broken: {broken}"),
        Err(_) => return,
    }

    assert_close(
        &download_f32(&client, &handle),
        &ref_outs[0].data,
        1e-4,
        1e-4,
        "swiglu_paired",
    );
}

#[test]
fn gpu_matmul_matches_reference_across_unit_plane_and_cube_routines() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (m, k, n) = (37usize, 53usize, 41usize);
    let problem = matmul_problem(m, k, n);

    let lhs_data = deterministic_f32(m * k, 33);
    let rhs_data = deterministic_f32(k * n, 44);
    let ref_inputs = vec![
        HostTensor::from_data(
            vec![M, K],
            vec![m, k],
            lhs_data.iter().map(|&v| f64::from(v)).collect(),
        ),
        HostTensor::from_data(
            vec![K, N],
            vec![k, n],
            rhs_data.iter().map(|&v| f64::from(v)).collect(),
        ),
    ];
    let ref_outs =
        CompositionReference::eval(&problem, &ref_inputs, &[]).expect("reference eval succeeds");

    let op = ComposedOp::<()>::new(problem).expect("valid Matmul composition");
    let formats = ProblemFormats::uniform(2, 1, F32);
    let candidates = op
        .candidates(&hw, &formats, &Strategy::Heuristic)
        .expect("candidates prepared");

    let lhs = upload_f32(&client, &[m, k], &lhs_data);
    let rhs = upload_f32(&client, &[k, n], &rhs_data);

    let mut tested_scopes = Vec::new();
    for scope in [Scope::Unit, Scope::Plane, Scope::Cube] {
        if let Some(cand) = candidates
            .iter()
            .find(|c| c.plan().launches.len() == 1 && c.plan().launches[0].blueprint.scope() == scope)
        {
            let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
            match cand.launch(
                &client,
                &GraphInputs::new(vec![lhs.clone(), rhs.clone()], vec![dst]),
            ) {
                Ok(()) => {}
                Err(broken @ Decline::Broken { .. }) => panic!("matmul {scope:?} broken: {broken}"),
                Err(_) => continue,
            }
            assert_close(
                &download_f32(&client, &handle),
                &ref_outs[0].data,
                1e-3,
                1e-3,
                &format!("matmul_{scope:?}"),
            );
            tested_scopes.push(scope);
        }
    }
    assert!(tested_scopes.contains(&Scope::Unit), "UnitRoutine must execute");
    assert!(tested_scopes.contains(&Scope::Plane), "PlaneRoutine walked GEMV must execute");
    assert!(tested_scopes.contains(&Scope::Cube), "CubeRoutine staged GEMM must execute");
}

#[test]
fn gpu_streamed_flash_attention_runs_single_launch_at_seq_1024() {
    const B: Dimension = Dimension(0);
    const H_KV: Dimension = Dimension(1);
    const Q: Dimension = Dimension(2);
    const KV: Dimension = Dimension(3);
    const D: Dimension = Dimension(4);
    const DV: Dimension = Dimension(5);

    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (batch, heads, q_len, kv_len, d, dv) = (1usize, 2usize, 19usize, 1024usize, 64usize, 64usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let offset = (kv_len - q_len) as f32;

    let mut pc = ProblemComposition::builder(Space::new(&[
        (B, batch),
        (H_KV, heads),
        (Q, q_len),
        (KV, kv_len),
        (D, d),
        (DV, dv),
    ]));
    let q = pc.input(&[B, H_KV, Q, D]);
    let k = pc.input(&[B, H_KV, KV, D]);
    let v = pc.input(&[B, H_KV, KV, DV]);
    let scale_s = pc.scalar();

    let raw = pc.contract(Semiring::SumProd, &[D], q, k);
    let scores = pc.map(&[raw], |e, [s]| {
        let sc = e.scalar(scale_s);
        let scaled = e.mul(s, sc);
        let q_c = e.coord(Q);
        let kv_c = e.coord(KV);
        let off = e.constant(offset);
        let lim = e.add(q_c, off);
        let vis = e.le(kv_c, lim);
        let neg_inf = e.constant(f32::NEG_INFINITY);
        e.select(vis, scaled, neg_inf)
    });
    let lse = pc.reduce(ReductionAlgebra::OnlineSoftmax, &[KV], scores);
    let probs = pc.map(&[scores, lse], |e, [s, lse]| {
        let neg_inf = e.constant(f32::NEG_INFINITY);
        let active = e.gt(s, neg_inf);
        let diff = e.sub(s, lse);
        let p = e.exp(diff);
        let zero = e.constant(0.0);
        e.select(active, p, zero)
    });
    let out = pc.contract(Semiring::SumProd, &[KV], probs, v);
    pc.output(out);
    let problem = pc.build().expect("valid FlashAttention composition");

    let op = ComposedOp::<()>::new(problem.clone()).expect("valid op");
    let formats = ProblemFormats::uniform(3, 1, F32);
    let plans = op
        .plans(&hw, &formats, &Strategy::Heuristic)
        .expect("plans prepared");
    assert_eq!(
        plans[0].launches.len(),
        1,
        "seq=1024 FlashAttention top plan must be a single KV-streaming launch (zero [Q, KV] global scratch)"
    );
    assert_eq!(plans[0].workspace.scratch_bytes, 0);

    let q_data = deterministic_f32(batch * heads * q_len * d, 71);
    let k_data = deterministic_f32(batch * heads * kv_len * d, 72);
    let v_data = deterministic_f32(batch * heads * kv_len * dv, 73);
    let ref_outs = CompositionReference::eval(
        &problem,
        &[
            HostTensor::from_data(
                vec![B, H_KV, Q, D],
                vec![batch, heads, q_len, d],
                q_data.iter().map(|&x| f64::from(x)).collect(),
            ),
            HostTensor::from_data(
                vec![B, H_KV, KV, D],
                vec![batch, heads, kv_len, d],
                k_data.iter().map(|&x| f64::from(x)).collect(),
            ),
            HostTensor::from_data(
                vec![B, H_KV, KV, DV],
                vec![batch, heads, kv_len, dv],
                v_data.iter().map(|&x| f64::from(x)).collect(),
            ),
        ],
        &[f64::from(scale)],
    )
    .expect("reference eval");

    let q_gpu = upload_f32(&client, &[batch, heads, q_len, d], &q_data);
    let k_gpu = upload_f32(&client, &[batch, heads, kv_len, d], &k_data);
    let v_gpu = upload_f32(&client, &[batch, heads, kv_len, dv], &v_data);
    let (out_handle, out_gpu) =
        PlainTensor::empty_contiguous(&client, vec![batch, heads, q_len, dv].into(), F32);

    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![q_gpu, k_gpu, v_gpu], vec![out_gpu]).with_scalars(vec![scale]),
    )
    .expect("FlashAttention seq=1024 launch succeeds");

    assert_close(
        &download_f32(&client, &out_handle),
        &ref_outs[0].data,
        1e-3,
        1e-3,
        "streamed_flash_attention_1024",
    );
}

#[test]
fn gpu_decode_rms_norm_single_row_4096_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, dim) = (1usize, 4096usize);
    let eps = 1e-5f32;
    let inv_d = 1.0f32 / (dim as f32);

    let mut pc = ProblemComposition::builder(Space::new(&[(M, rows), (K, dim)]));
    let x = pc.input(&[M, K]);
    let w = pc.input(&[K]);
    let s_inv_d = pc.scalar();
    let s_eps = pc.scalar();
    let sq = pc.map(&[x], |e, [x]| e.mul(x, x));
    let sum_sq = pc.reduce(Monoid::Sum, &[K], sq);
    let out = pc.map(&[x, sum_sq, w], |e, [x, sum_sq, w]| {
        let inv_d = e.scalar(s_inv_d);
        let eps = e.scalar(s_eps);
        let mean_sq = e.mul(sum_sq, inv_d);
        let denom = e.add(mean_sq, eps);
        let inv_rms = e.rsqrt(denom);
        let scaled = e.mul(x, inv_rms);
        e.mul(scaled, w)
    });
    pc.output(out);
    let problem = pc.build().expect("valid RMSNorm");

    let x_data = deterministic_f32(rows * dim, 81);
    let w_data = deterministic_f32(dim, 82);
    let ref_outs = CompositionReference::eval(
        &problem,
        &[
            HostTensor::from_data(
                vec![M, K],
                vec![rows, dim],
                x_data.iter().map(|&v| f64::from(v)).collect(),
            ),
            HostTensor::from_data(
                vec![K],
                vec![dim],
                w_data.iter().map(|&v| f64::from(v)).collect(),
            ),
        ],
        &[f64::from(inv_d), f64::from(eps)],
    )
    .expect("reference eval");

    let x_gpu = upload_f32(&client, &[rows, dim], &x_data);
    let w_gpu = upload_f32(&client, &[dim], &w_data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![rows, dim].into(), F32);

    let op = ComposedOp::<()>::new(problem).expect("valid RMSNorm op");
    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![x_gpu, w_gpu], vec![dst]).with_scalars(vec![inv_d, eps]),
    )
    .expect("RMSNorm [1, 4096] launch succeeds");

    assert_close(
        &download_f32(&client, &handle),
        &ref_outs[0].data,
        1e-3,
        1e-3,
        "decode_rms_norm_4096",
    );
}

#[test]
fn gpu_fused_matmul_plus_swiglu_epilogue_via_composed_sink_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (m, k, d) = (13usize, 19usize, 11usize);

    let mut pc = ProblemComposition::builder(Space::new(&[(M, m), (K, k), (H, 2), (N, d)]));
    let x = pc.input(&[M, K]);
    let w = pc.input(&[K, H, N]);
    let gate_up = pc.contract(Semiring::SumProd, &[K], x, w);
    pc.output(gate_up);
    let producer = pc.build().expect("valid producer");

    let epilogue = swiglu_paired_problem(m, d);
    let sink = ComposedSink::new(epilogue, ValueId(0)).expect("valid sink");
    let fused = sink
        .splice_onto(&producer, gate_up)
        .expect("splicing SwiGLU onto Contract succeeds");

    let x_data = deterministic_f32(m * k, 55);
    let w_data = deterministic_f32(k * 2 * d, 66);
    let ref_inputs = vec![
        HostTensor::from_data(
            vec![M, K],
            vec![m, k],
            x_data.iter().map(|&v| f64::from(v)).collect(),
        ),
        HostTensor::from_data(
            vec![K, H, N],
            vec![k, 2, d],
            w_data.iter().map(|&v| f64::from(v)).collect(),
        ),
    ];
    let ref_outs =
        CompositionReference::eval(&fused, &ref_inputs, &[]).expect("reference eval succeeds");

    let x_gpu = upload_f32(&client, &[m, k], &x_data);
    let w_gpu = upload_f32(&client, &[k, 2, d], &w_data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![m, d].into(), F32);

    let op = ComposedOp::<()>::new(fused).expect("valid fused SwiGLU FFN");
    match op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![x_gpu, w_gpu], vec![dst]),
    ) {
        Ok(()) => {}
        Err(broken @ Decline::Broken { .. }) => panic!("fused SwiGLU broken: {broken}"),
        Err(_) => return,
    }

    assert_close(
        &download_f32(&client, &handle),
        &ref_outs[0].data,
        1e-3,
        1e-3,
        "fused_swiglu_ffn",
    );
}

#[test]
fn gpu_prefix_scan_matches_reference_along_inner_and_outer_dims() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, cols) = (7usize, 16usize);
    let x_data = deterministic_f32(rows * cols, 99);

    for scan_dim in [K, M] {
        let mut pc = ProblemComposition::builder(Space::new(&[(M, rows), (K, cols)]));
        let x = pc.input(&[M, K]);
        let out = pc.scan(Monoid::Sum, scan_dim, true, x);
        pc.output(out);
        let comp = pc.build().expect("valid scan");

        let ref_inputs = vec![HostTensor::from_data(
            vec![M, K],
            vec![rows, cols],
            x_data.iter().map(|&v| f64::from(v)).collect(),
        )];
        let ref_outs =
            CompositionReference::eval(&comp, &ref_inputs, &[]).expect("reference eval succeeds");

        let x_gpu = upload_f32(&client, &[rows, cols], &x_data);
        let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![rows, cols].into(), F32);

        let op = ComposedOp::<()>::new(comp).expect("valid Scan composition");
        match op.launch(
            &client,
            &hw,
            &Strategy::Heuristic,
            &GraphInputs::new(vec![x_gpu], vec![dst]),
        ) {
            Ok(()) => {}
            Err(broken @ Decline::Broken { .. }) => panic!("Scan broken: {broken}"),
            Err(_) => continue,
        }

        assert_close(
            &download_f32(&client, &handle),
            &ref_outs[0].data,
            1e-3,
            1e-3,
            &format!("inclusive_scan_{scan_dim:?}"),
        );
    }
}

#[test]
fn gpu_cube_staged_matmul_even_n_bias_epilogue_and_broadcast_batched_match_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);

    // 1. Even N = 32 with fused bias epilogue (exercises OutputBox width matching with software CubeStaged).
    let (m, k, n) = (17usize, 32usize, 32usize);
    let a = deterministic_f32(m * k, 301);
    let b = deterministic_f32(k * n, 307);
    let bias = deterministic_f32(n, 311);

    let mut pc = ProblemComposition::builder(Space::new(&[(M, m), (K, k), (N, n)]));
    let a_id = pc.input(&[M, K]);
    let b_id = pc.input(&[K, N]);
    let bias_id = pc.input(&[N]);
    let prod = pc.contract(Semiring::SumProd, &[K], a_id, b_id);
    let biased = pc.map(&[prod, bias_id], |e, [p, bi]| e.add(p, bi));
    pc.output(biased);
    let comp = pc.build().expect("valid matmul+bias");

    let ref_outs = CompositionReference::eval(
        &comp,
        &[
            HostTensor::from_data(vec![M, K], vec![m, k], a.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![K, N], vec![k, n], b.iter().map(|&v| f64::from(v)).collect()),
            HostTensor::from_data(vec![N], vec![n], bias.iter().map(|&v| f64::from(v)).collect()),
        ],
        &[],
    )
    .expect("ref matmul+bias");

    let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
    let op = ComposedOp::<()>::new(comp).expect("valid op");
    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(
            vec![
                upload_f32(&client, &[m, k], &a),
                upload_f32(&client, &[k, n], &b),
                upload_f32(&client, &[n], &bias),
            ],
            vec![out_p],
        ),
    )
    .expect("even-N matmul+bias launch succeeds");
    assert_close(
        &download_f32(&client, &out_h),
        &ref_outs[0].data,
        1e-3,
        1e-3,
        "even_n_matmul_bias",
    );

    // 2. Broadcast batched matmul `[B, M, K] @ [K, N] -> [B, M, N]` (transformer weight projection).
    let (batch, bm, bk, bn) = (3usize, 7usize, 24usize, 16usize);
    let x = deterministic_f32(batch * bm * bk, 401);
    let w = deterministic_f32(bk * bn, 409);
    let b_dim = Dimension(0);
    let m_dim = Dimension(1);
    let k_dim = Dimension(2);
    let n_dim = Dimension(3);

    let mut bpc = ProblemComposition::builder(Space::new(&[
        (b_dim, batch),
        (m_dim, bm),
        (k_dim, bk),
        (n_dim, bn),
    ]));
    let x_id = bpc.input(&[b_dim, m_dim, k_dim]);
    let w_id = bpc.input(&[k_dim, n_dim]);
    let y_id = bpc.contract(Semiring::SumProd, &[k_dim], x_id, w_id);
    bpc.output(y_id);
    let bcomp = bpc.build().expect("valid broadcast batched matmul");

    let bref_outs = CompositionReference::eval(
        &bcomp,
        &[
            HostTensor::from_data(
                vec![b_dim, m_dim, k_dim],
                vec![batch, bm, bk],
                x.iter().map(|&v| f64::from(v)).collect(),
            ),
            HostTensor::from_data(
                vec![k_dim, n_dim],
                vec![bk, bn],
                w.iter().map(|&v| f64::from(v)).collect(),
            ),
        ],
        &[],
    )
    .expect("ref broadcast batched");

    let (bout_h, bout_p) = PlainTensor::empty_contiguous(&client, vec![batch, bm, bn].into(), F32);
    let bop = ComposedOp::<()>::new(bcomp).expect("valid broadcast op");
    bop.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(
            vec![
                upload_f32(&client, &[batch, bm, bk], &x),
                upload_f32(&client, &[bk, bn], &w),
            ],
            vec![bout_p],
        ),
    )
    .expect("broadcast batched matmul launch succeeds");
    assert_close(
        &download_f32(&client, &bout_h),
        &bref_outs[0].data,
        1e-3,
        1e-3,
        "broadcast_batched_matmul",
    );
}
