//! End-to-end host planning tests (across simulated hardware presets) and GPU execution tests
//! verifying `cubek-compose` against the canonical `f64` [`CompositionReference`] at
//! non-power-of-two shapes.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_compose::{
    ComposedOp, ComposedSink, CompositionReference, GraphInputs, HostTensor, MicrokernelCatalog,
    ProblemComposition, Relayout, Strategy, ValueSpec, plan_candidates,
};
use cubek_std::Hardware;
use cubek_std::devices;
use cubek_std::expr::{ExprTree, ReductionAlgebra};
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
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
    let space = Space::new(&[(M, m), (K, k), (N, n)]);
    let mut comp = ProblemComposition::new(space);
    let lhs = comp.add_input(ValueSpec::input(vec![M, K], F32));
    let rhs = comp.add_input(ValueSpec::input(vec![K, N], F32));
    let out = comp.contract(Semiring::SumProd, vec![K], lhs, rhs, F32);
    comp.mark_output(out);
    comp
}

fn swiglu_paired_problem(rows: usize, d: usize) -> ProblemComposition {
    let space = Space::new(&[(M, rows), (H, 2), (N, d)]);
    let mut comp = ProblemComposition::new(space);
    let mut input_spec = ValueSpec::input(vec![M, H, N], F32);
    input_spec.role_dimension = Some(H);
    let both = comp.add_input(input_spec);
    let out = comp.map(
        vec![both],
        ExprTree::swiglu_paired(H),
        ValueSpec::intermediate(vec![M, N], F32),
    );
    comp.mark_output(out);
    comp
}

fn rms_norm_problem(rows: usize, d: usize, eps: f32) -> ProblemComposition {
    let space = Space::new(&[(M, rows), (K, d)]);
    let mut comp = ProblemComposition::new(space);
    let x = comp.add_input(ValueSpec::input(vec![M, K], F32));
    let w = comp.add_input(ValueSpec::input(vec![K], F32));
    let sq = comp.map(
        vec![x],
        ExprTree::square(),
        ValueSpec::intermediate(vec![M, K], F32),
    );
    let sum_sq = comp.reduce(ReductionAlgebra::Scalar(Monoid::Sum), vec![K], sq, F32);
    let out = comp.map(
        vec![x, sum_sq, w],
        ExprTree::rms_norm_scale(1.0 / (d as f32), eps),
        ValueSpec::intermediate(vec![M, K], F32),
    );
    comp.mark_output(out);
    comp
}

#[test]
fn planner_covers_all_hardware_presets_including_featureless_floor() {
    let catalog = MicrokernelCatalog::standard();
    let presets: &[(&str, Hardware)] = &[
        ("rtx_pro_6000", devices::rtx_pro_6000()),
        ("h100", devices::h100()),
        ("m2_pro", devices::m2_pro()),
        ("strix_halo", devices::strix_halo()),
        ("cdna_wave64", devices::cdna_wave64()),
        ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
        ("cpu_12", devices::cpu_12()),
        (
            "lacking_every_feature",
            devices::lacking_every_feature(devices::rtx_pro_6000()),
        ),
    ];

    let mm = matmul_problem(37, 29, 41);
    let swiglu = swiglu_paired_problem(17, 23);
    let rms = rms_norm_problem(13, 31, 1e-5);

    for (name, hw) in presets {
        for (op_name, problem) in [("matmul", &mm), ("swiglu", &swiglu), ("rms_norm", &rms)] {
            let plans = plan_candidates(hw, problem, &catalog);
            assert!(
                !plans.is_empty(),
                "device {name} must produce at least the UnitRoutine floor for {op_name}"
            );
            assert!(
                plans
                    .iter()
                    .any(|p| p.launches.iter().all(|l| l.scope == Scope::Unit)),
                "device {name} must retain UnitRoutine floor for {op_name}"
            );
        }
    }
}

#[test]
fn gpu_relayout_matches_reference_at_non_pow2_shape() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let shape = [17usize, 23usize];
    let data = deterministic_f32(shape[0] * shape[1], 11);
    let src = upload_f32(&client, &shape, &data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, shape.to_vec().into(), F32);

    Relayout::run(&client, &hw, src, dst, &Strategy::Heuristic)
        .expect("Relayout launch succeeds");

    let actual = download_f32(&client, &handle);
    let expected: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
    assert_close(&actual, &expected, 1e-6, 1e-6, "relayout");
}

#[test]
fn gpu_swiglu_paired_matches_reference_at_non_pow2_shape() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, d) = (17usize, 23usize);
    let problem = swiglu_paired_problem(rows, d);

    let data = deterministic_f32(rows * 2 * d, 22);
    let ref_inputs = vec![HostTensor::new(
        vec![M, H, N],
        vec![rows, 2, d],
        data.iter().map(|&v| f64::from(v)).collect(),
    )];
    let ref_outs = CompositionReference::eval(&problem, &ref_inputs, &[])
        .expect("reference eval succeeds");

    let src = upload_f32(&client, &[rows, 2, d], &data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![rows, d].into(), F32);

    let op = ComposedOp::<()>::new(problem).expect("valid SwiGLU composition");
    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![src], vec![dst]),
    )
    .expect("SwiGLU launch succeeds");

    let actual = download_f32(&client, &handle);
    assert_close(&actual, &ref_outs[0].data, 1e-4, 1e-4, "swiglu_paired");
}

#[test]
fn gpu_matmul_matches_reference_across_unit_plane_and_cube_routines() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (m, k, n) = (17usize, 23usize, 19usize);
    let problem = matmul_problem(m, k, n);

    let lhs_data = deterministic_f32(m * k, 33);
    let rhs_data = deterministic_f32(k * n, 44);
    let ref_inputs = vec![
        HostTensor::new(
            vec![M, K],
            vec![m, k],
            lhs_data.iter().map(|&v| f64::from(v)).collect(),
        ),
        HostTensor::new(
            vec![K, N],
            vec![k, n],
            rhs_data.iter().map(|&v| f64::from(v)).collect(),
        ),
    ];
    let ref_outs = CompositionReference::eval(&problem, &ref_inputs, &[])
        .expect("reference eval succeeds");

    let op = ComposedOp::<()>::new(problem).expect("valid Matmul composition");
    let candidates = op
        .candidates(&hw, &Strategy::Heuristic)
        .expect("candidates prepared");

    let lhs = upload_f32(&client, &[m, k], &lhs_data);
    let rhs = upload_f32(&client, &[k, n], &rhs_data);

    let mut tested_scopes = Vec::new();
    for scope in [Scope::Unit, Scope::Plane, Scope::Cube] {
        if let Some(cand) = candidates
            .iter()
            .find(|c| c.plan().launches.len() == 1 && c.plan().launches[0].scope == scope)
        {
            let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![m, n].into(), F32);
            cand.launch(
                &client,
                &GraphInputs::new(vec![lhs.clone(), rhs.clone()], vec![dst]),
            )
            .expect("matmul launch succeeds");
            let actual = download_f32(&client, &handle);
            assert_close(
                &actual,
                &ref_outs[0].data,
                1e-3,
                1e-3,
                &format!("matmul_{scope:?}"),
            );
            tested_scopes.push(scope);
        }
    }
    assert!(
        tested_scopes.contains(&Scope::Unit),
        "UnitRoutine must execute"
    );
}

#[test]
fn gpu_fused_matmul_plus_swiglu_epilogue_via_composed_sink_matches_reference() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (m, k, d) = (13usize, 19usize, 11usize);

    // Producer: gate_up[M, H, N] = x[M, K] @ w_gate_up[K, H, N]
    let space = Space::new(&[(M, m), (K, k), (H, 2), (N, d)]);
    let mut producer = ProblemComposition::new(space.clone());
    let x = producer.add_input(ValueSpec::input(vec![M, K], F32));
    let mut w_spec = ValueSpec::input(vec![K, H, N], F32);
    w_spec.role_dimension = Some(H);
    let w = producer.add_input(w_spec);
    let gate_up = producer.contract(Semiring::SumProd, vec![K], x, w, F32);
    producer.mark_output(gate_up);

    // Epilogue sink: silu(gate_up[.., 0, ..]) * gate_up[.., 1, ..]
    let epilogue = swiglu_paired_problem(m, d);
    let sink = ComposedSink::new(epilogue, cubek_compose::ValueId(0)).expect("valid sink");
    let fused = sink
        .splice_onto(&producer, gate_up)
        .expect("splicing SwiGLU onto Contract succeeds");

    let x_data = deterministic_f32(m * k, 55);
    let w_data = deterministic_f32(k * 2 * d, 66);
    let ref_inputs = vec![
        HostTensor::new(
            vec![M, K],
            vec![m, k],
            x_data.iter().map(|&v| f64::from(v)).collect(),
        ),
        HostTensor::new(
            vec![K, H, N],
            vec![k, 2, d],
            w_data.iter().map(|&v| f64::from(v)).collect(),
        ),
    ];
    let ref_outs = CompositionReference::eval(&fused, &ref_inputs, &[])
        .expect("reference eval succeeds");

    let x_gpu = upload_f32(&client, &[m, k], &x_data);
    let w_gpu = upload_f32(&client, &[k, 2, d], &w_data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![m, d].into(), F32);

    let op = ComposedOp::<()>::new(fused).expect("valid fused SwiGLU FFN");
    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![x_gpu, w_gpu], vec![dst]),
    )
    .expect("fused SwiGLU FFN launch succeeds");

    let actual = download_f32(&client, &handle);
    assert_close(&actual, &ref_outs[0].data, 1e-3, 1e-3, "fused_swiglu_ffn");
}

#[test]
fn gpu_fused_rms_norm_matches_reference_at_non_pow2_shape() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, d) = (17usize, 23usize);
    let eps = 1e-5f32;
    let problem = rms_norm_problem(rows, d, eps);

    let x_data = deterministic_f32(rows * d, 77);
    let w_data = deterministic_f32(d, 88);
    let ref_inputs = vec![
        HostTensor::new(
            vec![M, K],
            vec![rows, d],
            x_data.iter().map(|&v| f64::from(v)).collect(),
        ),
        HostTensor::new(
            vec![K],
            vec![d],
            w_data.iter().map(|&v| f64::from(v)).collect(),
        ),
    ];
    let ref_outs = CompositionReference::eval(&problem, &ref_inputs, &[])
        .expect("reference eval succeeds");

    let x_gpu = upload_f32(&client, &[rows, d], &x_data);
    let w_gpu = upload_f32(&client, &[d], &w_data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![rows, d].into(), F32);

    let op = ComposedOp::<()>::new(problem).expect("valid RMSNorm composition");
    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![x_gpu, w_gpu], vec![dst]),
    )
    .expect("RMSNorm launch succeeds");

    let actual = download_f32(&client, &handle);
    assert_close(&actual, &ref_outs[0].data, 1e-3, 1e-3, "fused_rms_norm");
}

#[test]
fn gpu_prefix_scan_matches_reference_at_non_pow2_shape() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let (rows, cols) = (7usize, 19usize);
    let space = Space::new(&[(M, rows), (K, cols)]);
    let mut comp = ProblemComposition::new(space);
    let x = comp.add_input(ValueSpec::input(vec![M, K], F32));
    let out = comp.scan(ReductionAlgebra::Scalar(Monoid::Sum), K, true, x, F32);
    comp.mark_output(out);

    let x_data = deterministic_f32(rows * cols, 99);
    let ref_inputs = vec![HostTensor::new(
        vec![M, K],
        vec![rows, cols],
        x_data.iter().map(|&v| f64::from(v)).collect(),
    )];
    let ref_outs = CompositionReference::eval(&comp, &ref_inputs, &[])
        .expect("reference eval succeeds");

    let x_gpu = upload_f32(&client, &[rows, cols], &x_data);
    let (handle, dst) = PlainTensor::empty_contiguous(&client, vec![rows, cols].into(), F32);

    let op = ComposedOp::<()>::new(comp).expect("valid Scan composition");
    op.launch(
        &client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(vec![x_gpu], vec![dst]),
    )
    .expect("Scan launch succeeds");

    let actual = download_f32(&client, &handle);
    assert_close(&actual, &ref_outs[0].data, 1e-3, 1e-3, "inclusive_scan");
}
