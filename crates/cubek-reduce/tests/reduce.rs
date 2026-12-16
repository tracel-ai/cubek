//! End-to-end Metal GPU tests verifying `cubek-reduce` across reduction algebras, axes, keepdim
//! and squeezed outputs, rank-1 full reductions, and non-power-of-two shapes in `f32` and `f16`.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Dimension;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubek_compose::{CompositionReference, HostTensor, Strategy};
use cubek_reduce::{REDUCE_SHAPE_MISMATCH, Reduce, ReduceOp, ReduceProblem};
use cubek_std::tensor::PlainTensor;
use half::f16;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);

fn gen_data(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit - 0.5) * scale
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

fn download_f16(client: &Client, handle: &cubecl::std::tensor::TensorHandle) -> Vec<f32> {
    let bytes = client
        .read_one(handle.handle.clone())
        .expect("GPU read_one succeeds");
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
fn reduce_all_algebras_match_reference_across_axes() {
    let client = cubecl::test_device().client();
    let shape = vec![3, 7, 13];
    let raw = gen_data(3 * 7 * 13, 17, 1.5);
    let in_dims: Vec<Dimension> = (0..shape.len()).map(|i| Dimension(i as u8)).collect();

    let ops = [
        ReduceOp::Sum,
        ReduceOp::Prod,
        ReduceOp::Mean,
        ReduceOp::Max,
        ReduceOp::Min,
        ReduceOp::MaxAbs,
        ReduceOp::SumOfSquares,
        ReduceOp::ArgMax,
        ReduceOp::ArgMin,
        ReduceOp::WelfordVariance,
        ReduceOp::LogSumExp,
    ];

    for axis in 0..shape.len() {
        let mut out_shape = shape.clone();
        out_shape.remove(axis);
        for op in ops {
            let problem = ReduceProblem {
                shape: shape.clone(),
                axis,
                op,
                in_elem: F32,
                out_elem: F32,
            };
            let ref_outs = CompositionReference::eval(
                &problem.composition(),
                &[HostTensor::from_data(
                    in_dims.clone(),
                    shape.clone(),
                    raw.iter().map(|&v| f64::from(v)).collect(),
                )],
                &[],
            )
            .expect("reference reduce succeeds");

            let x_gpu = upload_f32(&client, &shape, &raw);
            let (out_h, out_p) = PlainTensor::empty_contiguous(&client, out_shape.clone().into(), F32);

            Reduce::new(Strategy::Heuristic)
                .execute(&client, x_gpu, out_p, axis, op)
                .unwrap_or_else(|e| panic!("reduce {op:?} axis={axis} failed: {e}"));

            let actual = download_f32(&client, &out_h);
            assert_close(&actual, &ref_outs[0].data, 1e-3, &format!("{op:?}_axis{axis}"));
        }
    }
}

#[test]
fn reduce_keepdim_rank1_boolean_and_f16() {
    let client = cubecl::test_device().client();

    // Keepdim + f16 Sum/Mean on non-power-of-two shape
    let shape = vec![5, 37];
    let raw = gen_data(5 * 37, 99, 2.0);
    let rounded: Vec<f64> = raw
        .iter()
        .map(|&v| f64::from(f16::from_f32(v).to_f32()))
        .collect();
    let problem = ReduceProblem {
        shape: shape.clone(),
        axis: 1,
        op: ReduceOp::Mean,
        in_elem: F16,
        out_elem: F16,
    };
    let ref_outs = CompositionReference::eval(
        &problem.composition(),
        &[HostTensor::from_data(
            vec![Dimension(0), Dimension(1)],
            shape.clone(),
            rounded,
        )],
        &[],
    )
    .expect("reference f16 mean succeeds");

    let x_gpu = upload_f16(&client, &shape, &raw);
    let (out_h, out_p) = PlainTensor::empty_contiguous(&client, vec![5, 1].into(), F16);
    Reduce::new(Strategy::Heuristic)
        .execute(&client, x_gpu, out_p, 1, ReduceOp::Mean)
        .expect("keepdim f16 mean succeeds");
    assert_close(&download_f16(&client, &out_h), &ref_outs[0].data, 2e-2, "f16_keepdim_mean");

    // Rank-1 full reduction
    let v = gen_data(19, 123, 2.0);
    let expected_sum: f64 = v.iter().map(|&x| f64::from(x)).sum();
    let x1 = upload_f32(&client, &[19], &v);
    let (out1_h, out1_p) = PlainTensor::empty_contiguous(&client, vec![1].into(), F32);
    Reduce::new(Strategy::Heuristic)
        .execute(&client, x1, out1_p, 0, ReduceOp::Sum)
        .expect("rank-1 sum succeeds");
    assert_close(&download_f32(&client, &out1_h), &[expected_sum], 1e-4, "rank1_sum");

    // Any / All boolean reductions
    let flags = vec![0.0f32, 0.0, 0.0, 1.0, 0.0, 2.0, 3.0, 4.0, 5.0];
    let xf = upload_f32(&client, &[3, 3], &flags);
    let (any_h, any_p) = PlainTensor::empty_contiguous(&client, vec![3].into(), F32);
    Reduce::new(Strategy::Heuristic)
        .execute(&client, xf.clone(), any_p, 1, ReduceOp::Any)
        .expect("any succeeds");
    assert_close(&download_f32(&client, &any_h), &[0.0, 1.0, 1.0], 1e-5, "any");

    let (all_h, all_p) = PlainTensor::empty_contiguous(&client, vec![3].into(), F32);
    Reduce::new(Strategy::Heuristic)
        .execute(&client, xf, all_p, 1, ReduceOp::All)
        .expect("all succeeds");
    assert_close(&download_f32(&client, &all_h), &[0.0, 0.0, 1.0], 1e-5, "all");
}

#[test]
fn reduce_declines_invalid_axis_or_shape() {
    let client = cubecl::test_device().client();
    let (_, x) = PlainTensor::empty_contiguous(&client, vec![4, 8].into(), F32);
    let (_, bad_out) = PlainTensor::empty_contiguous(&client, vec![3].into(), F32);
    assert_eq!(
        Reduce::new(Strategy::Heuristic).execute(&client, x.clone(), bad_out.clone(), 1, ReduceOp::Sum),
        Err(REDUCE_SHAPE_MISMATCH)
    );
    assert_eq!(
        Reduce::new(Strategy::Heuristic).execute(&client, x, bad_out, 5, ReduceOp::Sum),
        Err(REDUCE_SHAPE_MISMATCH)
    );
}
