//! Indexed matmul integration tests: `MatmulIndexTable::RunOfK` (variable-length K runs per
//! batch) and the public `Matmul::execute_indexed` entry point.

use core::num::NonZeroUsize;

use cubecl::{
    ir::{ElemType, FloatKind},
    zspace::Shape,
};
use cubek_matmul::{
    Matmul, MatmulError, MatmulIndexTable, MatmulKernel, MatmulStrategy, PlainTensor, RowGroups,
    StoredTensor,
};
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, HostMatmul, TestOutcome, ValidationResult,
    assert_equals_approx,
};

use crate::tiled::upload;

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Variable-length runs along `K` (including an empty run and non-power-of-two bounds) routed
/// through `Matmul::execute_indexed` and `MatmulIndexTable::RunOfK`.
#[test]
fn run_of_k_indexed_matmul_matches_host_or_declines() {
    let client = cubecl::test_device().client();
    let (m, n, total_k) = (5, 7, 19);
    // Batches: [0..4), [4..4) empty, [4..11), [11..19).
    let ends: [u32; 4] = [4, 4, 11, 19];
    let batches = ends.len();

    let lhs_vals: Vec<f32> = (0..m * total_k)
        .map(|i| ((i * 17 + 3) % 19) as f32 * 0.125 - 1.0)
        .collect();
    let rhs_vals: Vec<f32> = (0..total_k * n)
        .map(|i| ((i * 13 + 5) % 17) as f32 * 0.125 - 1.0)
        .collect();

    let lhs = StoredTensor::plain(upload(&client, &[m, total_k], &lhs_vals));
    let rhs = StoredTensor::plain(upload(&client, &[total_k, n], &rhs_vals));
    let (out_handle, out) = PlainTensor::empty_contiguous(&client, [batches, m, n].into(), F32);
    let table = MatmulIndexTable::RunOfK {
        ends: upload(&client, &[batches], &ends),
    };

    let result =
        Matmul::new(MatmulStrategy::Heuristic).execute_indexed(&client, lhs, rhs, table, out);
    match result {
        Ok(()) => {
            let mut expected = vec![0.0f32; batches * m * n];
            let mut start = 0usize;
            for (b, &end) in ends.iter().enumerate() {
                let end = end as usize;
                for row in 0..m {
                    for col in 0..n {
                        let sum: f32 = (start..end)
                            .map(|k| lhs_vals[row * total_k + k] * rhs_vals[k * n + col])
                            .sum();
                        expected[(b * m + row) * n + col] = sum;
                    }
                }
                start = end;
            }
            let expected =
                HostData::row_major(HostDataVec::F32(expected), Shape::new([batches, m, n]));
            let actual = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
            assert_equals_approx(&actual, &expected, 1e-4)
                .as_test_outcome()
                .enforce();
        }
        Err(MatmulError::Declined(decline)) if decline.is_broken() => {
            panic!("RunOfK execute_indexed broken: {decline}");
        }
        Err(err) => {
            let reason = format!("RunOfK execute_indexed declined: {err}");
            TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        }
    }
}

/// Routed per-batch slab lookup through `Matmul::execute_indexed` on a float stack, including an
/// out-of-range slab entry that sums to zero.
#[test]
fn execute_indexed_slab_routed_matches_host_or_declines() {
    let client = cubecl::test_device().client();
    let (slabs, m, n, k) = (3, 3, 11, 13);
    let entries: [u32; 4] = [2, 0, 1, slabs as u32];
    let batches = entries.len();

    let lhs_vals: Vec<f32> = (0..batches * m * k)
        .map(|i| ((i * 23 + 7) % 19) as f32 * 0.125 - 1.0)
        .collect();
    let rhs_vals: Vec<f32> = (0..slabs * k * n)
        .map(|i| ((i * 29 + 11) % 23) as f32 * 0.125 - 1.0)
        .collect();

    let lhs = StoredTensor::plain(upload(&client, &[batches, m, k], &lhs_vals));
    let rhs = StoredTensor::plain(upload(&client, &[slabs, k, n], &rhs_vals));
    let (out_handle, out) = PlainTensor::empty_contiguous(&client, [batches, m, n].into(), F32);
    let table = MatmulIndexTable::Slab {
        slabs,
        entries: upload(&client, &[batches], &entries),
        groups: None,
    };

    let result = Matmul::new(MatmulStrategy::Specific(MatmulKernel::UnitRegisters))
        .execute_indexed(&client, lhs, rhs, table, out);
    match result {
        Ok(()) => {
            let mut expected = Vec::with_capacity(batches * m * n);
            for (b, &slab) in entries.iter().enumerate() {
                if (slab as usize) >= slabs {
                    expected.extend(core::iter::repeat_n(0.0f32, m * n));
                    continue;
                }
                let lhs_b = HostData::row_major(
                    HostDataVec::F32(lhs_vals[b * m * k..(b + 1) * m * k].to_vec()),
                    Shape::new([m, k]),
                );
                let rhs_s = HostData::row_major(
                    HostDataVec::F32(
                        rhs_vals[slab as usize * k * n..(slab as usize + 1) * k * n].to_vec(),
                    ),
                    Shape::new([k, n]),
                );
                let HostDataVec::F32(vals) = HostMatmul::evaluate(&lhs_b, &rhs_s, F32, None).data
                else {
                    unreachable!("F32 output");
                };
                expected.extend(vals);
            }
            let expected =
                HostData::row_major(HostDataVec::F32(expected), Shape::new([batches, m, n]));
            let actual = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
            assert_equals_approx(&actual, &expected, 1e-4)
                .as_test_outcome()
                .enforce();
        }
        Err(MatmulError::Declined(decline)) if decline.is_broken() => {
            panic!("slab execute_indexed broken: {decline}");
        }
        Err(err) => {
            let reason = format!("slab execute_indexed declined: {err}");
            TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        }
    }
}

/// Grouped rows through `Matmul::execute_indexed` (with `RowGroups`) on a float stack, verifying
/// that uncovered trailing rows are untouched.
#[test]
fn execute_indexed_grouped_rows_matches_host_or_declines() {
    let client = cubecl::test_device().client();
    let (slabs, n, k, max_rows) = (2, 16, 16, 4);
    let entries: [u32; 3] = [1, 0, 1];
    let ends: [u32; 3] = [0, 3, 5];
    let rows = 7;

    let lhs_vals: Vec<f32> = (0..rows * k)
        .map(|i| ((i * 31 + 1) % 17) as f32 * 0.125 - 1.0)
        .collect();
    let rhs_vals: Vec<f32> = (0..slabs * k * n)
        .map(|i| ((i * 37 + 3) % 19) as f32 * 0.125 - 1.0)
        .collect();

    let lhs = StoredTensor::plain(upload(&client, &[rows, k], &lhs_vals));
    let rhs = StoredTensor::plain(upload(&client, &[slabs, k, n], &rhs_vals));
    let out_handle = cubecl::std::tensor::TensorHandle::new_contiguous(
        Shape::new([rows, n]),
        client.create_from_slice(cubecl::prelude::CubeElement::as_bytes(&vec![
            -42.0f32;
            rows * n
        ])),
        F32,
    );
    let out = PlainTensor::from_handle(out_handle.clone());
    let table = MatmulIndexTable::Slab {
        slabs,
        entries: upload(&client, &[entries.len()], &entries),
        groups: Some(RowGroups {
            ends: upload(&client, &[ends.len()], &ends),
            max_rows: NonZeroUsize::new(max_rows).expect("non-zero"),
            source_rows: None,
        }),
    };

    let result =
        Matmul::new(MatmulStrategy::Heuristic).execute_indexed(&client, lhs, rhs, table, out);
    match result {
        Ok(()) => {
            let actual = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
            let mut start = 0usize;
            for (&end, &slab) in ends.iter().zip(&entries) {
                let end = end as usize;
                for row in start..end {
                    for col in 0..n {
                        let want: f32 = (0..k)
                            .map(|kk| {
                                lhs_vals[row * k + kk]
                                    * rhs_vals[slab as usize * k * n + kk * n + col]
                            })
                            .sum();
                        let got = actual.get_f32(&[row, col]);
                        assert!(
                            (got - want).abs() <= 1e-4,
                            "row {row} col {col}: got {got}, expected {want}"
                        );
                    }
                }
                start = end;
            }
            for row in start..rows {
                for col in 0..n {
                    assert_eq!(
                        actual.get_f32(&[row, col]),
                        -42.0,
                        "uncovered ({row}, {col})"
                    );
                }
            }
        }
        Err(MatmulError::Declined(decline)) if decline.is_broken() => {
            panic!("grouped execute_indexed broken: {decline}");
        }
        Err(err) => {
            let reason = format!("grouped execute_indexed declined: {err}");
            TestOutcome::Validated(ValidationResult::Skipped(reason)).enforce();
        }
    }
}
