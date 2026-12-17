//! The tile-DSL strategies a caller of [`launch_ref`](cubek_matmul::launch::launch_ref) names, as
//! burn reaches them: `Cmma` runs the cube staged routine, `CpuGemm` the unit registers one.

use cubecl::zspace::shape;
use cubek_matmul::MatmulRoutineSettings;
use cubek_matmul::kernels::{CubeStagedMatmulRoutineSettings, UnitRegistersMatmulRoutineSettings};
use cubek_test_utils::ScopeChecker;

use crate::matmul::{ByStrategy, Declines, F16, F32, Product, RhsTiles};

/// `Cmma` where the device offers a matrix instruction: square in both elements, a rectangle,
/// batches, an lhs laid along `m`, a weight stored in tiles, and a wider output.
#[test]
fn cmma_matches_the_host() {
    let cmma = ByStrategy::new(
        MatmulRoutineSettings::CubeStaged(CubeStagedMatmulRoutineSettings::DEFAULT),
        Declines::AsItStates,
    );
    cmma.check([
        Product::of(F32).m(256).n(256).k(256),
        Product::of(F16).m(256).n(256).k(256),
        Product::of(F32).m(64).n(128).k(32),
        Product::of(F32)
            .m(64)
            .n(64)
            .k(64)
            .batched(shape![3], shape![3]),
        Product::of(F16).m(256).n(128).k(64).lhs_along_m(),
        Product::of(F16).m(128).n(256).k(384).rhs_in(RhsTiles {
            n: 32,
            k: 32,
            in_reads: false,
        }),
        Product::of(F16).m(64).n(48).k(96).writing(F32),
    ]);
}

/// `CpuGemm` on any device: a wider output, and a batch the rhs broadcasts.
#[test]
fn cpu_gemm_matches_the_host() {
    let cpu_gemm = ByStrategy::new(
        MatmulRoutineSettings::UnitRegisters(UnitRegistersMatmulRoutineSettings::DEFAULT),
        Declines::Never,
    );
    cpu_gemm.check([
        Product::of(F16).m(64).n(48).k(96).writing(F32),
        Product::of(F32)
            .m(16)
            .n(16)
            .k(32)
            .batched(shape![4], shape![1]),
    ]);
}

/// Caller-explicit `MatmulReading::RoundedTf32` on an `f32` product: skips cleanly when the device
/// lacks TF32 matrix instructions, fails on `Decline::Broken`, and matches the host on inputs
/// representable exactly in TF32 (eighths) as well as seeded inputs within TF32 rounding error.
#[test]
fn rounded_tf32_reading_matches_host_or_skips() {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::{
        Matmul, MatmulError, MatmulKernel, MatmulReading, MatmulStrategy, PlainTensor, StoredTensor,
    };
    use cubek_test_utils::{
        HostData, HostDataType, TestOutcome, ValidationResult, assert_equals_approx,
    };

    let client = cubecl::test_device().client();
    let tf32 = ElemType::Float(FloatKind::TF32);
    let has_tf32 = client
        .properties()
        .features
        .matmul
        .cmma
        .iter()
        .any(|cfg| cfg.a_type == tf32 && cfg.b_type == tf32);
    if !has_tf32 {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device does not advertise TF32 matrix instructions".into(),
        ))
        .enforce();
        return;
    }

    for (product, tol) in [
        (Product::of(F32).m(64).n(48).k(64).in_eighths(), 1e-4),
        (Product::of(F32).m(37).n(41).k(53), 1e-1),
    ] {
        let (lhs, rhs, out) = product.tensors(&client);
        let result = Matmul::new(MatmulStrategy::Specific(MatmulKernel::CubeStaged))
            .with_reading(MatmulReading::RoundedTf32)
            .execute(
                &client,
                StoredTensor::plain(PlainTensor::from_handle(lhs)),
                StoredTensor::plain(PlainTensor::from_handle(rhs)),
                PlainTensor::from_handle(out.clone()),
            );
        match result {
            Ok(()) => {
                let actual = HostData::from_tensor_handle(&client, out, HostDataType::F32);
                assert_equals_approx(&actual, &product.reference(), tol)
                    .as_test_outcome()
                    .enforce();
            }
            Err(MatmulError::Declined(decline)) if decline.is_broken() => {
                panic!("RoundedTf32 broken on {product:?}: {decline}");
            }
            Err(err) => {
                TestOutcome::Validated(ValidationResult::Skipped(format!(
                    "RoundedTf32 declined on {product:?}: {err}"
                )))
                .enforce();
            }
        }
    }
}

/// `MatmulKernel::BlockScaledTensorCores` on two packed inputs (NVFP4, MXFP4, MXFP8), including a
/// non-power-of-two shape: skips cleanly on devices without block-scaled MMA, fails on
/// `Decline::Broken`, and matches the host on hardware that serves it.
#[test]
fn block_scaled_tensor_cores_matches_host_or_skips() {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::{Matmul, MatmulError, MatmulKernel, MatmulStrategy, PlainTensor};
    use cubek_microkernel::matmul::MatmulOperand;
    use cubek_test_utils::{
        HostData, HostDataType, HostDataVec, HostMatmul, TestOutcome, ValidationResult,
        assert_equals_approx,
    };

    use crate::tiled::packed::{PackedFormat, PackedSlabs, PackedSlabsSpec};

    let client = cubecl::test_device().client();
    let bf16 = ElemType::Float(FloatKind::BF16);
    let f32_elem = ElemType::Float(FloatKind::F32);

    for format in [
        PackedFormat::Nvfp4,
        PackedFormat::Mxfp4,
        PackedFormat::Mxfp8,
    ] {
        for (m, n, k) in [(64, 128, 512), (33, 96, 512)] {
            let lhs_spec = PackedSlabsSpec {
                format,
                operand: MatmulOperand::Lhs,
                slabs: 1,
                rows: m,
                k,
                seed: 1,
            };
            let rhs_spec = PackedSlabsSpec {
                format,
                operand: MatmulOperand::Rhs,
                slabs: 1,
                rows: n,
                k,
                seed: 2,
            };
            let lhs = PackedSlabs::new(&client, lhs_spec).matrix();
            let rhs = PackedSlabs::new(&client, rhs_spec).matrix();
            let (out_handle, out) = PlainTensor::empty_contiguous(&client, shape![m, n], bf16);

            let result = Matmul::new(MatmulStrategy::Specific(
                MatmulKernel::BlockScaledTensorCores,
            ))
            .execute(&client, lhs, rhs, out);
            match result {
                Ok(()) => {
                    let lhs_deq = lhs_spec.dequantized();
                    let rhs_deq = rhs_spec.dequantized();
                    let lhs_vals: Vec<f32> = (0..m)
                        .flat_map(|r| {
                            let l = &lhs_deq;
                            (0..k).map(move |kk| l.cell(0, kk, r))
                        })
                        .collect();
                    let rhs_vals: Vec<f32> = (0..k)
                        .flat_map(|kk| {
                            let r = &rhs_deq;
                            (0..n).map(move |c| r.cell(0, kk, c))
                        })
                        .collect();
                    let expected = HostMatmul::evaluate(
                        &HostData::row_major(HostDataVec::F32(lhs_vals), shape![m, k]),
                        &HostData::row_major(HostDataVec::F32(rhs_vals), shape![k, n]),
                        f32_elem,
                        None,
                    );
                    let actual =
                        HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
                    assert_equals_approx(&actual, &expected, 2e-2)
                        .as_test_outcome()
                        .enforce();
                }
                Err(MatmulError::Declined(decline)) if decline.is_broken() => {
                    panic!("BlockScaledTensorCores broken for {format:?} {m}x{n}x{k}: {decline}");
                }
                Err(err) => {
                    TestOutcome::Validated(ValidationResult::Skipped(format!(
                        "BlockScaledTensorCores declined for {format:?} {m}x{n}x{k}: {err}"
                    )))
                    .enforce();
                }
            }
        }
    }
}
