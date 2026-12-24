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

/// Caller-explicit `MatmulReading::RoundedTf32` on a non-power-of-two `f32` product: skips
/// cleanly when the device lacks TF32 matrix instructions, fails on `Decline::Broken`, and matches
/// the host within TF32 rounding error.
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
    let features = &client.properties().features.matmul;
    let has_tf32 = features
        .cmma
        .iter()
        .chain(&features.mma)
        .any(|cfg| cfg.a_type == tf32 && cfg.b_type == tf32 && cfg.cd_type == F32);
    if !has_tf32 {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device does not advertise TF32 matrix instructions".into(),
        ))
        .enforce();
        return;
    }

    let product = Product::of(F32).m(37).n(41).k(53);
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
            assert_equals_approx(&actual, &product.reference(), 1e-1)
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

/// `MatmulKernel::BlockScaledTensorCores` dispatch on two packed NVFP4 inputs: skips cleanly on
/// devices without block-scaled MMA, fails on `Decline::Broken`, and matches the host on hardware
/// that serves it.
#[test]
fn block_scaled_tensor_cores_matches_host_or_skips() {
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::{Matmul, MatmulError, MatmulKernel, MatmulStrategy, PlainTensor};
    use cubek_test_utils::{
        HostData, HostDataType, TestOutcome, ValidationResult, assert_equals_approx,
    };

    use crate::tiled::RoutineProduct;
    use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

    let client = cubecl::test_device().client();
    let bf16 = ElemType::Float(FloatKind::BF16);
    let (m, n, k) = (33, 96, 512);
    let product = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Nvfp4,
            seed: 1,
        },
        Stored::Packed {
            format: PackedFormat::Nvfp4,
            seed: 2,
        },
    )
    .m(m)
    .n(n)
    .k(k);
    let (lhs, rhs) = product.operands(&client);
    let (out_handle, out) = PlainTensor::empty_contiguous(&client, shape![m, n], bf16);

    let result = Matmul::new(MatmulStrategy::Specific(
        MatmulKernel::BlockScaledTensorCores,
    ))
    .execute(&client, lhs, rhs, out);
    match result {
        Ok(()) => {
            let actual = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
            assert_equals_approx(&actual, &product.reference(), product.tolerance())
                .as_test_outcome()
                .enforce();
        }
        Err(MatmulError::Declined(decline)) if decline.is_broken() => {
            panic!("BlockScaledTensorCores broken for {product:?}: {decline}");
        }
        Err(err) => {
            TestOutcome::Validated(ValidationResult::Skipped(format!(
                "BlockScaledTensorCores declined for {product:?}: {err}"
            )))
            .enforce();
        }
    }
}

/// On a device with no matrix instruction, the rule-based choice multiplies two inputs of 8-bit
/// integers as they are stored: it is given no dequantizer. Skipped where the device has one, since
/// the inputs are then decoded for it.
#[test]
fn the_heuristic_multiplies_two_integer_inputs_undecoded() {
    use cubek_matmul::{Matmul, MatmulStrategy, PlainTensor};
    use cubek_std::Hardware;
    use cubek_test_utils::{
        HostData, HostDataType, TestOutcome, ValidationResult, assert_equals_approx,
    };

    use crate::tiled::RoutineProduct;
    use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

    let client = cubecl::test_device().client();
    if Hardware::from_client(&client).offers_matrix_instruction() {
        TestOutcome::Validated(ValidationResult::Skipped(
            "the device has a matrix instruction".into(),
        ))
        .enforce();
        return;
    }
    let (m, n, k) = (33, 77, 96);
    let [lhs, rhs] = [1, 2].map(|seed| Stored::Packed {
        format: PackedFormat::Q8,
        seed,
    });
    let product = PackedProduct::of(lhs, rhs).m(m).n(n).k(k);
    let (lhs, rhs) = product.operands(&client);
    let (out_handle, out) = PlainTensor::empty_contiguous(&client, shape![m, n], F32);

    Matmul::new(MatmulStrategy::Heuristic)
        .execute(&client, lhs, rhs, out)
        .expect("the staged integer routine serves the product");
    let actual = HostData::from_tensor_handle(&client, out_handle, HostDataType::F32);
    assert_equals_approx(&actual, &product.reference(), product.tolerance())
        .as_test_outcome()
        .enforce();
}
