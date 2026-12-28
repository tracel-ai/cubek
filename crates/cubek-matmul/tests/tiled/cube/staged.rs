//! The cube staged routines: a cube's planes contract the stages the cube fills, on the matrix
//! instruction the device offers, by the engine the device and the operands choose (the units,
//! the copy engine, the tensor memory accelerator). They differ in whether a plane is set aside to
//! drive the tensor memory accelerator and in who stores the box, and each declines what its
//! engine does not run.

use cubecl::zspace::shape;
use cubek_matmul::kernels::{
    CubeStagedFillerMatmulRoutineSettings, CubeStagedMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutineSettings, CubeStagedWgmmaMatmulRoutineSettings,
};
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Declines, F16, F32, Product, RhsTiles};
use crate::tiled::ByRoutine;

#[test]
fn every_cube_staged_setting_matches_the_host() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedMatmulRoutineSettings::list(staged.hw()),
        &Product::many_rows(),
    ));
}

#[test]
fn every_cube_staged_setting_sums_i32_exactly() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedMatmulRoutineSettings::list(staged.hw()),
        &Product::integers(32),
    ));
}

/// The weight stored in `32 × 32` tiles beside a row-major activation: the same product as the
/// row-major one, each tile read through the binding's tiling.
#[test]
fn the_cube_staged_lead_reads_a_weight_stored_in_tiles() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let products = [F16, F32].map(|element| {
        Product::of(element).m(128).n(256).k(384).rhs_in(RhsTiles {
            n: 32,
            k: 32,
            in_reads: false,
        })
    });
    staged.check(staged.at_lead(
        CubeStagedMatmulRoutineSettings::list(staged.hw()),
        &products,
    ));
}

/// `f16` inputs into an `f32` output: the sum is cast to the output's element as it drains.
#[test]
fn the_cube_staged_lead_writes_a_wider_output() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let product = Product::of(F16).m(64).n(48).k(96).writing(F32);
    staged.check(staged.at_lead(
        CubeStagedMatmulRoutineSettings::list(staged.hw()),
        &[product],
    ));
}

/// An output laid along its rows that the boxes fit exactly, so no edge masks its writes.
#[test]
fn the_cube_staged_lead_writes_an_output_laid_along_its_rows() {
    let staged = ByRoutine::new(Declines::AsItStates);
    let product = Product::of(F16).m(512).n(512).k(64).out_along_m();
    let batched = product.clone().batched(shape![3], shape![3]);
    staged.check(staged.at_lead(
        CubeStagedMatmulRoutineSettings::list(staged.hw()),
        &[product, batched],
    ));
}

/// The stages filled by a plane set aside to drive the tensor memory accelerator.
#[test]
fn every_filler_setting_matches_the_host() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedFillerMatmulRoutineSettings::list(staged.hw()),
        &Product::many_rows(),
    ));
}

/// The box stored by the tensor memory accelerator too.
#[test]
fn every_tma_stored_setting_matches_the_host() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedTmaStoredMatmulRoutineSettings::list(staged.hw()),
        &Product::many_rows(),
    ));
}

/// The stages contracted by plane group MMAs, where the device has them.
#[test]
fn every_wgmma_setting_matches_the_host() {
    let staged = ByRoutine::new(Declines::AsItStates);
    staged.check(staged.at(
        CubeStagedWgmmaMatmulRoutineSettings::list(staged.hw()),
        &Product::many_rows(),
    ));
}

/// Both operands need a conversion. Pin the staged routine so a register fallback cannot pass.
#[test]
fn cube_staged_rounds_both_f32_inputs_to_tf32() {
    use cubecl::prelude::{Scalar, tf32};
    use cubecl::std::tensor::TensorHandle;
    use cubek_matmul::kernels::{
        MatmulReading,
        tensor::{PlainTensor, StoredTensor},
    };
    use cubek_matmul::{Matmul, MatmulKernel};

    let client = cubecl::test_device().client();
    let tf32 = tf32::elem_type_native();
    let features = &client.properties().features.matmul;
    if !features
        .cmma
        .iter()
        .chain(&features.mma)
        .any(|cfg| cfg.a_type == tf32 && cfg.b_type == tf32 && cfg.cd_type == F32)
    {
        return;
    }

    const SIZE: usize = 128;
    let tensor = |handle| {
        PlainTensor::from_handle(TensorHandle::new_contiguous(
            shape![SIZE, SIZE],
            handle,
            F32,
        ))
    };
    let input = |value: f32| {
        let handle = client.create_from_slice(bytemuck::cast_slice(&vec![value; SIZE * SIZE]));
        StoredTensor::plain(tensor(handle))
    };
    let output = client.empty(SIZE * SIZE * size_of::<f32>());
    // Each increment disappears in TF32. Keeping either one changes the F32 product.
    Matmul::new(MatmulKernel::CubeStaged.into())
        .with_reading(MatmulReading::RoundedTf32)
        .execute(
            &client,
            input(1.0 + 1.0 / 4096.0),
            input(2.0 + 1.0 / 4096.0),
            tensor(output.clone()),
        )
        .unwrap();
    let bytes = client.read_one(output).unwrap();
    let actual: &[f32] = bytemuck::cast_slice(&bytes);
    assert!(actual.iter().all(|&value| value == 2.0 * SIZE as f32));
}
