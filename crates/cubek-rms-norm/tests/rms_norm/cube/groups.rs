//! Cube-groups RMS-norm floor candidates: a row per unit group.

use cubecl::zspace::shape;
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_rms_norm::kernels::{RmsNormCall, RmsNormCandidate};
use cubek_std::Hardware;
use cubek_test_utils::{ScopeChecker, TestInput};

use crate::rms_norm::{Declines, EPSILON, F32, RmsNorm};

#[test]
fn cube_groups_routine_matches_the_reference() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let rms_norm = RmsNorm::new(Declines::Never);
    rms_norm.check(RmsNorm::cases(RmsNormCandidate::list_cube_groups(&hw)));
}

#[test]
fn no_rows_launch_nothing() {
    let client = cubecl::test_device().client();
    let candidate = RmsNormCandidate::floor(&Hardware::from_client(&client));
    let tensor = |values: Vec<f32>, shape| {
        PlainTensor::from_handle(
            TestInput::builder(client.clone(), shape)
                .dtype(F32)
                .custom(values)
                .generate_without_host_data(),
        )
    };
    let call = RmsNormCall {
        client: client.clone(),
        input: tensor(Vec::new(), shape![0, 128]),
        weight: tensor(vec![1.0; 128], shape![128]),
        epsilon: EPSILON,
    };
    let out = candidate
        .launch(&call)
        .unwrap_or_else(|why| panic!("the floor refused no rows: {why:?}"));
    assert_eq!(out.shape().num_elements(), 0);
}
