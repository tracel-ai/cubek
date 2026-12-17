//! The hypercube last-arrival routine: every tile's steps of `K` laid end to end and shared between
//! a fixed grid of cubes, the last cube to arrive at a tile writing it.

use cubecl::CubeElement;
use cubek_matmul::Matmul;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{HypercubeLastArrivalMatmulRoutine, MatmulRoutine, MatmulTensors};
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_test_utils::{
    HostData, HostDataType, ScopeChecker, TestOutcome, ValidationResult, assert_equals_approx,
};

use crate::matmul::{Declines, F16, Product};
use crate::tiled::{ByRoutine, used_workspace};

#[test]
fn every_last_arrival_setting_matches_the_host() {
    let last_arrival = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    last_arrival.check(last_arrival.at_every_setting(&Product::many_rows()));
}

#[test]
fn consecutive_launches_reuse_self_resetting_arrival_counters() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let product = Product::of(F16).m(37).n(41).k(128);
    let (lhs, rhs, first_out) = product.tensors(&client);
    let (_, _, second_out) = product.tensors(&client);

    let probe = MatmulTensors::writing_into(
        &client,
        StoredTensor::plain(PlainTensor::from_handle(lhs.clone())),
        StoredTensor::plain(PlainTensor::from_handle(rhs.clone())),
        PlainTensor::from_handle(first_out.clone()),
        HypercubeLastArrivalMatmulRoutine::ROWS_KIND,
    )
    .expect("dense float tensors bind");
    let Some(bytes) = Matmul::workspace_bytes_for_problem(&hw, &probe.problem()) else {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device declines last-arrival workspace".to_string(),
        ))
        .enforce();
        return;
    };
    let workspace = used_workspace(&client, bytes);
    let counter_count = usize::try_from(bytes.arrivals_bytes.div_ceil(size_of::<u32>() as u64))
        .expect("counter count fits in usize");
    let reference = product.reference();
    let tolerance = product.tolerance(&client);

    for out in [first_out, second_out] {
        let tensors = MatmulTensors::writing_into(
            &client,
            StoredTensor::plain(PlainTensor::from_handle(lhs.clone())),
            StoredTensor::plain(PlainTensor::from_handle(rhs.clone())),
            PlainTensor::from_handle(out.clone()),
            HypercubeLastArrivalMatmulRoutine::ROWS_KIND,
        )
        .expect("dense float tensors bind")
        .with_workspace(workspace.clone());
        let Ok((blueprint, grid)) =
            HypercubeLastArrivalMatmulRoutine::prepare_first_served(&hw, &tensors.problem())
        else {
            TestOutcome::Validated(ValidationResult::Skipped(
                "device declines last-arrival matmul".to_string(),
            ))
            .enforce();
            return;
        };
        HypercubeLastArrivalMatmulRoutine::dispatch_into_buffer(&tensors, blueprint, grid)
            .expect("prepared launch dispatches");

        let read_arrivals = client
            .read_one(workspace.arrivals.clone())
            .expect("arrival counters read back");
        assert_eq!(
            u32::from_bytes(&read_arrivals)[..counter_count],
            vec![0u32; counter_count],
            "arrival counters must reset to zero after launch"
        );
        let actual = HostData::from_tensor_handle(&client, out, HostDataType::F32);
        TestOutcome::Validated(assert_equals_approx(&actual, &reference, tolerance)).enforce();
    }
}
