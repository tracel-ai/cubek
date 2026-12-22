//! The hypercube last-arrival routines: every tile's steps of `K` laid end to end and shared
//! between a fixed grid of cubes, the last cube to arrive at a tile writing it.

use core::num::NonZeroUsize;

use cubecl::CubeElement;
use cubek_matmul::Matmul;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    HypercubeLastArrivalMatmulRoutine, HypercubeShuffleLastArrivalMatmulRoutine,
    HypercubeShuffleLastArrivalMatmulRoutineSettings, MatmulRoutine, MatmulTensors,
};
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::PlaneFragmentRowsAlong;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::routine::Routine;
use cubek_test_utils::{
    HostData, HostDataType, ScopeChecker, TestOutcome, ValidationResult, assert_equals_approx,
};

use crate::matmul::{Declines, F16, Product, skip_unless_matrix_instruction};
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};
use crate::tiled::{ByRoutine, RoutineProduct, used_workspace};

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

/// Cross-cube Stream-K [`HypercubeShuffleLastArrivalMatmulRoutine`] matches the `f64` host
/// reference on tile-ordered NVFP4 weights across `M ∈ {1, 8, 16, 25, 32}` (`F16` and `BF16`),
/// shapes exercising `holders == 1`, `holders == 2`, and `holders >= 3`, and two consecutive
/// launches verifying zero arrival-counter drift.
#[test]
fn hypercube_shuffle_last_arrival_matches_the_host_on_nvfp4_tiles() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    if !HypercubeShuffleLastArrivalMatmulRoutine::runs_on(&hw)
        || HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&hw).is_empty()
    {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device declines hypercube shuffle last-arrival".to_string(),
        ))
        .enforce();
        return;
    }

    let weight = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed: 11,
        roles: ColumnRoles::Single,
    };
    let setting = |along_m, along_n, depth, planes, rows_along, cpw| {
        HypercubeShuffleLastArrivalMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                along_m, along_n, depth, planes, rows_along,
            ),
            cubes_per_worker: NonZeroUsize::new(cpw).expect("non-zero cubes per worker"),
        }
    };

    // 1. Cross-cube splits (`holders >= 3` on N = 64, K = 2048; mixed `holders == 1` and
    //    `holders == 2` on N = 5120, K = 512) across M ∈ {1, 8, 16, 25, 32} and F16/BF16.
    let routine = ByRoutine::new(
        HypercubeShuffleLastArrivalMatmulRoutine,
        Declines::AsItStates,
    );
    let products_1_8_16: Vec<PackedProduct> = [Stored::F16, Stored::Bf16]
        .into_iter()
        .flat_map(|lhs| {
            [(1, 64, 2048), (8, 5120, 512), (16, 256, 1024)]
                .into_iter()
                .map(move |(m, n, k)| PackedProduct::of(lhs, weight).m(m).n(n).k(k))
        })
        .collect();
    let settings_1_8_16 = [
        setting(1, 2, 8, 2, PlaneFragmentRowsAlong::M, 1),
        setting(1, 2, 8, 2, PlaneFragmentRowsAlong::M, 2),
        setting(1, 4, 8, 2, PlaneFragmentRowsAlong::M, 2),
        setting(1, 2, 8, 4, PlaneFragmentRowsAlong::M, 1),
        setting(1, 1, 8, 2, PlaneFragmentRowsAlong::N, 2),
        setting(2, 1, 8, 2, PlaneFragmentRowsAlong::N, 2),
    ];
    routine.check(routine.at(settings_1_8_16, &products_1_8_16));

    let products_25_32: Vec<PackedProduct> = [Stored::F16, Stored::Bf16]
        .into_iter()
        .flat_map(|lhs| {
            [(25, 64, 2048), (32, 5120, 512)]
                .into_iter()
                .map(move |(m, n, k)| PackedProduct::of(lhs, weight).m(m).n(n).k(k))
        })
        .collect();
    let settings_25_32 = [
        setting(2, 2, 8, 2, PlaneFragmentRowsAlong::M, 1),
        setting(2, 2, 8, 2, PlaneFragmentRowsAlong::M, 2),
        setting(2, 4, 8, 2, PlaneFragmentRowsAlong::M, 2),
        setting(4, 1, 8, 2, PlaneFragmentRowsAlong::N, 2),
    ];
    routine.check(routine.at(settings_25_32, &products_25_32));

    // 2. Two consecutive launches reusing the exact same `MatmulWorkspace`, verifying zero
    //    arrival-counter drift on shapes with `holders == 1`, `holders == 2`, and `holders >= 3`.
    let consecutive_shapes = [
        (
            8usize,
            64usize,
            2048usize,
            setting(1, 2, 8, 2, PlaneFragmentRowsAlong::M, 2),
        ),
        (
            25,
            5120,
            512,
            setting(2, 2, 8, 2, PlaneFragmentRowsAlong::M, 1),
        ),
    ];
    for (m, n, k, chosen) in consecutive_shapes {
        let product = PackedProduct::of(Stored::Bf16, weight).m(m).n(n).k(k);
        let probe = product
            .tensors(&client, HypercubeShuffleLastArrivalMatmulRoutine::ROWS_KIND)
            .expect("packed tensors bind");
        let bytes = HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(
            &hw,
            &probe.problem(),
            &chosen,
        )
        .expect("workspace bytes computed");
        let workspace = used_workspace(&client, bytes);
        let counter_count = usize::try_from(bytes.arrivals_bytes.div_ceil(size_of::<u32>() as u64))
            .expect("counter count fits in usize");
        let reference = product.reference();
        let tolerance = product.tolerance();

        for launch_idx in 0..2 {
            let tensors = product
                .tensors(&client, HypercubeShuffleLastArrivalMatmulRoutine::ROWS_KIND)
                .expect("packed tensors bind")
                .with_workspace(workspace.clone());
            let (blueprint, grid) =
                HypercubeShuffleLastArrivalMatmulRoutine::prepare(&hw, &tensors.problem(), &chosen)
                    .expect("setting prepares");
            HypercubeShuffleLastArrivalMatmulRoutine::dispatch_into_buffer(
                &tensors, blueprint, grid,
            )
            .expect("prepared launch dispatches");

            let read_arrivals = client
                .read_one(workspace.arrivals.clone())
                .expect("arrival counters read back");
            assert_eq!(
                u32::from_bytes(&read_arrivals)[..counter_count],
                vec![0u32; counter_count],
                "launch {launch_idx} on {m}×{n}×{k}: arrival counters must reset to zero"
            );
            let out = tensors.into_out().expect("allocated output buffer");
            let actual = HostData::from_tensor_handle(&client, out, HostDataType::F32);
            TestOutcome::Validated(assert_equals_approx(&actual, &reference, tolerance)).enforce();
        }
    }
}

/// Block-scaled [`HypercubeLastArrivalMatmulRoutine`] with warp-specialized TMA filler planes
/// (`filling_planes = 2`) matches the host reference across multi-tile Stream-K splits
/// (`holders == 1`, `holders == 2`, and `holders >= 3`), non-power-of-two `M`/`N`, and both row
/// and tile-ordered NVFP4 activations.
#[test]
fn block_scaled_last_arrival_with_filling_planes_matches_the_host() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let filled: Vec<_> = HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw)
        .into_iter()
        .filter(|setting| setting.filling_planes > 0)
        .take(4)
        .collect();
    if filled.is_empty() {
        TestOutcome::Validated(ValidationResult::Skipped(
            "device lists no block-scaled hypercube last-arrival setting with filling planes"
                .to_string(),
        ))
        .enforce();
        return;
    }
    let rhs = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed: 17,
        roles: ColumnRoles::Single,
    };
    let lhs_rows = Stored::Packed {
        format: PackedFormat::Nvfp4,
        seed: 7,
    };
    let lhs_tiles = Stored::PackedInExplicitTiles {
        format: PackedFormat::Nvfp4,
        seed: 13,
        words: cubek_std::layout::tile_order::TileWords::RowByRow,
        tile: (128, 16),
    };
    let products = [
        PackedProduct::of(lhs_rows, rhs).m(48).n(192).k(1024),
        PackedProduct::of(lhs_tiles, rhs).m(64).n(256).k(2048),
        PackedProduct::of(lhs_tiles, rhs).m(32).n(128).k(2048),
    ];
    let routine = ByRoutine::new(HypercubeLastArrivalMatmulRoutine, Declines::AsItStates);
    routine.check(routine.at(filled, &products));
}
