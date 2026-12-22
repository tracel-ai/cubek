//! The cube shuffle routine: every cube owns every row of a run of the output's columns, its planes
//! splitting the contraction between them. It holds at most a decode step's rows.

use core::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};

use cubecl::client::Client;
use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineSettings, CubeStagedMatmulRoutine,
    HypercubeShuffleLastArrivalMatmulRoutine, LoadingSchedule, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineSettings,
};
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernelSettings, CubeShufflePlaneSettings,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentRowsAlong, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_std::layout::ColumnRoles;
use cubek_test_utils::{ScopeChecker, TestOutcome, ValidationResult};

use crate::matmul::{Declines, Product, skip_unless_matrix_instruction};
use crate::tiled::ByRoutine;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

#[test]
fn every_cube_shuffle_setting_matches_the_host() {
    let shuffle = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    shuffle.check(shuffle.at_every_setting(&Product::few_rows()));
}

#[test]
fn every_cube_shuffle_setting_sums_i32_exactly() {
    let shuffle = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    shuffle.check(shuffle.at_every_setting(&Product::integers(4)));
}

/// `PlaneFragmentRowsAlong::N` fragments against an NVFP4 tiled weight match the `f64` host
/// reference for both `f16` and `bf16` activations across 1, 4, and 8 rows.
#[test]
fn rows_along_n_fragments_match_the_host_on_nvfp4_tiles() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let weight = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed: 3,
        roles: ColumnRoles::Single,
    };
    let products: Vec<PackedProduct> = [Stored::F16, Stored::Bf16]
        .into_iter()
        .flat_map(|lhs| {
            [1, 4, 8]
                .into_iter()
                .map(move |m| PackedProduct::of(lhs, weight).m(m).n(256).k(512))
        })
        .collect();
    let settings = [
        CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                1,
                4,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        },
        CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                2,
                4,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: None,
        },
        CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments(
                1,
                8,
                PlaneFragmentRowsAlong::N,
            ),
            cubes_per_worker: NonZeroUsize::new(2),
        },
    ];
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    cube.check(cube.at(settings, &products));
}

/// Every listed packed tensor-core setting against an NVFP4 weight at the rows where a plane
/// takes its second fragment along `m`. A setting that declines or panics while expanding is one
/// a tuner drops, so only a wrong sum fails.
#[test]
fn no_listed_tensor_core_setting_gives_a_wrong_sum_at_32_rows() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let format = PackedFormat::Nvfp4;
    let rows = Stored::Packed { format, seed: 3 };
    let tiles = Stored::PackedInTiles {
        format,
        seed: 3,
        roles: ColumnRoles::Single,
    };
    // `N = 48` narrows a grid two fragments wide to one, and `K = 2560` gives a plane several
    // steps.
    let products = [
        (rows, 16, 128, 256),
        (rows, 32, 48, 256),
        (rows, 32, 128, 2560),
        (tiles, 32, 128, 256),
    ]
    .map(|(weight, m, n, k)| PackedProduct::of(Stored::Bf16, weight).m(m).n(n).k(k));
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    let settings = CubeShuffleMatmulRoutine::packed_settings(cube.hw())
        .into_iter()
        .filter(|settings| on_tensor_cores(&settings.microkernel));
    let mut wrong = wrong_sums(&cube, &cube.at(settings, &products));
    let hypercube = ByRoutine::new(
        HypercubeShuffleLastArrivalMatmulRoutine,
        Declines::AsItStates,
    );
    let settings = HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hypercube.hw());
    wrong.extend(wrong_sums(&hypercube, &hypercube.at(settings, &products)));
    let staged = ByRoutine::new(CubeStagedMatmulRoutine, Declines::AsItStates);
    let uneven = [PackedProduct::of(Stored::Bf16, rows).m(32).n(80).k(256)];
    let settings = CubeStagedMatmulRoutine::packed_settings(staged.hw());
    wrong.extend(wrong_sums(&staged, &staged.at(settings, &uneven)));
    assert!(wrong.is_empty(), "wrong sums:\n{}", wrong.join("\n"));
}

fn on_tensor_cores(settings: &CubeShuffleMatmulMicrokernelSettings) -> bool {
    matches!(settings.plane, CubeShufflePlaneSettings::Fragment(_))
}

/// The cases that launch and give a wrong sum, each with why.
fn wrong_sums<C>(checker: &C, cases: &[C::Case]) -> Vec<String>
where
    C: ScopeChecker,
    C::Case: core::fmt::Debug,
{
    let client = cubecl::test_device().client();
    let mut wrong = Vec::new();
    for case in cases {
        let outcome = catch_unwind(AssertUnwindSafe(|| checker.outcome(&client, case)));
        match outcome {
            Ok(TestOutcome::Validated(
                ValidationResult::Fail(why) | ValidationResult::Error(why),
            )) => wrong.push(format!("{case:?}: {why}")),
            Ok(_) => {}
            Err(_) => drain(&client),
        }
    }
    wrong
}

/// Takes what a failed launch left queued, so the next case starts clean.
fn drain(client: &Client) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        cubecl_common::future::block_on(client.sync())
    }));
}

fn nvfp4_few_row_products(seed: usize) -> Vec<PackedProduct> {
    let weight = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed,
        roles: ColumnRoles::Single,
    };
    [Stored::F16, Stored::Bf16]
        .into_iter()
        .flat_map(|lhs| {
            [1, 4, 8]
                .into_iter()
                .map(move |m| PackedProduct::of(lhs, weight).m(m).n(256).k(512))
        })
        .collect()
}

/// Compact persistent cube-shuffle schedules against an NVFP4 tiled weight match the `f64` host
/// reference for `f16` and `bf16` activations.
#[test]
fn compact_persistent_cube_shuffle_matches_the_host() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let products = nvfp4_few_row_products(5);
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    let cube_settings = [
        LoadingSchedule::ONE_TILE_COMPACT_PERSISTENT.settings(),
        LoadingSchedule::ONE_TILE_COMPACT_WIDE.settings(),
        LoadingSchedule::ONE_TILE_MEDIUM_PERSISTENT.settings(),
    ];
    cube.check(cube.at(cube_settings, &products));
}

/// `by_block + one_tile` plane-shuffle schedules against an NVFP4 tiled weight match the `f64`
/// host reference for `f16` and `bf16` activations.
#[test]
fn plane_shuffle_by_block_one_tile_matches_the_host() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let products = nvfp4_few_row_products(5);
    let one_tile_by_block = PlaneShuffleMatmulMicrokernelSettings::stepping(1, None)
        .by_block()
        .one_tile();
    let plane_settings = [
        PlaneShuffleMatmulRoutineSettings {
            microkernel: one_tile_by_block,
            planes: NonZeroUsize::new(4).unwrap(),
            planes_per_worker: None,
        },
        PlaneShuffleMatmulRoutineSettings {
            microkernel: one_tile_by_block,
            planes: NonZeroUsize::new(8).unwrap(),
            planes_per_worker: None,
        },
        PlaneShuffleMatmulRoutineSettings {
            microkernel: one_tile_by_block,
            planes: NonZeroUsize::new(4).unwrap(),
            planes_per_worker: NonZeroUsize::new(32),
        },
        PlaneShuffleMatmulRoutineSettings {
            microkernel: one_tile_by_block,
            planes: NonZeroUsize::new(4).unwrap(),
            planes_per_worker: NonZeroUsize::new(48),
        },
    ];
    let plane = ByRoutine::new(PlaneShuffleMatmulRoutine, Declines::AsItStates);
    plane.check(plane.at(plane_settings, &products));
}

/// Multi-row tensor-core fragments against an NVFP4 tiled weight match the `f64` host reference
/// for both `f16` and `bf16` activations across `RowsAlong::M` (`M ∈ {17, 25, 32}`, `along_m = 2`,
/// `along_n ∈ {1, 2}`, `depth ∈ {4, 8}`, uncapped and persistent) and `RowsAlong::N` (`M = 16`
/// with `along_m = 2`; `M ∈ {17, 25, 32}` with `along_m = 4`, `depth ∈ {4, 8}`, uncapped and
/// persistent).
#[test]
fn multi_row_fragments_match_the_host_on_nvfp4_tiles() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let weight = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed: 7,
        roles: ColumnRoles::Single,
    };
    let products_for = |rows: &[usize]| -> Vec<PackedProduct> {
        [Stored::F16, Stored::Bf16]
            .into_iter()
            .flat_map(|lhs| {
                rows.iter()
                    .copied()
                    .map(move |m| PackedProduct::of(lhs, weight).m(m).n(256).k(512))
            })
            .collect()
    };
    let grid = |along_m, along_n, depth, planes, rows_along, cpw: Option<usize>| {
        CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                along_m, along_n, depth, planes, rows_along,
            ),
            cubes_per_worker: cpw.and_then(NonZeroUsize::new),
        }
    };
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);

    let products_17_25_32 = products_for(&[17, 25, 32]);
    let settings_rows_m = [
        grid(2, 1, 8, 4, PlaneFragmentRowsAlong::M, None),
        grid(2, 2, 8, 4, PlaneFragmentRowsAlong::M, None),
        grid(2, 1, 4, 4, PlaneFragmentRowsAlong::M, None),
        grid(2, 2, 4, 4, PlaneFragmentRowsAlong::M, None),
        grid(2, 1, 8, 8, PlaneFragmentRowsAlong::M, Some(2)),
        grid(2, 2, 4, 8, PlaneFragmentRowsAlong::M, Some(2)),
    ];
    cube.check(cube.at(settings_rows_m, &products_17_25_32));

    let products_16 = products_for(&[16]);
    let settings_rows_n_16 = [
        grid(2, 1, 8, 4, PlaneFragmentRowsAlong::N, None),
        grid(2, 2, 8, 4, PlaneFragmentRowsAlong::N, None),
        grid(2, 1, 8, 8, PlaneFragmentRowsAlong::N, Some(2)),
    ];
    cube.check(cube.at(settings_rows_n_16, &products_16));

    let settings_rows_n_32 = [
        grid(4, 1, 8, 4, PlaneFragmentRowsAlong::N, None),
        grid(4, 1, 4, 4, PlaneFragmentRowsAlong::N, None),
        grid(4, 1, 8, 8, PlaneFragmentRowsAlong::N, Some(2)),
        grid(4, 1, 4, 8, PlaneFragmentRowsAlong::N, Some(2)),
    ];
    cube.check(cube.at(settings_rows_n_32, &products_17_25_32));
}

/// 128-bit (`u32x4`, `depth = 8`, `read(K) = 32`) streaming `CubeShuffle::Fragment` across
/// `M ∈ {1, 8, 16, 25, 32}`, `along_n ∈ {1, 2, 4}`, `planes ∈ {5, 8}` (uncapped and persistent),
/// plus `depth = 2` and 4-word (`load_words = 4`) software `CubeShuffle` schedules, all match the
/// `f64` host reference on tile-ordered NVFP4 weights for both `f16` and `bf16` activations.
#[test]
fn wide_load_and_streaming_shuffle_match_the_host_on_nvfp4_tiles() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let weight = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed: 11,
        roles: ColumnRoles::Single,
    };
    let products_for = |rows: &[usize], k: usize| -> Vec<PackedProduct> {
        [Stored::F16, Stored::Bf16]
            .into_iter()
            .flat_map(|lhs| {
                rows.iter()
                    .copied()
                    .map(move |m| PackedProduct::of(lhs, weight).m(m).n(256).k(k))
            })
            .collect()
    };
    let grid = |along_m, along_n, depth, planes, rows_along, cpw: Option<usize>| {
        CubeShuffleMatmulRoutineSettings {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                along_m, along_n, depth, planes, rows_along,
            ),
            cubes_per_worker: cpw.and_then(NonZeroUsize::new),
        }
    };
    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);

    // Single-fragment along M (`M ∈ {1, 8, 16}`): `depth = 8` (32-element / 128-bit weight loads)
    // across `along_n ∈ {1, 2, 4}` and `planes ∈ {5, 8}`, both uncapped and persistent (`cpw ∈
    // {1, 3}`), plus `depth = 4` (16-element / 64-bit loads).
    let products_1_8_16_k640 = products_for(&[1, 8, 16], 640);
    let settings_m1_planes5 = [
        grid(1, 1, 8, 5, PlaneFragmentRowsAlong::M, None),
        grid(1, 2, 8, 5, PlaneFragmentRowsAlong::M, None),
        grid(1, 1, 8, 5, PlaneFragmentRowsAlong::M, Some(1)),
        grid(1, 2, 8, 5, PlaneFragmentRowsAlong::M, Some(3)),
    ];
    cube.check(cube.at(settings_m1_planes5, &products_1_8_16_k640));

    let products_1_8_16_k1024 = products_for(&[1, 8, 16], 1024);
    let settings_m1_planes8 = [
        grid(1, 1, 8, 8, PlaneFragmentRowsAlong::M, None),
        grid(1, 2, 8, 8, PlaneFragmentRowsAlong::M, None),
        grid(1, 4, 8, 8, PlaneFragmentRowsAlong::M, None),
        grid(1, 4, 8, 4, PlaneFragmentRowsAlong::M, None),
        grid(1, 1, 4, 8, PlaneFragmentRowsAlong::M, None),
        grid(1, 1, 8, 8, PlaneFragmentRowsAlong::M, Some(1)),
        grid(1, 2, 8, 8, PlaneFragmentRowsAlong::M, Some(3)),
    ];
    cube.check(cube.at(settings_m1_planes8, &products_1_8_16_k1024));

    // Multi-row along M (`M ∈ {25, 32}`): `along_m = 2`, `along_n ∈ {1, 2, 4}`, `planes ∈ {5, 8}`.
    let products_25_32_k640 = products_for(&[25, 32], 640);
    let settings_m2_planes5 = [
        grid(2, 1, 8, 5, PlaneFragmentRowsAlong::M, None),
        grid(2, 1, 8, 5, PlaneFragmentRowsAlong::M, Some(1)),
    ];
    cube.check(cube.at(settings_m2_planes5, &products_25_32_k640));

    let products_25_32_k1024 = products_for(&[25, 32], 1024);
    let settings_m2_planes8 = [
        grid(2, 1, 8, 8, PlaneFragmentRowsAlong::M, None),
        grid(2, 2, 8, 8, PlaneFragmentRowsAlong::M, None),
        grid(2, 4, 8, 8, PlaneFragmentRowsAlong::M, None),
        grid(2, 1, 8, 8, PlaneFragmentRowsAlong::M, Some(3)),
    ];
    cube.check(cube.at(settings_m2_planes8, &products_25_32_k1024));

    // Software `CubeShuffle` with `depth = 2` K-unrolling and 4-word (`128-bit`) tile-ordered
    // loads on `M ∈ {1, 8}`.
    let products_soft = products_for(&[1, 8], 1024);
    let software_settings = [
        LoadingSchedule::ONE_TILE_COMPACT_UNROLLED.settings(),
        LoadingSchedule::ONE_TILE_COMPACT_PERSISTENT_UNROLLED.settings(),
        LoadingSchedule::ONE_TILE_WIDE_LOAD.settings(),
        LoadingSchedule::ONE_TILE_WIDE_LOAD_PERSISTENT.settings(),
    ];
    cube.check(cube.at(software_settings, &products_soft));
}
