//! The cube shuffle routine: every cube owns every row of a run of the output's columns, its planes
//! splitting the contraction between them. It holds at most a decode step's rows.

use core::num::NonZeroUsize;

use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineSettings, LoadingSchedule,
    PlaneShuffleMatmulRoutine, PlaneShuffleMatmulRoutineSettings,
};
use cubek_microkernel::matmul::cube::CubeShuffleMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::{
    PlaneFragmentRowsAlong, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_std::layout::ColumnRoles;
use cubek_test_utils::ScopeChecker;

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

/// Compact persistent cube-shuffle schedules and `by_block + one_tile` plane-shuffle schedules
/// against an NVFP4 tiled weight match the `f64` host reference for `f16` and `bf16` activations.
#[test]
fn compact_persistent_and_plane_shuffle_by_block_one_tile_match_the_host() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let weight = Stored::PackedInTiles {
        format: PackedFormat::Nvfp4,
        seed: 5,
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

    let cube = ByRoutine::new(CubeShuffleMatmulRoutine, Declines::AsItStates);
    let cube_settings = [
        LoadingSchedule::ONE_TILE_COMPACT_PERSISTENT.settings(),
        LoadingSchedule::ONE_TILE_COMPACT_WIDE.settings(),
        LoadingSchedule::ONE_TILE_MEDIUM_PERSISTENT.settings(),
    ];
    cube.check(cube.at(cube_settings, &products));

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
