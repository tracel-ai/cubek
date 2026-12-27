//! Tests for cube-staged matmul settings lists, deduplication, and `cubek-compose` preparation.

use super::*;
use crate::kernels::{
    MatmulBatching, MatmulKey, MatmulPrepared, MatmulRoutineProblem, MatmulRoutineSettings,
    OperandKey,
};
use cubecl::features::{MmaConfig, WgmmaConfig, WgmmaElems};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::space::ComputeScope;
use cubek_std::layout::stored::OuterScaleSpread;
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::{Hardware, devices};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

const SHAPE: MmaConfig = MmaConfig {
    a_type: F16,
    b_type: F16,
    cd_type: F32,
    m: 16,
    n: 16,
    k: 16,
};

fn offering(hw: Hardware) -> Hardware {
    devices::offering_cmma(devices::without_matrix_instructions(hw), [SHAPE])
}

fn col_rhs_of(m: usize, n: usize, k: usize) -> MatmulRoutineProblem {
    MatmulKey::dense(
        F16,
        m,
        n,
        k,
        1,
        OperandKey::float(Some(K), MatmulBatching::Batched),
        OperandKey::float(Some(K), MatmulBatching::Shared),
    )
    .to_float_problem()
}

fn col_rhs() -> MatmulRoutineProblem {
    col_rhs_of(128, 256, 512)
}

#[test]
fn every_list_holds_each_setting_once() {
    for hw in [
        devices::strix_halo(),
        devices::rdna_range(),
        devices::h100(),
        devices::rtx_pro_6000(),
        devices::m2_pro(),
        devices::cpu_12(),
    ] {
        for listed in [
            CubeStagedMatmulRoutineSettings::list(&hw),
            CubeStagedMatmulRoutineSettings::packed_list(&hw),
            CubeStagedMatmulRoutineSettings::block_scaled_list(&hw),
        ] {
            for (index, settings) in listed.iter().enumerate() {
                assert!(
                    !listed[..index].contains(settings),
                    "{settings} is listed twice on {hw:?}"
                );
            }
        }
    }
}

#[test]
fn the_whole_box_routines_list_the_same_settings_in_order() {
    fn names(settings: Vec<impl core::fmt::Display>) -> Vec<String> {
        settings.iter().map(ToString::to_string).collect()
    }
    let hw = devices::rtx_pro_6000();
    let float = [
        "units=2x8x4 planes=2x2 stages_in_flight=3 filling_planes=1",
        "units=2x4x4 planes=2x2 stages_in_flight=3 filling_planes=1",
    ];
    let region_float = [
        "units=2x8x4 planes=2x2 stages_in_flight=3 filling_planes=1",
        "units=2x4x4 planes=2x2 stages_in_flight=3 filling_planes=1",
        "units=1x2x2 planes=1x2 stages_in_flight=3 filling_planes=0",
        "units=1x2x2 planes=1x4 stages_in_flight=3 filling_planes=0",
        "units=1x4x2 planes=1x4 stages_in_flight=3 filling_planes=0",
        "units=2x2x2 planes=1x2 stages_in_flight=3 filling_planes=0",
        "units=2x2x2 planes=1x4 stages_in_flight=3 filling_planes=0",
        "units=2x4x2 planes=1x4 stages_in_flight=3 filling_planes=0",
    ];
    let block_scaled = [
        "units=4x4x2 planes=2x4 stages_in_flight=3 filling_planes=0",
        "units=2x4x2 planes=4x2 stages_in_flight=3 filling_planes=0",
        "units=2x4x2 planes=2x4 stages_in_flight=3 filling_planes=0",
        "units=2x4x4 planes=4x2 stages_in_flight=3 filling_planes=0",
        "units=2x4x4 planes=2x4 stages_in_flight=3 filling_planes=0",
        "units=4x4x2 planes=2x4 stages_in_flight=4 filling_planes=2",
    ];
    let named = |routine: &str, settings: &[&str]| -> Vec<String> {
        settings
            .iter()
            .map(|setting| format!("{routine} {setting}"))
            .collect()
    };
    let tma_stored = "cube-staged-tma-stored-matmul";
    let region = "cube-staged-region-matmul";
    assert_eq!(
        names(CubeStagedTmaStoredMatmulRoutineSettings::list(&hw)),
        named(tma_stored, &float)
    );
    let tma_stored_block_scaled = names(
        CubeStagedTmaStoredMatmulRoutineSettings::block_scaled_list(&hw),
    );
    let expected_tma_prefix = named(tma_stored, &block_scaled);
    assert_eq!(
        &tma_stored_block_scaled[..expected_tma_prefix.len()],
        expected_tma_prefix.as_slice()
    );
    assert!(tma_stored_block_scaled.len() > expected_tma_prefix.len());
    assert_eq!(
        names(CubeStagedRegionMatmulRoutineSettings::list(&hw)),
        named(region, &region_float)
    );
    let region_block_scaled = names(CubeStagedRegionMatmulRoutineSettings::block_scaled_list(
        &hw,
    ));
    let expected_prefix = named(region, &block_scaled);
    assert_eq!(
        &region_block_scaled[..expected_prefix.len()],
        expected_prefix.as_slice()
    );
    assert!(region_block_scaled.len() > expected_prefix.len());
}

#[test]
fn no_two_settings_build_the_same_kernel() {
    let eight = MmaConfig {
        m: 8,
        n: 8,
        k: 8,
        ..SHAPE
    };
    let narrow = MmaConfig { n: 8, ..SHAPE };
    let devices = [
        (
            "strix_halo",
            devices::offering_mma(offering(devices::strix_halo()), [narrow]),
        ),
        (
            "h100",
            devices::offering_mma(offering(devices::h100()), [narrow]),
        ),
        (
            "m2_pro",
            devices::offering_mma(
                devices::offering_cmma(
                    devices::without_matrix_instructions(devices::m2_pro()),
                    [eight],
                ),
                [eight],
            ),
        ),
    ];
    for (device, hw) in devices {
        for problem in [
            MatmulRoutineProblem::dense(1024, 1024, 1024, F16),
            col_rhs(),
        ] {
            let mut settings: Vec<MatmulRoutineSettings> = Vec::new();
            settings.extend(
                CubeStagedMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(MatmulRoutineSettings::from),
            );
            settings.extend(
                CubeStagedFillerMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(MatmulRoutineSettings::from),
            );
            settings.extend(
                CubeStagedTmaStoredMatmulRoutineSettings::list(&hw)
                    .into_iter()
                    .map(MatmulRoutineSettings::from),
            );
            let built: Vec<_> = settings
                .into_iter()
                .filter_map(|s| {
                    let prepared = MatmulPrepared::prepare(&hw, &problem, s).ok()?;
                    Some((s.to_string(), prepared))
                })
                .collect();
            assert!(!built.is_empty(), "{device}: no setting prepares");
            for (position, (name, prepared)) in built.iter().enumerate() {
                for (other, other_prepared) in &built[position + 1..] {
                    assert!(
                        prepared != other_prepared,
                        "{device}: {name} and {other} build the same kernel"
                    );
                }
            }
        }
    }
}

#[test]
fn a_ring_declines_a_stack_scaled_by_slab_row() {
    let hw = offering(devices::bare_strix_halo());
    let settings = [
        CubeStagedMatmulRoutineSettings::packed_list(&hw),
        CubeStagedMatmulRoutineSettings::packed_group_list(),
    ]
    .concat();
    let prepare_all = |spread| {
        let problem = MatmulRoutineProblem::routed_over_row_scaled_stack(spread);
        settings
            .iter()
            .map(|&s| {
                (
                    s.to_string(),
                    MatmulPrepared::prepare(&hw, &problem, s.into()),
                )
            })
            .collect::<Vec<_>>()
    };
    let by_slab_row = prepare_all(OuterScaleSpread::PerSlabRow);
    let by_row = prepare_all(OuterScaleSpread::PerRow);
    assert!(
        by_row.iter().any(|(_, r)| r.is_ok()),
        "packed settings should serve per-row scales"
    );
    assert!(
        by_slab_row.iter().any(|(_, r)| r.is_ok()),
        "non-ring packed settings should serve per-slab-row scales"
    );
    assert!(
        by_slab_row
            .iter()
            .zip(&by_row)
            .any(|((_, slab), (_, row))| row.is_ok()
                && matches!(slab, Err(Decline::Unserved { .. }))),
        "ring settings should decline per-slab-row scales"
    );
}

#[test]
fn wgmma_prepares_only_for_col_rhs() {
    let wgmma = WgmmaConfig {
        elems: WgmmaElems {
            a: F16,
            b: F16,
            cd: F32,
        },
        m: 64,
        n_granularity: 8,
        n_max: 256,
        k: 16,
    };
    let hw = devices::offering_wgmma(offering(devices::h100()), [wgmma]);
    let wgmma_settings = CubeStagedWgmmaMatmulRoutineSettings::list(&hw);
    assert_eq!(wgmma_settings.len(), 1);
    assert!(
        CubeStagedMatmulRoutineSettings::list(&hw)
            .iter()
            .all(|s| s.microkernel.plane.holder == ComputeScope::Plane)
    );
    let row_problem = MatmulRoutineProblem::dense(37, 29, 19, F16);
    assert!(matches!(
        MatmulPrepared::prepare(&hw, &row_problem, wgmma_settings[0].into()),
        Err(Decline::Unserved { .. })
    ));
    assert!(MatmulPrepared::prepare(&hw, &col_rhs(), wgmma_settings[0].into()).is_ok());
}

#[test]
fn the_engines_boxes_are_listed_only_where_an_engine_runs() {
    let with_engines = CubeStagedMatmulRoutineSettings::list(&devices::h100());
    for hw in [devices::strix_halo(), devices::wgpu_no_subgroups()] {
        let without = CubeStagedMatmulRoutineSettings::list(&hw);
        assert!(without.len() < with_engines.len(), "{hw:?}");
    }
}

#[test]
fn a_setting_settles_alike_at_the_rows_a_key_anchors() {
    let hw = offering(devices::bare_strix_halo());
    let key = |m, n, k, rhs| {
        MatmulKey::dense(
            F16,
            m,
            n,
            k,
            1,
            OperandKey::float(Some(K), MatmulBatching::Batched),
            OperandKey::float(Some(rhs), MatmulBatching::Shared),
        )
    };
    let ranked = |problem: &MatmulRoutineProblem, settings: CubeStagedMatmulRoutineSettings| {
        MatmulPrepared::prepare(&hw, problem, settings.into())
            .map(|prepared| {
                (
                    prepared.grid().shared_memory,
                    prepared.grid().launch.cube_dim,
                    prepared.cube_block(),
                )
            })
            .map_err(|decline| format!("{decline:?}"))
    };
    for (n, k, rhs) in [(4096, 1024, N), (1024, 3072, K)] {
        let anchored = key(256, n, k, rhs).to_float_problem();
        let short = key(244, n, k, rhs).to_float_problem();
        let default = CubeStagedMatmulRoutineSettings::DEFAULT;
        assert!(ranked(&short, default).is_ok());
        for settings in CubeStagedMatmulRoutineSettings::list(&hw) {
            assert_eq!(
                ranked(&anchored, settings),
                ranked(&short, settings),
                "{settings} on n {n}, k {k}"
            );
        }
    }
}
