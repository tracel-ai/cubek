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

fn block_scaled_inputs_for_test(
    form: &cubecl::tile::BlockScaledOperands,
) -> cubek_microkernel::matmul::MatmulOperands<Option<cubek_std::layout::stored::Packing>> {
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_microkernel::matmul::{MatmulOperand, MatmulOperands};
    use cubek_std::layout::stored::{Operand, Packing};

    let scales = match form.scales {
        FloatKind::E4M3 => ScaleDtype::UE4M3,
        FloatKind::UE8M0 => ScaleDtype::UE8M0,
        _ => panic!("unsupported test scale dtype"),
    };
    let code = |kind: FloatKind| match kind {
        FloatKind::E2M1x2 => QuantValue::E2M1,
        FloatKind::E4M3 => QuantValue::E4M3,
        FloatKind::E5M2 => QuantValue::E5M2,
        _ => panic!("unsupported test value kind"),
    };
    let block = form.block_value_count as u8;
    let scheme = |value: QuantValue, dims: &[u8], store: QuantStore| {
        let base = QuantScheme::new(value, store);
        let blocks = BlockScale::per_block(dims, scales);
        match scales {
            ScaleDtype::UE4M3 => {
                base.with_levels([blocks, BlockScale::per_tensor(ScaleDtype::F32)])
            }
            _ => base.with_levels([blocks]),
        }
    };
    let packing = |input: MatmulOperand, scheme: QuantScheme| Packing {
        operand: Operand::of_scheme(&scheme, K, input.dimensions()).expect("packed operand"),
        scheme,
    };
    MatmulOperands {
        lhs: Some(packing(
            MatmulOperand::Lhs,
            scheme(code(form.lhs), &[block], QuantStore::PackedU32(0)),
        )),
        rhs: Some(packing(
            MatmulOperand::Rhs,
            scheme(code(form.rhs), &[block, 1], QuantStore::PackedU32(1)),
        )),
        out: None,
    }
}

#[test]
fn extra_shared_memory_bytes_is_counted_in_grid_and_declines_without_tma_fallback() {
    use crate::kernels::{MatmulRegion, MatmulRegionStrategy};

    let hw = devices::offering_mma(offering(devices::h100()), [MmaConfig { n: 8, ..SHAPE }]);
    let product = col_rhs_of(128, 256, 512);
    let setting = CubeStagedRegionMatmulRoutineSettings::list(&hw)
        .into_iter()
        .find(|s| s.filling_planes == 0)
        .expect("H100 lists a 0-filler region setting");
    let region = MatmulRegion::new(MatmulRegionStrategy::Specific(setting));

    let base_prepared = region
        .prepare(&hw, &product, MatmulRegionSpec::default())
        .expect("base region prepares on H100");
    let base_smem = base_prepared.grid().shared_memory;

    let extra = 256usize;
    let extra_spec = MatmulRegionSpec {
        extra_shared_memory_bytes: extra,
        ..MatmulRegionSpec::default()
    };
    let extra_prepared = region
        .prepare(&hw, &product, extra_spec)
        .expect("region with 256 extra smem bytes prepares on H100");
    assert_eq!(
        extra_prepared.grid().shared_memory,
        base_smem + extra,
        "grid().shared_memory must include MatmulRegionSpec::extra_shared_memory_bytes"
    );
    assert_eq!(
        extra_prepared
            .prepared_launch()
            .contract_meta()
            .expect("contract meta")
            .fill_engine,
        base_prepared
            .prepared_launch()
            .contract_meta()
            .expect("contract meta")
            .fill_engine,
        "extra_shared_memory_bytes fitting in budget must not alter fill engine"
    );

    // Tighten shared memory budget to exactly `base_smem` (so `base_smem + extra` overflows):
    // must decline with `Decline::SharedMemoryPastDevice` without spurious TMA fallback!
    let mut tight_hw = hw.clone();
    devices::topology(&mut tight_hw).max_shared_memory_size = base_smem;
    let decline = region
        .prepare(&tight_hw, &product, extra_spec)
        .expect_err("extra_shared_memory_bytes past budget must decline");
    assert!(
        matches!(decline, Decline::SharedMemoryPastDevice { .. }),
        "expected SharedMemoryPastDevice without TMA fallback, got {decline:?}"
    );
}

#[test]
fn region_non_tma_paired_declines_untiled_scales_roles_apart_and_column_outer_scales() {
    use crate::kernels::{MatmulRegion, MatmulRegionStrategy};
    use cubecl::ir::UIntKind;
    use cubek_compose::{REGION_OUTER_SCALES_BY_COLUMN, REGION_SCALES_NOT_IN_TILES};
    use cubek_microkernel::matmul::cube::CubeStagedTmaDecline;
    use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

    let hw = devices::rdna4();
    let settings = CubeStagedRegionMatmulRoutineSettings::packed_list(&hw)[0];
    let region = MatmulRegion::new(MatmulRegionStrategy::Specific(settings));
    let scheme = tile_order::nvfp4_scheme();
    let words = hw.load_values(ElemType::UInt(UIntKind::U32));
    let make_product = |order: Option<TileOrder>, outer: OuterScaleSpread| {
        let mut operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 operand");
        let stored = order.map(|order| {
            operand = operand
                .in_tile_order(order, N, words)
                .expect("tile order operand");
            let (columns, rows) = order.tile();
            MatmulStoredTile { rows, columns }
        });
        let mut product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: stored,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                64,
                128,
                256,
                F16,
                MatmulOperands {
                    lhs: None,
                    rhs: Some(Packing { operand, scheme }),
                    out: None,
                },
            )
        }
        .in_roles(ColumnRoles::Pairs);
        product.inputs.rhs.outer_spread = outer;
        product
    };

    let untiled = TileOrder::laid(&scheme, TileWords::RowByRow, (32, 8))
        .expect("32 x 8 tile")
        .in_roles(ColumnRoles::Pairs);
    assert_eq!(
        region
            .prepare(
                &hw,
                &make_product(Some(untiled), OuterScaleSpread::Whole),
                MatmulRegionSpec::default(),
            )
            .err(),
        Some(REGION_SCALES_NOT_IN_TILES)
    );

    let single = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8)).expect("128 x 8 tile");
    assert_eq!(
        region
            .prepare(
                &hw,
                &make_product(Some(single), OuterScaleSpread::Whole),
                MatmulRegionSpec::default(),
            )
            .err(),
        Some(CubeStagedTmaDecline::RolesApart.into())
    );

    let paired = single.in_roles(ColumnRoles::Pairs);
    assert_eq!(
        region
            .prepare(
                &hw,
                &make_product(Some(paired), OuterScaleSpread::PerRow),
                MatmulRegionSpec::default(),
            )
            .err(),
        Some(REGION_OUTER_SCALES_BY_COLUMN)
    );
}

#[test]
fn region_prepare_falls_back_from_tma_for_float_times_packed_paired() {
    use crate::kernels::{MatmulRegion, MatmulRegionStrategy};
    use cubecl::ir::UIntKind;
    use cubecl::tile::launch::CopyEngine;
    use cubecl::tile::space::CubeOrder;
    use cubecl::tile::stage::Pipelining;
    use cubek_compose::{
        ContractMicrokernel, MicrokernelNode, REGION_OUTER_SCALES_BY_COLUMN,
        REGION_SCALES_NOT_IN_TILES,
    };
    use cubek_microkernel::matmul::cube::{
        CubeStagedMatmulMicrokernelSettings, CubeStagedTmaDecline,
    };
    use cubek_microkernel::matmul::{MatmulOperands, MatmulStoredTile};
    use cubek_std::layout::ColumnRoles;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

    let hw = devices::offering_mma(
        offering(devices::rtx_pro_6000()),
        [MmaConfig { n: 8, ..SHAPE }],
    );
    assert!(hw.bulk_tensor_copy() && hw.unit_async_copy());
    let scheme = tile_order::nvfp4_scheme();
    let words = hw.load_values(ElemType::UInt(UIntKind::U32));
    let make_product = |m: usize, order: Option<TileOrder>, outer: OuterScaleSpread| {
        let mut operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 operand");
        let stored = order.map(|order| {
            operand = operand
                .in_tile_order(order, N, words)
                .expect("tile order operand");
            let (columns, rows) = order.tile();
            MatmulStoredTile { rows, columns }
        });
        let mut product = MatmulRoutineProblem {
            stored_tiles: MatmulOperands {
                lhs: None,
                rhs: stored,
                out: None,
            },
            ..MatmulRoutineProblem::packed(
                m,
                256,
                512,
                F16,
                MatmulOperands {
                    lhs: None,
                    rhs: Some(Packing { operand, scheme }),
                    out: None,
                },
            )
        }
        .in_roles(ColumnRoles::Pairs);
        product.inputs.rhs.outer_spread = outer;
        product
    };

    let paired = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
        .expect("128 x 8 tile")
        .in_roles(ColumnRoles::Pairs);
    let listed = CubeStagedRegionMatmulRoutineSettings::packed_list(&hw);
    for m in [7, 29] {
        let product = make_product(m, Some(paired), OuterScaleSpread::Whole);
        let first = MatmulRegion::new(MatmulRegionStrategy::Heuristic)
            .prepare(&hw, &product, MatmulRegionSpec::default())
            .expect("TMA device serves Float x Packed paired region via fallback");
        let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(_))) =
            first.blueprint().node_at(0)
        else {
            panic!("expected CubeStaged node");
        };
        assert!(first.prepared_launch().supports_region_handoff());

        let fallback_boxes: Vec<(usize, usize)> = listed
            .iter()
            .filter_map(|&settings| {
                let p = MatmulRegion::new(MatmulRegionStrategy::Specific(settings))
                    .prepare(&hw, &product, MatmulRegionSpec::default())
                    .ok()?;
                let meta = p.prepared_launch().contract_meta()?;
                meta.decoded_stage?;
                assert_eq!(meta.fill_engine, CopyEngine::AsyncCopy);
                Some((p.cube_box_row_count(), p.cube_box_col_count() * 2))
            })
            .collect();
        for expected in [(16, 64), (16, 128), (32, 64), (32, 128)] {
            assert!(
                fallback_boxes.contains(&expected),
                "expected {expected:?} Float x Packed decode box at m={m}: {fallback_boxes:?}"
            );
        }
    }

    let decode_setting = CubeStagedRegionMatmulRoutineSettings {
        microkernel: CubeStagedMatmulMicrokernelSettings::in_steps(
            (1, 2),
            (1, 4),
            Pipelining::DOUBLE,
        )
        .stage_steps(2),
        filling_planes: 0,
        cube_order: CubeOrder::RowMajor,
    };
    let region = MatmulRegion::new(MatmulRegionStrategy::Specific(decode_setting));
    let untiled = TileOrder::laid(&scheme, TileWords::RowByRow, (32, 8))
        .expect("32 x 8 tile")
        .in_roles(ColumnRoles::Pairs);
    assert_eq!(
        region
            .prepare(
                &hw,
                &make_product(7, Some(untiled), OuterScaleSpread::Whole),
                MatmulRegionSpec::default(),
            )
            .err(),
        Some(REGION_SCALES_NOT_IN_TILES)
    );
    assert_eq!(
        region
            .prepare(
                &hw,
                &make_product(7, None, OuterScaleSpread::Whole),
                MatmulRegionSpec::default(),
            )
            .err(),
        Some(CubeStagedTmaDecline::RolesApart.into())
    );
    assert_eq!(
        region
            .prepare(
                &hw,
                &make_product(7, Some(paired), OuterScaleSpread::PerRow),
                MatmulRegionSpec::default(),
            )
            .err(),
        Some(REGION_OUTER_SCALES_BY_COLUMN)
    );
}

#[test]
fn rows_one_element_wide_are_never_moved_by_tma() {
    use cubecl::tile::launch::CopyEngine;
    use cubecl::tile::layout::ElemAlignment;
    use cubecl::tile::stage::Pipelining;
    use cubek_compose::PreparedLaunch;
    use cubek_compose::settings::{
        CubeCompositionSettings, CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind,
        ScopeSettings,
    };
    use cubek_microkernel::matmul::{MatmulLayout, MatmulOperand, MatmulOperands};

    let k = 2048;
    let mut settings = CubeStagedMatmulRoutineSettings::DEFAULT;
    settings.microkernel.pipelining = Pipelining::DOUBLE;
    let stored = CubeStagedTmaStoredMatmulRoutineSettings {
        microkernel: settings.microkernel,
        filling_planes: 0,
        cube_order: settings.cube_order,
    };
    let explicit_tma = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Staged {
            microkernel: settings.microkernel,
            fill_engine: CubeFillEngineKind::Tma,
            filling_planes_count: 0,
            store: CubeTiledStoreKind::Fragments,
            cube_order: settings.cube_order,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    let laid = [MatmulLayout::Row, MatmulLayout::Col];
    let hw = devices::h100();
    for (m, rhs_layout) in [1, 256]
        .into_iter()
        .flat_map(|m| laid.map(|layout| (m, layout)))
    {
        let dense = MatmulRoutineProblem::dense(m, 1, k, F16);
        let dense = MatmulRoutineProblem {
            layouts: dense.layouts.with(MatmulOperand::Rhs, rhs_layout),
            ..dense
        };
        let alignments = MatmulOperands {
            rhs: ElemAlignment::new(&[k, 1], &[1, 1]),
            out: ElemAlignment::new(&[m, 1], &[1, 1]),
            ..dense.elem_alignments
        };
        let problem = MatmulRoutineProblem {
            elem_alignments: alignments,
            buffer_alignments: alignments,
            ..dense
        };
        assert!(
            PreparedLaunch::prepare_composable(&hw, &problem, &explicit_tma).is_err(),
            "m = {m}, rhs {rhs_layout:?}"
        );
        let engine = MatmulPrepared::prepare(&hw, &problem, settings.into()).map(|p| {
            p.prepared_launch()
                .contract_meta()
                .expect("contract meta")
                .fill_engine
        });
        assert_ne!(engine, Ok(CopyEngine::Tma), "m = {m}, rhs {rhs_layout:?}");
        assert!(
            MatmulPrepared::prepare(&hw, &problem, stored.into()).is_err(),
            "m = {m}, rhs {rhs_layout:?}"
        );
    }
}

#[test]
fn a_tma_fill_agrees_with_the_tiles_engine() {
    use cubek_compose::settings::{
        CubeCompositionSettings, CubeFillEngineKind, CubeTiledContractSettings, CubeTiledStoreKind,
        ScopeSettings,
    };
    use cubek_compose::{MATMUL_TILE_LANDS_NO_TMA_BOX, PreparedLaunch};

    let hw = devices::offering_mma(offering(devices::h100()), [MmaConfig { n: 8, ..SHAPE }]);
    let mut landed = 0;
    for problem in [
        MatmulRoutineProblem::dense(1024, 1024, 1024, F16),
        col_rhs(),
        col_rhs_of(256, 512, 64),
        MatmulRoutineProblem::dense(37, 29, 19, F16),
    ] {
        for settings in CubeStagedMatmulRoutineSettings::list(&hw) {
            let explicit_tma = ScopeSettings::Cube(CubeCompositionSettings {
                tiled_contract: Some(CubeTiledContractSettings::Staged {
                    microkernel: settings.microkernel,
                    fill_engine: CubeFillEngineKind::Tma,
                    filling_planes_count: 0,
                    store: CubeTiledStoreKind::Fragments,
                    cube_order: settings.cube_order,
                }),
                ..CubeCompositionSettings::DEFAULT
            });
            match PreparedLaunch::prepare_composable(&hw, &problem, &explicit_tma) {
                Ok(_) => landed += 1,
                Err(decline) => assert_ne!(
                    decline, MATMUL_TILE_LANDS_NO_TMA_BOX,
                    "{settings} on {problem:?}"
                ),
            }
        }
    }
    assert!(landed > 0, "no setting lands by TMA");
}

#[test]
fn a_sink_drains_every_fragment_through_a_scratch() {
    use cubek_compose::{ContractMicrokernel, MicrokernelNode};
    use cubek_microkernel::matmul::MatmulDestination;

    let hw = offering(devices::bare_strix_halo());
    let problem = MatmulRoutineProblem {
        destination: MatmulDestination::Sink,
        ..MatmulRoutineProblem::dense(256, 512, 64, F16)
    };
    let prepared = MatmulPrepared::prepare(
        &hw,
        &problem,
        CubeStagedMatmulRoutineSettings::DEFAULT.into(),
    )
    .expect("the default prepares here");
    let Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(node))) =
        prepared.prepared_launch().blueprint().node_at(0)
    else {
        panic!("expected CubeStaged node");
    };
    let debug = format!("{node:?}");
    assert!(
        debug.contains("scratch: OneTile"),
        "expected Sink destination to drain through Scratch::OneTile, got {debug}"
    );
}

#[test]
fn subword_tiled_scales_decline_off_tma_and_prepare_on_tma() {
    use cubecl::ir::UIntKind;
    use cubecl::tile::BlockScaledOperands;
    use cubecl::tile::launch::CopyEngine;
    use cubek_microkernel::matmul::MatmulStoredTile;
    use cubek_std::layout::tile_order::{TileOrder, TileWords};
    use cubek_std::matmul_dimensions::M;

    let hw = devices::offering_block_scaled(devices::without_matrix_instructions(
        devices::rtx_pro_6000(),
    ));
    let read = hw.load_values(ElemType::UInt(UIntKind::U32));
    for kind in [FloatKind::E2M1x2, FloatKind::E4M3] {
        let form = BlockScaledOperands {
            lhs: kind,
            rhs: kind,
            scales: FloatKind::UE8M0,
            block_value_count: 32,
        };
        let mut inputs = block_scaled_inputs_for_test(&form);
        let mut lhs = inputs.lhs.expect("lhs packed");
        let mut rhs = inputs.rhs.expect("rhs packed");
        let rhs_order =
            TileOrder::laid(&rhs.scheme, TileWords::RowByRow, (128, 8)).expect("rhs order");
        let lhs_order =
            TileOrder::laid(&rhs.scheme, TileWords::RowByRow, (128, 16)).expect("lhs order");
        lhs.operand = lhs
            .operand
            .in_tile_order(lhs_order, M, read)
            .expect("lhs tiled");
        rhs.operand = rhs
            .operand
            .in_tile_order(rhs_order, N, read)
            .expect("rhs tiled");
        inputs.lhs = Some(lhs);
        inputs.rhs = Some(rhs);
        let mut problem = MatmulRoutineProblem::packed(
            1024,
            1536,
            2560,
            ElemType::Float(FloatKind::BF16),
            inputs,
        );
        problem.stored_tiles.lhs = Some(MatmulStoredTile {
            rows: 16,
            columns: 128,
        });
        problem.stored_tiles.rhs = Some(MatmulStoredTile {
            rows: 8,
            columns: 128,
        });
        let ok: Vec<_> = CubeStagedMatmulRoutineSettings::block_scaled_list(&hw)
            .into_iter()
            .filter_map(|s| MatmulPrepared::prepare(&hw, &problem, s.into()).ok())
            .collect();
        assert!(!ok.is_empty(), "{kind:?}: expected TMA candidates");
        assert!(
            ok.iter().all(|p| {
                p.prepared_launch()
                    .contract_meta()
                    .expect("contract meta")
                    .fill_engine
                    == CopyEngine::Tma
            }),
            "{kind:?}: non-TMA candidate prepared with sub-word tiled scales"
        );
    }
}

#[test]
fn scale_words_are_declined_over_block_by_block_scales_in_tiles() {
    use crate::kernels::MATMUL_SCALE_WORDS_IN_TILES;
    use cubek_std::NVFP4_FORM;
    use cubek_std::layout::stored::BlockScales;
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

    let hw = devices::offering_block_scaled(devices::bare_h100());
    let mut inputs = block_scaled_inputs_for_test(&NVFP4_FORM);
    let mut rhs = inputs.rhs.expect("the weight is packed");
    let order = TileOrder::laid(
        &tile_order::nvfp4_scheme(),
        TileWords::BlockByBlock,
        (128, 8),
    )
    .expect("NVFP4 is tile order");
    assert_eq!(order.words(), TileWords::BlockByBlock);
    rhs.operand = rhs
        .operand
        .in_tile_order(order, N, 4)
        .expect("tile order block by block is read");
    inputs.rhs = Some(rhs);
    let problem =
        MatmulRoutineProblem::packed(128, 256, 512, ElemType::Float(FloatKind::F16), inputs);
    assert_eq!(
        problem.block_scales_for(BlockScales::Words, false),
        Err(MATMUL_SCALE_WORDS_IN_TILES)
    );
    assert!(problem.block_scales_for(BlockScales::Fields, false).is_ok());
    assert!(problem.block_scales_for(BlockScales::Words, true).is_ok());
    let mut no_tma = hw.clone();
    std::sync::Arc::make_mut(&mut no_tma.properties)
        .features
        .tma
        .clear();
    assert!(
        CubeStagedMatmulRoutineSettings::block_scaled_list(&hw)
            .into_iter()
            .all(|settings| {
                MatmulPrepared::prepare(&no_tma, &problem, settings.into()).err()
                    == Some(MATMUL_SCALE_WORDS_IN_TILES)
            }),
        "BlockByBlock tiled scales off TMA must decline with MATMUL_SCALE_WORDS_IN_TILES"
    );
}

#[test]
fn row_by_row_tiled_scales_prepare_off_tma_as_fields() {
    use cubek_std::NVFP4_FORM;
    use cubek_std::layout::stored::BlockScales;
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};

    let rtx =
        devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
    let mut row_inputs = block_scaled_inputs_for_test(&NVFP4_FORM);
    let row_order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
        .expect("NVFP4 row-by-row tile order");
    let mut row_rhs = row_inputs.rhs.expect("the weight is packed");
    row_rhs.operand = row_rhs
        .operand
        .in_tile_order(row_order, N, 4)
        .expect("row-by-row tile order is read");
    row_inputs.rhs = Some(row_rhs);
    let row_problem =
        MatmulRoutineProblem::packed(8, 5120, 4096, ElemType::Float(FloatKind::BF16), row_inputs);
    assert_eq!(
        row_problem
            .block_scales_for(BlockScales::Words, false)
            .map(|s| (s.lhs, s.rhs)),
        Ok((BlockScales::Words, BlockScales::Fields))
    );
    let planes_k_prepared: Vec<_> = CubeStagedMatmulRoutineSettings::block_scaled_list(&rtx)
        .into_iter()
        .filter(|s| s.microkernel.planes_along_k.get() > 1)
        .filter_map(|s| MatmulPrepared::prepare(&rtx, &row_problem, s.into()).ok())
        .collect();
    assert!(
        !planes_k_prepared.is_empty(),
        "RowByRow tiled NVFP4 should prepare planes_along_k > 1 settings via copy-engine fields"
    );
}

/// An NVFP4 pair in rows prepares where `K` ends inside a stage, bound as it is where `K` closes
/// every stage: its reads past `K` are masked a whole line at a time. An NVFP4 or MX pair whose
/// `K` ends inside a word of its scales and a weight in tiles stay refused, since that mask would
/// cut a line of them, and so does a region launch.
#[test]
fn a_block_scaled_pair_prepares_past_k_in_rows() {
    use crate::kernels::{
        HypercubeLastArrivalMatmulRoutineSettings, MATMUL_PACKED_WALK_PAST_K, MatmulRegion,
        MatmulRegionStrategy, MatmulWorkspaceCapacity,
    };
    use cubecl::tile::BlockScaledOperands;
    use cubek_compose::{PreparedLaunch, WorkspacePolicy};
    use cubek_std::NVFP4_FORM;
    use cubek_std::layout::stored::Packing;
    use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
    use cubek_std::matmul_dimensions::{KB, KI};

    const CLOSED: usize = 2048;
    const INSIDE_A_SCALE_WORD: usize = 2096;

    let hw = devices::offering_nvfp4(devices::without_matrix_instructions(devices::rtx_pro_6000()));
    let inputs = block_scaled_inputs_for_test(&NVFP4_FORM);
    let pair = |k, inputs| MatmulRoutineProblem::packed(512, 4096, k, F16, inputs);
    let staged = |hw: &Hardware, problem: &MatmulRoutineProblem| {
        let mut listed = CubeStagedMatmulRoutineSettings::block_scaled_list(hw);
        listed.push(CubeStagedMatmulRoutineSettings::DEFAULT);
        listed
            .into_iter()
            .map(|settings| {
                let prepared =
                    PreparedLaunch::prepare_composable(hw, problem, &settings.scope_settings());
                (settings.to_string(), prepared)
            })
            .collect::<Vec<_>>()
    };
    let shared = |problem: &MatmulRoutineProblem| {
        let problem = problem
            .clone()
            .with_workspace(MatmulWorkspaceCapacity::UNBOUNDED);
        HypercubeLastArrivalMatmulRoutineSettings::block_scaled_list(&hw)
            .into_iter()
            .map(|settings| {
                let prepared = PreparedLaunch::prepare_composable_with_workspace(
                    &hw,
                    &problem,
                    &settings.scope_settings(),
                    WorkspacePolicy::Unbounded,
                );
                (settings.to_string(), prepared)
            })
            .collect::<Vec<_>>()
    };

    for k in [2112, 8256] {
        let mut past_k = [0, 0];
        let routines = [
            (
                staged(&hw, &pair(CLOSED, inputs)),
                staged(&hw, &pair(k, inputs)),
            ),
            (shared(&pair(CLOSED, inputs)), shared(&pair(k, inputs))),
        ];
        for ((closed, uneven), past_k) in routines.into_iter().zip(&mut past_k) {
            for ((settings, closed), (_, uneven)) in closed.into_iter().zip(uneven) {
                let Ok(closed) = closed else {
                    continue;
                };
                let uneven = uneven.unwrap_or_else(|why| panic!("{settings} at k = {k}: {why:?}"));
                let closed = closed.contract_meta().expect("contract meta");
                let uneven = uneven.contract_meta().expect("contract meta");
                assert_eq!(
                    (uneven.block_scales, &uneven.stage),
                    (closed.block_scales, &closed.stage),
                    "{settings} at k = {k}"
                );
                let stage = &uneven.stage.as_ref().expect("a stage").space;
                *past_k += usize::from(!k.is_multiple_of(stage.extent(KB) * stage.extent(KI)));
            }
        }
        assert!(
            past_k.iter().all(|&count| count > 0),
            "staged and last arrival must each reach past a k of {k}: {past_k:?}"
        );
    }

    let refused = |hw: &Hardware, problem: &MatmulRoutineProblem| {
        let declines: Vec<_> = staged(hw, problem)
            .into_iter()
            .map(|(settings, prepared)| match prepared {
                Ok(_) => panic!("{settings} prepares"),
                Err(decline) => decline,
            })
            .collect();
        assert!(declines.contains(&MATMUL_PACKED_WALK_PAST_K));
    };
    refused(&hw, &pair(INSIDE_A_SCALE_WORD, inputs));
    let every_format = devices::offering_block_scaled(devices::without_matrix_instructions(
        devices::rtx_pro_6000(),
    ));
    for code in [FloatKind::E2M1x2, FloatKind::E4M3] {
        let mx = block_scaled_inputs_for_test(&BlockScaledOperands {
            lhs: code,
            rhs: code,
            scales: FloatKind::UE8M0,
            block_value_count: 32,
        });
        refused(&every_format, &pair(2112, mx));
    }

    let order = TileOrder::laid(&tile_order::nvfp4_scheme(), TileWords::RowByRow, (128, 8))
        .expect("NVFP4 lays a 128 x 8 tile");
    let mut in_tiles = inputs;
    in_tiles.rhs = inputs.rhs.map(|rhs| Packing {
        operand: rhs
            .operand
            .in_tile_order(order, N, 4)
            .expect("NVFP4 reads in tile order"),
        ..rhs
    });
    refused(&hw, &pair(2112, in_tiles));

    let declines: Vec<_> = CubeStagedRegionMatmulRoutineSettings::block_scaled_list(&hw)
        .into_iter()
        .map(|settings| {
            MatmulRegion::new(MatmulRegionStrategy::Specific(settings))
                .prepare(&hw, &pair(2112, inputs), MatmulRegionSpec::default())
                .err()
        })
        .collect();
    assert!(!declines.contains(&None), "a region launch prepares");
    assert!(declines.contains(&Some(MATMUL_PACKED_WALK_PAST_K)));
}
