//! Synthetic hardware matrix tests covering all tiled contraction scopes, fused region epilogues,
//! TMA store / sink interaction, workspace policy enforcement, and plane tile casts.

use core::num::NonZeroUsize;

use cubecl::features::{AtomicUsage, Plane, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Type, UIntKind};
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::Semiring;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::map::cube::CubeRegionMapMicrokernel;
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernelSettings, CubeStagedMatmulMicrokernelSettings, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernelSettings;
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMatmulMicrokernelSettings, PlaneFragmentRowsAlong,
    PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::tile_order::{self, TileOrder, TileWords};
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::operand::{OperandBindingSpec, StoredTileSpec};
use cubek_std::sink::{SinkContract, SinkError};
use cubek_std::tensor::Placement;
use cubek_std::{Hardware, devices};

use crate::launch::prepared::PreparedLaunch;
use crate::planning::{
    ContractMicrokernel, CubeRegionContractKind, MapMicrokernel, MicrokernelNode,
    Nvfp4OutputLayoutKind, RegionEpilogue,
};
use crate::prepare::contract::block_scaled::{BlockScaledStep, MATMUL_BLOCK_SCALED_STEP_UNWHOLE};
use crate::prepare::contract::epilogue::{
    REGION_AMAX_ATOMIC_UNSUPPORTED, REGION_EPILOGUE_UNSUPPORTED, REGION_NVFP4_LAYOUT_UNSERVED,
    REGION_NVFP4_NEEDS_E2M1_CONVERSION, REGION_NVFP4_NEEDS_E4M3_CONVERSION,
    REGION_QUANTIZED_AMAX_UNSERVED,
};
use crate::prepare::contract::specs::{
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MATMUL_WORKSPACE_REQUIRED, MATMUL_WORKSPACE_TOO_SMALL,
};
use crate::prepare::workspace::{WorkspaceBudget, WorkspacePolicy};
use crate::problem::{Composable, CompositionRecorder, MapOp};
use crate::settings::{
    CubeCompositionSettings, CubeFillEngineKind, CubeShuffleStoreKind, CubeTiledContractSettings,
    CubeTiledStoreKind, HypercubeCompositionSettings, HypercubeTiledContractSettings,
    PlaneCompositionSettings, PlaneShuffleContractSettings, PlaneStageSettings,
    PlaneTileCastSettings, ScopeSettings, UnitCompositionSettings, UnitContractSettings,
};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const F64: ElemType = ElemType::Float(FloatKind::F64);

fn hw_matrix() -> [(&'static str, Hardware); 8] {
    [
        ("rtx_pro_6000", devices::rtx_pro_6000()),
        ("h100", devices::h100()),
        ("strix_halo", devices::strix_halo()),
        ("cdna_wave64", devices::cdna_wave64()),
        ("rdna_range", devices::rdna_range()),
        ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
        ("cpu_12", devices::cpu_12()),
        (
            "lacking_every_feature",
            devices::lacking_every_feature(devices::h100()),
        ),
    ]
}

struct PlainMatmul {
    m: usize,
    n: usize,
    k: usize,
    elem: ElemType,
    rhs_col: bool,
}

impl Composable for PlainMatmul {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.m), (N, self.n), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = match self.rhs_col {
            true => recorder.input(&[N, K]),
            false => recorder.input(&[K, N]),
        };
        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.output(out);
        recorder.bind(
            OperandBindingSpec::plain(lhs, self.elem)
                .with_inner_dim(K)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.k),
                    start_bytes: 0,
                }),
        );
        let rhs_inner = match self.rhs_col {
            true => K,
            false => N,
        };
        let rhs_align = match self.rhs_col {
            true => ElemAlignment::dense_rows(self.k),
            false => ElemAlignment::dense_rows(self.n),
        };
        recorder.bind(
            OperandBindingSpec::plain(rhs, self.elem)
                .with_inner_dim(rhs_inner)
                .with_placement(Placement {
                    elem_alignment: rhs_align,
                    start_bytes: 0,
                }),
        );
        recorder.bind(
            OperandBindingSpec::plain(out, self.elem)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.n),
                    start_bytes: 0,
                }),
        );
    }
}

struct PackedRhsMatmul {
    m: usize,
    n: usize,
    k: usize,
    elem: ElemType,
    tiled: bool,
}

impl Composable for PackedRhsMatmul {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let scheme = tile_order::nvfp4_scheme();
        recorder.dims(&[(M, self.m), (N, self.n), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = recorder.input(&[K, N]);
        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.output(out);
        recorder.bind(
            OperandBindingSpec::plain(lhs, self.elem)
                .with_inner_dim(K)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.k),
                    start_bytes: 0,
                }),
        );
        let mut rhs_binding = OperandBindingSpec::stored(rhs, self.elem, scheme).with_inner_dim(K);
        if self.tiled {
            let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
                .expect("NVFP4 128x8 tile order");
            rhs_binding = rhs_binding
                .with_tile_order(order)
                .with_stored_tile(StoredTileSpec {
                    tile_row_count: 8,
                    tile_col_count: 128,
                });
        }
        recorder.bind(rhs_binding);
        recorder.bind(
            OperandBindingSpec::plain(out, self.elem)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.n),
                    start_bytes: 0,
                }),
        );
    }
}

struct BlockScaledMatmul {
    m: usize,
    n: usize,
    k: usize,
}

impl Composable for BlockScaledMatmul {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let lhs_scheme = tile_order::nvfp4_row_scheme();
        let rhs_scheme = tile_order::nvfp4_scheme();
        let rhs_order = TileOrder::laid(&rhs_scheme, TileWords::RowByRow, (128, 8))
            .expect("NVFP4 128x8 tile order");
        recorder.dims(&[(M, self.m), (N, self.n), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = recorder.input(&[K, N]);
        let out = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.output(out);
        recorder.bind(OperandBindingSpec::stored(lhs, F16, lhs_scheme).with_inner_dim(K));
        recorder.bind(
            OperandBindingSpec::stored(rhs, F16, rhs_scheme)
                .with_inner_dim(K)
                .with_tile_order(rhs_order)
                .with_stored_tile(StoredTileSpec {
                    tile_row_count: 8,
                    tile_col_count: 128,
                }),
        );
        recorder.bind(
            OperandBindingSpec::plain(out, F16)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.n),
                    start_bytes: 0,
                }),
        );
    }
}

struct PlaneTileCastFixture {
    k: usize,
    n: usize,
    out_elem: ElemType,
    tiled: bool,
}

impl Composable for PlaneTileCastFixture {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let scheme = tile_order::nvfp4_scheme();
        recorder.dims(&[(K, self.k), (N, self.n)]);
        let packed = recorder.input(&[K, N]);
        let out = recorder.map(MapOp::Cast, &[packed]);
        recorder.output(out);
        let mut in_binding =
            OperandBindingSpec::stored(packed, self.out_elem, scheme).with_inner_dim(K);
        if self.tiled {
            let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
                .expect("NVFP4 128x8 tile order");
            in_binding = in_binding.with_tile_order(order);
        }
        recorder.bind(in_binding);
        recorder.bind(
            OperandBindingSpec::plain(out, self.out_elem)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.n),
                    start_bytes: 0,
                }),
        );
    }
}

#[derive(Clone, Copy)]
enum RegionOutMode {
    Float { with_amax: bool },
    Nvfp4Rows,
    Nvfp4TileOrder { tile_k: usize, tile_rows: usize },
    Nvfp4WithAmax,
}

struct FusedGatedRegion {
    m: usize,
    n_half: usize,
    k: usize,
    packed_rhs: bool,
    mode: RegionOutMode,
}

impl Composable for FusedGatedRegion {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(M, self.m), (S, 2), (N, self.n_half), (K, self.k)]);
        let lhs = recorder.input(&[M, K]);
        let rhs = recorder.input(&[K, S, N]);
        recorder.set_roles(rhs, ColumnRoles::Pairs);
        let proj = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.set_roles(proj, ColumnRoles::Pairs);
        let gate = recorder.restrict(proj, S, 0);
        let up = recorder.restrict(proj, S, 1);
        let silu = recorder.map(MapOp::Silu, &[gate]);
        let gated = recorder.map(MapOp::Mul, &[silu, up]);

        recorder.bind(
            OperandBindingSpec::plain(lhs, F16)
                .with_inner_dim(K)
                .with_placement(Placement {
                    elem_alignment: ElemAlignment::dense_rows(self.k),
                    start_bytes: 0,
                }),
        );
        if self.packed_rhs {
            let scheme = tile_order::nvfp4_scheme();
            let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
                .expect("NVFP4 tile order")
                .in_roles(ColumnRoles::Pairs);
            recorder.bind(
                OperandBindingSpec::stored(rhs, F16, scheme)
                    .with_inner_dim(K)
                    .with_tile_order(order)
                    .with_stored_tile(StoredTileSpec {
                        tile_row_count: 8,
                        tile_col_count: 128,
                    }),
            );
        } else {
            recorder.bind(
                OperandBindingSpec::plain(rhs, F16)
                    .with_inner_dim(N)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(2 * self.n_half),
                        start_bytes: 0,
                    }),
            );
        }

        match self.mode {
            RegionOutMode::Float { with_amax } => {
                recorder.output(gated);
                recorder.bind(
                    OperandBindingSpec::plain(gated, F16)
                        .with_inner_dim(N)
                        .with_placement(Placement {
                            elem_alignment: ElemAlignment::dense_rows(self.n_half),
                            start_bytes: 0,
                        }),
                );
                if with_amax {
                    let amax = recorder.reduce(gated, Algebra::MaxAbs, &[M, N]);
                    recorder.output(amax);
                    recorder.bind_plain(amax, F32);
                }
            }
            RegionOutMode::Nvfp4Rows => {
                let q = recorder.map(
                    MapOp::QuantizeTo {
                        target_scheme: QuantScheme::nvfp4(),
                    },
                    &[gated],
                );
                recorder.output(q);
                recorder.bind(OperandBindingSpec::stored(q, F16, QuantScheme::nvfp4()));
            }
            RegionOutMode::Nvfp4TileOrder { tile_k, tile_rows } => {
                let q = recorder.map(
                    MapOp::QuantizeTo {
                        target_scheme: QuantScheme::nvfp4(),
                    },
                    &[gated],
                );
                recorder.output(q);
                recorder.bind(
                    OperandBindingSpec::stored(q, F16, QuantScheme::nvfp4()).with_stored_tile(
                        StoredTileSpec {
                            tile_row_count: tile_rows as u32,
                            tile_col_count: tile_k as u32,
                        },
                    ),
                );
            }
            RegionOutMode::Nvfp4WithAmax => {
                let q = recorder.map(
                    MapOp::QuantizeTo {
                        target_scheme: QuantScheme::nvfp4(),
                    },
                    &[gated],
                );
                let amax = recorder.reduce(gated, Algebra::MaxAbs, &[M, N]);
                recorder.output(q).output(amax);
                recorder.bind(OperandBindingSpec::stored(q, F16, QuantScheme::nvfp4()));
                recorder.bind_plain(amax, F32);
            }
        }
    }
}

fn unit_registers_settings() -> ScopeSettings {
    ScopeSettings::Unit(UnitCompositionSettings {
        contract: Some(UnitContractSettings::Registers {
            microkernel: UnitRegistersMatmulMicrokernelSettings::DEFAULT,
            planes: MatmulPlaneLayout::new(4, 1),
            blocks_per_plane_count: NonZeroUsize::new(32).unwrap(),
            cube_order: CubeOrder::RowMajor,
        }),
        ..UnitCompositionSettings::DEFAULT
    })
}

fn unit_whole_k_settings() -> ScopeSettings {
    ScopeSettings::Unit(UnitCompositionSettings {
        contract: Some(UnitContractSettings::WholeK {
            block_col_count: NonZeroUsize::MIN,
            block_depth_count: NonZeroUsize::new(8).unwrap(),
            plane_count: NonZeroUsize::new(4).unwrap(),
            blocks_per_plane_count: NonZeroUsize::new(8).unwrap(),
        }),
        ..UnitCompositionSettings::DEFAULT
    })
}

fn prepare_est<P: Composable + ?Sized>(
    hw: &Hardware,
    problem: &P,
    settings: &ScopeSettings,
) -> Result<PreparedLaunch, cubecl::tile::launch::Decline> {
    PreparedLaunch::prepare_composable_estimated(
        hw,
        problem,
        settings,
        WorkspacePolicy::Absent,
        None,
    )
}

fn plane_shuffle_settings(packed: bool) -> ScopeSettings {
    let mk = match packed {
        true => PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
        false => PlaneShuffleMatmulMicrokernelSettings::DEFAULT,
    };
    ScopeSettings::Plane(PlaneCompositionSettings {
        stage: Some(PlaneStageSettings::ShuffleContract(
            PlaneShuffleContractSettings {
                microkernel: mk,
                plane_count: NonZeroUsize::new(4).unwrap(),
                planes_per_worker_count: None,
            },
        )),
        ..PlaneCompositionSettings::DEFAULT
    })
}

fn plane_tile_cast_settings() -> ScopeSettings {
    ScopeSettings::Plane(PlaneCompositionSettings {
        stage: Some(PlaneStageSettings::TileCast(PlaneTileCastSettings {
            microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
            plane_count: NonZeroUsize::new(4).unwrap(),
        })),
        ..PlaneCompositionSettings::DEFAULT
    })
}

fn cube_staged_settings(
    microkernel: CubeStagedMatmulMicrokernelSettings,
    fill_engine: CubeFillEngineKind,
    filling_planes_count: usize,
    store: CubeTiledStoreKind,
) -> ScopeSettings {
    ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Staged {
            microkernel,
            fill_engine,
            filling_planes_count,
            store,
            cube_order: CubeOrder::RowMajor,
        }),
        ..CubeCompositionSettings::DEFAULT
    })
}

#[test]
fn unit_registers_and_whole_k_prepare_across_entire_hardware_matrix() {
    let reg_problem = PlainMatmul {
        m: 64,
        n: 64,
        k: 64,
        elem: F16,
        rhs_col: false,
    };
    let whole_k_problem = PlainMatmul {
        m: 4,
        n: 128,
        k: 128,
        elem: F16,
        rhs_col: true,
    };
    let reg_settings = unit_registers_settings();
    let wk_settings = unit_whole_k_settings();

    for (name, hw) in hw_matrix() {
        let reg = prepare_est(&hw, &reg_problem, &reg_settings)
            .unwrap_or_else(|e| panic!("UnitRegisters must succeed on {name}: {e:?}"));
        assert!(matches!(
            reg.blueprint().node_at(0),
            Some(MicrokernelNode::Contract(
                ContractMicrokernel::UnitRegisters(_)
            ))
        ));
        assert!(reg.operand_widths().is_some());
        assert!(reg.estimate().is_some_and(|e| e.staging.is_some()));

        let wk = prepare_est(&hw, &whole_k_problem, &wk_settings)
            .unwrap_or_else(|e| panic!("UnitWholeK must succeed on {name}: {e:?}"));
        assert!(matches!(
            wk.blueprint().node_at(0),
            Some(MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(
                _
            )))
        ));
        assert!(wk.estimate().is_some_and(|e| e.staging.is_some()));
    }
}

#[test]
fn plane_shuffle_and_plane_tile_cast_matrix() {
    let float_problem = PlainMatmul {
        m: 4,
        n: 128,
        k: 128,
        elem: F16,
        rhs_col: true,
    };
    let packed_problem = PackedRhsMatmul {
        m: 4,
        n: 128,
        k: 256,
        elem: F16,
        tiled: true,
    };
    let cast_problem = PlaneTileCastFixture {
        k: 256,
        n: 128,
        out_elem: F16,
        tiled: true,
    };

    for (name, hw) in hw_matrix() {
        let committed_plane = hw.plane_size().is_ok();
        let float_res = prepare_est(&hw, &float_problem, &plane_shuffle_settings(false));
        let packed_res = prepare_est(&hw, &packed_problem, &plane_shuffle_settings(true));
        let cast_res = prepare_est(&hw, &cast_problem, &plane_tile_cast_settings());

        if committed_plane {
            let p = packed_res
                .unwrap_or_else(|e| panic!("PlaneShuffle packed must succeed on {name}: {e:?}"));
            assert!(matches!(
                p.blueprint().node_at(0),
                Some(MicrokernelNode::Contract(
                    ContractMicrokernel::PlaneShuffle(_)
                ))
            ));
            let c =
                cast_res.unwrap_or_else(|e| panic!("PlaneTileCast must succeed on {name}: {e:?}"));
            assert!(matches!(
                c.blueprint().node_at(0),
                Some(MicrokernelNode::Map(MapMicrokernel::PlaneTileCast))
            ));
            assert!(c.operand_widths().is_some());
            assert!(c.estimate().is_some_and(|e| e.staging.is_some()));
        } else {
            let err = float_res.expect_err(&format!("PlaneShuffle float must decline on {name}"));
            assert!(!err.is_broken());
            let err = packed_res.expect_err(&format!("PlaneShuffle packed must decline on {name}"));
            assert!(!err.is_broken());
            let err = cast_res.expect_err(&format!("PlaneTileCast must decline on {name}"));
            assert!(!err.is_broken());
        }
    }

    // Unverified float output element declines cleanly.
    let bad_cast = PlaneTileCastFixture {
        k: 256,
        n: 128,
        out_elem: F64,
        tiled: false,
    };
    let err = PreparedLaunch::prepare_composable(
        &devices::h100(),
        &bad_cast,
        &plane_tile_cast_settings(),
    )
    .expect_err("PlaneTileCast rejects f64 output");
    assert_eq!(err, MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
}

#[test]
fn cube_staged_variants_and_tma_sink_decline_matrix() {
    let problem = PlainMatmul {
        m: 128,
        n: 128,
        k: 128,
        elem: F16,
        rhs_col: true,
    };
    let frag_auto = cube_staged_settings(
        CubeStagedMatmulMicrokernelSettings::DEFAULT,
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Fragments,
    );
    let tma_store_mk = CubeStagedMatmulMicrokernelSettings::boxed(
        PlaneFragmentMatmulMicrokernelSettings::grid(2, 4, 4),
        MatmulPlaneLayout::new(2, 2),
    )
    .pipelined(Pipelining::TRIPLE);
    let tma_store_settings = cube_staged_settings(
        tma_store_mk,
        CubeFillEngineKind::Tma,
        1,
        CubeTiledStoreKind::Tma,
    );
    let region_settings = cube_staged_settings(
        tma_store_mk,
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Region,
    );

    for (name, hw) in hw_matrix() {
        let frag = prepare_est(&hw, &problem, &frag_auto);
        if hw.offers_matrix_instruction() && hw.plane_size().is_ok() {
            let prepared = frag
                .unwrap_or_else(|e| panic!("CubeStaged Fragments must succeed on {name}: {e:?}"));
            assert!(!prepared.uses_tma_store());
            assert!(!prepared.supports_region_handoff());
            assert!(matches!(
                prepared.blueprint().node_at(0),
                Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(
                    _
                )))
            ));
        } else {
            let err = frag.expect_err(&format!("CubeStaged Fragments must decline on {name}"));
            assert!(!err.is_broken());
        }

        let tma = PreparedLaunch::prepare_composable(&hw, &problem, &tma_store_settings);
        if hw.bulk_tensor_copy() && hw.offers_matrix_instruction() && hw.plane_size().is_ok() {
            let prepared = tma
                .unwrap_or_else(|e| panic!("CubeStaged TMA store must succeed on {name}: {e:?}"));
            assert!(prepared.uses_tma_store());
            assert!(!prepared.supports_region_handoff());
        } else {
            let err = tma.expect_err(&format!("CubeStaged TMA store must decline on {name}"));
            assert!(!err.is_broken());
        }
    }

    // Critical TMA + SinkContract invariant: declines cleanly with SinkUnsupported.
    let h100 = devices::h100();
    let contract = SinkContract::default();
    let err = PreparedLaunch::prepare_composable_with_contract(
        &h100,
        &problem,
        &tma_store_settings,
        WorkspacePolicy::Absent,
        Some(&contract),
    )
    .expect_err("TMA store must decline when SinkContract is attached");
    assert_eq!(err, SinkError::SinkUnsupported.into_decline());

    // Region store sets supports_region_handoff = true and accepts region-handoff SinkContract.
    let region_contract = SinkContract {
        require_region_handoff: true,
        ..SinkContract::default()
    };
    let region_prepared = PreparedLaunch::prepare_composable_with_contract(
        &h100,
        &problem,
        &region_settings,
        WorkspacePolicy::Absent,
        Some(&region_contract),
    )
    .expect("CubeStaged Region accepts region-handoff SinkContract");
    assert!(!region_prepared.uses_tma_store());
    assert!(region_prepared.supports_region_handoff());

    let hc_settings = ScopeSettings::Hypercube(HypercubeCompositionSettings {
        contract: Some(HypercubeTiledContractSettings::Staged {
            microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
            cubes_per_worker_count: NonZeroUsize::new(4).expect("nonzero"),
        }),
        ..HypercubeCompositionSettings::DEFAULT
    });
    let sink_contract = SinkContract {
        requires_uniform_control_flow: true,
        single_write_per_cell: true,
        allow_plane_group_region: true,
        ..SinkContract::default()
    };
    let hc_prepared = PreparedLaunch::prepare_composable_with_contract(
        &h100,
        &problem,
        &hc_settings,
        WorkspacePolicy::Unbounded,
        Some(&sink_contract),
    )
    .expect("HypercubeStaged accepts SinkContract");
    assert!(hc_prepared.supports_sink());
    assert!(!hc_prepared.uses_tma_store());
}

#[test]
fn cube_staged_wgmma_accepts_h100_and_declines_non_wgmma_devices() {
    let col_problem = PlainMatmul {
        m: 256,
        n: 256,
        k: 128,
        elem: F16,
        rhs_col: true,
    };
    let row_problem = PlainMatmul {
        rhs_col: false,
        ..col_problem
    };
    let wgmma_settings = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::StagedWgmma {
            microkernel: CubeStagedMatmulMicrokernelSettings::boxed(
                PlaneFragmentMatmulMicrokernelSettings::grid(1, 16, 4),
                MatmulPlaneLayout::new(2, 1),
            )
            .pipelined(Pipelining::DOUBLE)
            .held_by(ComputeScope::MMA_PLANE_GROUP),
            cube_order: CubeOrder::RowMajor,
        }),
        ..CubeCompositionSettings::DEFAULT
    });

    for (name, hw) in hw_matrix() {
        let has_wgmma = hw.bulk_tensor_copy()
            && hw.plane_size().is_ok()
            && hw.properties.features.matmul.wgmma.iter().next().is_some();
        let res = PreparedLaunch::prepare_composable(&hw, &col_problem, &wgmma_settings);
        if has_wgmma {
            let prepared =
                res.unwrap_or_else(|e| panic!("CubeStagedWgmma must succeed on {name}: {e:?}"));
            assert!(matches!(
                prepared.blueprint().node_at(0),
                Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(
                    _
                )))
            ));
            // Row-major rhs declines cleanly on H100.
            let row_err = PreparedLaunch::prepare_composable(&hw, &row_problem, &wgmma_settings)
                .expect_err("CubeStagedWgmma declines row-major rhs");
            assert!(!row_err.is_broken());
        } else {
            let err = res.expect_err(&format!("CubeStagedWgmma must decline on {name}"));
            assert!(!err.is_broken());
        }
    }
}

#[test]
fn cube_staged_block_scaled_prepares_on_nvfp4_blackwell() {
    use cubek_microkernel::matmul::MatmulOperands;
    use cubek_std::layout::stored::{Operand, Packing};

    let blackwell = devices::offering_nvfp4(devices::rtx_pro_6000());
    let problem = BlockScaledMatmul {
        m: 128,
        n: 128,
        k: 512,
    };
    let lhs_scheme = tile_order::nvfp4_row_scheme();
    let rhs_scheme = tile_order::nvfp4_scheme();
    let rhs_order = TileOrder::laid(&rhs_scheme, TileWords::RowByRow, (128, 8))
        .expect("NVFP4 128x8 tile order");
    let packings = MatmulOperands {
        lhs: Some(Packing {
            operand: Operand::of_scheme(&lhs_scheme, K, [M, K]).expect("lhs NVFP4"),
            scheme: lhs_scheme,
        }),
        rhs: Some(Packing {
            operand: Operand::of_scheme(&rhs_scheme, K, [K, N])
                .expect("rhs NVFP4")
                .in_tile_order(
                    rhs_order,
                    N,
                    blackwell.load_values(ElemType::UInt(UIntKind::U32)),
                )
                .expect("rhs tile order"),
            scheme: rhs_scheme,
        }),
        out: None,
    };
    let region = BlockScaledStep::resolve(&blackwell, &packings)
        .expect("Blackwell offers NVFP4 step")
        .region;
    let calls = |count: usize, dim| NonZeroUsize::new(count * region.instructions(dim)).unwrap();
    let mk = CubeStagedMatmulMicrokernelSettings {
        plane: PlaneFragmentMatmulMicrokernelSettings {
            along_m: calls(2, M),
            along_n: calls(4, N),
            depth: calls(1, K),
            ..PlaneFragmentMatmulMicrokernelSettings::DEFAULT
        },
        planes: MatmulPlaneLayout::new(2, 4),
        planes_along_k: NonZeroUsize::MIN,
        pipelining: Pipelining::TRIPLE,
        ..CubeStagedMatmulMicrokernelSettings::DEFAULT
    };
    let settings = cube_staged_settings(
        mk,
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Fragments,
    );
    let prepared = prepare_est(&blackwell, &problem, &settings)
        .expect("block-scaled NVFP4 CubeStaged prepares on RTX PRO 6000");
    assert!(matches!(
        prepared.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(
            _
        )))
    ));
    assert!(prepared.estimate().is_some_and(|e| e.staging.is_some()));

    // Unwhole K step declines with MATMUL_BLOCK_SCALED_STEP_UNWHOLE.
    let unwhole_mk = CubeStagedMatmulMicrokernelSettings {
        plane: PlaneFragmentMatmulMicrokernelSettings {
            depth: NonZeroUsize::MIN,
            ..mk.plane
        },
        ..mk
    };
    let unwhole_settings = cube_staged_settings(
        unwhole_mk,
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Fragments,
    );
    assert_eq!(
        PreparedLaunch::prepare_composable(&blackwell, &problem, &unwhole_settings).unwrap_err(),
        MATMUL_BLOCK_SCALED_STEP_UNWHOLE
    );

    // Non-block-scaled device declines cleanly.
    let err = PreparedLaunch::prepare_composable(&devices::strix_halo(), &problem, &settings)
        .expect_err("block-scaled NVFP4 declines on Strix Halo");
    assert!(!err.is_broken());
}

#[test]
fn cube_shuffle_direct_and_persistent_matrix() {
    let float_problem = PlainMatmul {
        m: 4,
        n: 128,
        k: 256,
        elem: F16,
        rhs_col: true,
    };
    let packed_problem = PackedRhsMatmul {
        m: 4,
        n: 256,
        k: 8192,
        elem: F16,
        tiled: true,
    };
    let direct_float = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Shuffle {
            microkernel: CubeShuffleMatmulMicrokernelSettings::DEFAULT,
            cubes_per_worker_count: None,
            store: CubeShuffleStoreKind::Direct,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    let persistent_packed = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Shuffle {
            microkernel: CubeShuffleMatmulMicrokernelSettings::PACKED,
            cubes_per_worker_count: Some(NonZeroUsize::new(2).unwrap()),
            store: CubeShuffleStoreKind::Direct,
        }),
        ..CubeCompositionSettings::DEFAULT
    });

    for (name, hw) in hw_matrix() {
        let res = prepare_est(&hw, &float_problem, &direct_float);
        if hw.plane_size().is_ok() {
            let p =
                res.unwrap_or_else(|e| panic!("CubeShuffle direct must succeed on {name}: {e:?}"));
            assert!(matches!(
                p.blueprint().node_at(0),
                Some(MicrokernelNode::Contract(
                    ContractMicrokernel::CubeShuffle {
                        persistent: false,
                        ..
                    }
                ))
            ));
        } else {
            let err = res.expect_err(&format!("CubeShuffle direct must decline on {name}"));
            assert!(!err.is_broken());
        }

        let pers = prepare_est(&hw, &packed_problem, &persistent_packed);
        if hw.plane_size().is_ok() && hw.workers().is_some_and(|w| w > 0) {
            let p = pers.unwrap_or_else(|e| {
                panic!("CubeShuffle persistent packed must succeed on {name}: {e:?}")
            });
            assert!(matches!(
                p.blueprint().node_at(0),
                Some(MicrokernelNode::Contract(
                    ContractMicrokernel::CubeShuffle {
                        persistent: true,
                        ..
                    }
                ))
            ));
        } else {
            let err = pers.expect_err(&format!(
                "CubeShuffle persistent packed must decline on {name}"
            ));
            assert!(!err.is_broken());
        }
    }
}

#[test]
fn hypercube_staged_and_shuffle_workspace_policy_and_hardware_matrix() {
    let float_problem = PlainMatmul {
        m: 128,
        n: 128,
        k: 512,
        elem: F16,
        rhs_col: false,
    };
    let hc_staged = ScopeSettings::Hypercube(HypercubeCompositionSettings {
        contract: Some(HypercubeTiledContractSettings::Staged {
            microkernel: HypercubeStagedMatmulMicrokernelSettings::CUBE_BOX,
            cubes_per_worker_count: NonZeroUsize::new(2).unwrap(),
        }),
        ..HypercubeCompositionSettings::DEFAULT
    });

    let h100 = devices::h100();
    // WorkspacePolicy::Absent declines with MATMUL_WORKSPACE_REQUIRED.
    let err = PreparedLaunch::prepare_composable_with_workspace(
        &h100,
        &float_problem,
        &hc_staged,
        WorkspacePolicy::Absent,
    )
    .expect_err("HypercubeStaged requires workspace");
    assert_eq!(err, MATMUL_WORKSPACE_REQUIRED);

    // WorkspacePolicy::Unbounded succeeds and returns exact WorkspaceLayout.
    let unbounded = PreparedLaunch::prepare_composable_with_workspace(
        &h100,
        &float_problem,
        &hc_staged,
        WorkspacePolicy::Unbounded,
    )
    .expect("HypercubeStaged prepares with unbounded workspace");
    let layout = unbounded
        .workspace_layout()
        .expect("HypercubeStaged exposes workspace_layout");
    assert!(layout.partials_bytes > 0);
    assert!(layout.arrivals_bytes > 0);
    assert_eq!(unbounded.workspace_bytes(), layout.partials_bytes);
    assert!(matches!(
        unbounded.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::HypercubeStaged(_)
        ))
    ));

    // Tiny bounded workspace declines with MATMUL_WORKSPACE_TOO_SMALL.
    let tiny = WorkspaceBudget {
        value_count: 1,
        index_count: 0,
        arrival_count: 1,
        partials_start_bytes: 0,
        partial_indices_start_bytes: 0,
        arrivals_start_bytes: 0,
    };
    let err = PreparedLaunch::prepare_composable_with_workspace(
        &h100,
        &float_problem,
        &hc_staged,
        WorkspacePolicy::Bounded(tiny),
    )
    .expect_err("tiny workspace declines");
    assert_eq!(err, MATMUL_WORKSPACE_TOO_SMALL);

    // Exact-fit bounded workspace succeeds.
    let exact = WorkspaceBudget {
        value_count: layout.value_count,
        index_count: 0,
        arrival_count: layout.arrival_count,
        partials_start_bytes: 0,
        partial_indices_start_bytes: 0,
        arrivals_start_bytes: 0,
    };
    assert!(
        PreparedLaunch::prepare_composable_with_workspace(
            &h100,
            &float_problem,
            &hc_staged,
            WorkspacePolicy::Bounded(exact),
        )
        .is_ok()
    );

    // Hardware matrix decline checks for HypercubeStaged.
    for (name, hw) in hw_matrix() {
        let res = PreparedLaunch::prepare_composable_with_workspace(
            &hw,
            &float_problem,
            &hc_staged,
            WorkspacePolicy::Unbounded,
        );
        let expects_ok = hw.properties.features.device_memory_scope
            && hw.workers().is_some_and(|w| w > 0)
            && hw.offers_matrix_instruction()
            && hw.plane_size().is_ok();
        if expects_ok {
            assert!(
                res.is_ok(),
                "HypercubeStaged should succeed on {name}: {res:?}"
            );
        } else {
            let err = res.expect_err(&format!("HypercubeStaged must decline on {name}"));
            assert!(!err.is_broken());
        }
    }

    // HypercubeShuffle over packed NVFP4 on RTX PRO 6000.
    let blackwell = devices::rtx_pro_6000();
    let packed_problem = PackedRhsMatmul {
        m: 8,
        n: 256,
        k: 512,
        elem: F16,
        tiled: true,
    };
    let hc_shuffle = ScopeSettings::Hypercube(HypercubeCompositionSettings {
        contract: Some(HypercubeTiledContractSettings::Shuffle {
            microkernel: CubeShuffleMatmulMicrokernelSettings::fragments_grid(
                1,
                2,
                8,
                2,
                PlaneFragmentRowsAlong::M,
            ),
            cubes_per_worker_count: NonZeroUsize::new(2).unwrap(),
        }),
        ..HypercubeCompositionSettings::DEFAULT
    });
    let err = PreparedLaunch::prepare_composable_with_workspace(
        &blackwell,
        &packed_problem,
        &hc_shuffle,
        WorkspacePolicy::Absent,
    )
    .expect_err("HypercubeShuffle requires workspace");
    assert_eq!(err, MATMUL_WORKSPACE_REQUIRED);

    let prepared_shuffle = PreparedLaunch::prepare_composable_with_workspace(
        &blackwell,
        &packed_problem,
        &hc_shuffle,
        WorkspacePolicy::Unbounded,
    )
    .expect("HypercubeShuffle prepares on RTX PRO 6000");
    let shuffle_layout = prepared_shuffle
        .workspace_layout()
        .expect("HypercubeShuffle exposes workspace_layout");
    assert!(shuffle_layout.partials_bytes > 0);
    assert!(shuffle_layout.arrivals_bytes > 0);
    assert!(matches!(
        prepared_shuffle.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::HypercubeShuffle(_)
        ))
    ));
}

#[test]
fn cube_region_contract_float_amax_and_nvfp4_modes() {
    let blackwell = devices::rtx_pro_6000();
    let staged_mk =
        CubeStagedMatmulMicrokernelSettings::in_steps((2, 4), (2, 2), Pipelining::DOUBLE)
            .stage_steps(2);
    let staged_region = cube_staged_settings(
        staged_mk,
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Region,
    );

    // 1. Float without amax (paired tile-ordered NVFP4 weight).
    let float_no_amax = FusedGatedRegion {
        m: 64,
        n_half: 128,
        k: 256,
        packed_rhs: true,
        mode: RegionOutMode::Float { with_amax: false },
    };
    let p_plain = prepare_est(&blackwell, &float_no_amax, &staged_region)
        .expect("CubeRegionContract float prepares");
    assert!(p_plain.supports_region_handoff());
    assert!(matches!(
        p_plain.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::CubeRegionContract(node)
        )) if matches!(node.contract, CubeRegionContractKind::Staged(_))
            && matches!(node.epilogue, RegionEpilogue::Float { with_amax: false, .. })
    ));

    // 2. Float with amax: reserves AMAX_SHARED_BYTES on top of base shared memory.
    let float_amax = FusedGatedRegion {
        mode: RegionOutMode::Float { with_amax: true },
        ..float_no_amax
    };
    let p_amax = prepare_est(&blackwell, &float_amax, &staged_region)
        .expect("CubeRegionContract float+amax prepares");
    assert_eq!(
        p_amax.grid().shared_memory,
        p_plain.grid().shared_memory + CubeRegionMapMicrokernel::AMAX_SHARED_BYTES
    );
    assert!(matches!(
        p_amax.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::CubeRegionContract(node)
        )) if matches!(node.epilogue, RegionEpilogue::Float { with_amax: true, .. })
    ));

    // Missing MinMax atomic declines cleanly.
    let mut no_minmax = devices::rtx_pro_6000();
    let u32_atomic = Type::atomic(ElemType::UInt(UIntKind::U32));
    devices::features(&mut no_minmax)
        .types
        .atomic
        .insert(u32_atomic, AtomicUsage::Add | AtomicUsage::LoadStore);
    let err = PreparedLaunch::prepare_composable(&no_minmax, &float_amax, &staged_region)
        .expect_err("amax declines without MinMax atomics");
    assert_eq!(err, REGION_AMAX_ATOMIC_UNSUPPORTED);

    // 3. NVFP4 Rows and NVFP4 TileOrder.
    let nvfp4_rows = FusedGatedRegion {
        m: 64,
        n_half: 128,
        k: 256,
        packed_rhs: true,
        mode: RegionOutMode::Nvfp4Rows,
    };
    let p_nvfp4_rows = prepare_est(&blackwell, &nvfp4_rows, &staged_region)
        .expect("CubeRegionContract NVFP4 Rows prepares on Blackwell");
    assert!(matches!(
        p_nvfp4_rows.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::CubeRegionContract(node)
        )) if matches!(
            node.epilogue,
            RegionEpilogue::Nvfp4 {
                layout: Nvfp4OutputLayoutKind::Rows,
                ..
            }
        )
    ));

    let nvfp4_tiled = FusedGatedRegion {
        mode: RegionOutMode::Nvfp4TileOrder {
            tile_k: 128,
            tile_rows: 8,
        },
        ..nvfp4_rows
    };
    let p_nvfp4_tiled =
        PreparedLaunch::prepare_composable(&blackwell, &nvfp4_tiled, &staged_region)
            .expect("CubeRegionContract NVFP4 TileOrder prepares on Blackwell");
    assert!(matches!(
        p_nvfp4_tiled.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::CubeRegionContract(node)
        )) if matches!(
            node.epilogue,
            RegionEpilogue::Nvfp4 {
                layout: Nvfp4OutputLayoutKind::TileOrder {
                    tile_k_count: 128,
                    tile_row_count: 8,
                },
                ..
            }
        )
    ));

    // NVFP4 declines on unaligned columns, missing conversions, and QuantizeTo + MaxAbs.
    let bad_cols = FusedGatedRegion {
        n_half: 96,
        ..nvfp4_rows
    };
    assert_eq!(
        PreparedLaunch::prepare_composable(&blackwell, &bad_cols, &staged_region).unwrap_err(),
        REGION_NVFP4_LAYOUT_UNSERVED
    );

    let bad_combo = FusedGatedRegion {
        mode: RegionOutMode::Nvfp4WithAmax,
        ..nvfp4_rows
    };
    assert_eq!(
        PreparedLaunch::prepare_composable(&blackwell, &bad_combo, &staged_region).unwrap_err(),
        REGION_QUANTIZED_AMAX_UNSERVED
    );

    let mut no_e2m1 = devices::rtx_pro_6000();
    if let Some(usage) = devices::features(&mut no_e2m1)
        .types
        .elem
        .get_mut(&ElemType::Float(FloatKind::E2M1x2))
    {
        usage.remove(TypeUsage::Conversion);
    }
    assert_eq!(
        PreparedLaunch::prepare_composable(&no_e2m1, &nvfp4_rows, &staged_region).unwrap_err(),
        REGION_NVFP4_NEEDS_E2M1_CONVERSION
    );

    let mut no_e4m3 = devices::rtx_pro_6000();
    if let Some(usage) = devices::features(&mut no_e4m3)
        .types
        .elem
        .get_mut(&ElemType::Float(FloatKind::E4M3))
    {
        usage.remove(TypeUsage::Conversion);
    }
    assert_eq!(
        PreparedLaunch::prepare_composable(&no_e4m3, &nvfp4_rows, &staged_region).unwrap_err(),
        REGION_NVFP4_NEEDS_E4M3_CONVERSION
    );

    let mut no_plane_ops = devices::rtx_pro_6000();
    devices::features(&mut no_plane_ops)
        .plane
        .remove(Plane::Ops);
    let err = PreparedLaunch::prepare_composable(&no_plane_ops, &nvfp4_rows, &staged_region)
        .expect_err("NVFP4 declines without Plane::Ops");
    assert!(!err.is_broken());

    // 4. CubeShuffle Region with paired packed NVFP4 weight + fused SwiGLU epilogue.
    let shuffle_region_problem = FusedGatedRegion {
        m: 8,
        n_half: 128,
        k: 8192,
        packed_rhs: true,
        mode: RegionOutMode::Float { with_amax: false },
    };
    let shuffle_region_settings = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Shuffle {
            microkernel: CubeShuffleMatmulMicrokernelSettings::PACKED,
            cubes_per_worker_count: None,
            store: CubeShuffleStoreKind::Region,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    let p_shuffle = prepare_est(
        &blackwell,
        &shuffle_region_problem,
        &shuffle_region_settings,
    )
    .expect("CubeShuffle Region with fused SwiGLU prepares on Blackwell");
    assert!(p_shuffle.supports_region_handoff());
    assert!(matches!(
        p_shuffle.blueprint().node_at(0),
        Some(MicrokernelNode::Contract(
            ContractMicrokernel::CubeRegionContract(node)
        )) if matches!(node.contract, CubeRegionContractKind::Shuffle { .. })
            && matches!(node.epilogue, RegionEpilogue::Float { with_amax: false, .. })
    ));
}

#[test]
fn plane_tile_cast_honors_out_binding_placement() {
    use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};

    struct PlacedTileCast {
        k: usize,
        n: usize,
        placement: Placement,
    }
    impl Composable for PlacedTileCast {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            let scheme = QuantScheme::default()
                .with_value(QuantValue::Q8S)
                .with_levels([BlockScale::per_block([1, 32], ScaleDtype::F16)])
                .with_store(QuantStore::PackedU32(0));
            recorder.dims(&[(K, self.k), (N, self.n)]);
            let packed = recorder.input(&[K, N]);
            let out = recorder.map(MapOp::Cast, &[packed]);
            recorder.output(out);
            recorder.bind(OperandBindingSpec::stored(packed, F16, scheme).with_inner_dim(N));
            recorder.bind(
                OperandBindingSpec::plain(out, F16)
                    .with_inner_dim(N)
                    .with_placement(self.placement),
            );
        }
    }
    let hw = devices::h100();
    let settings = plane_tile_cast_settings();
    let aligned = PreparedLaunch::prepare_composable(
        &hw,
        &PlacedTileCast {
            k: 256,
            n: 128,
            placement: Placement {
                elem_alignment: ElemAlignment::dense_rows(128),
                start_bytes: 0,
            },
        },
        &settings,
    )
    .expect("aligned tile cast prepares");
    let unaligned = PreparedLaunch::prepare_composable(
        &hw,
        &PlacedTileCast {
            k: 256,
            n: 128,
            placement: Placement {
                elem_alignment: ElemAlignment::ONE,
                start_bytes: 2,
            },
        },
        &settings,
    )
    .expect("unaligned tile cast prepares");
    assert!(
        aligned.width() > 1,
        "dense aligned tile cast along N should vectorize (got {})",
        aligned.width()
    );
    assert_eq!(
        unaligned.width(),
        1,
        "elem_alignment=ONE / start_bytes=2 must constrain output width to 1"
    );
}

#[test]
fn plane_tile_cast_admits_row_packed_nk_weights() {
    use cubecl::quant::scheme::{BlockScale, BlockSize, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::layout::stored::OuterScaleSpread;

    struct RowPackedTileCast;
    impl Composable for RowPackedTileCast {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            let scheme = QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_levels([
                    BlockScale::per_block([1, 16], ScaleDtype::UE4M3),
                    BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
                ])
                .with_store(QuantStore::PackedU32(8));
            recorder.dims(&[(K, 128), (N, 96)]);
            let packed = recorder.input(&[K, N]);
            let out = recorder.map(MapOp::Cast, &[packed]);
            recorder.output(out);
            let mut in_spec = OperandBindingSpec::stored(packed, F32, scheme).with_inner_dim(K);
            in_spec.outer_scale_spread = OuterScaleSpread::PerRow;
            recorder.bind(in_spec);
            recorder.bind(
                OperandBindingSpec::plain(out, F32)
                    .with_inner_dim(N)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(96),
                        start_bytes: 0,
                    }),
            );
        }
    }

    let hw = devices::rtx_pro_6000();
    let prepared =
        PreparedLaunch::prepare_composable(&hw, &RowPackedTileCast, &plane_tile_cast_settings())
            .expect("row-packed [N, K] weight with per-row outer scale prepares via PlaneTileCast");
    assert!(prepared.operand_widths().is_some());
}

#[test]
fn cube_region_contract_declines_batched_epilogue() {
    use cubek_std::matmul_dimensions::batch_dimension;

    struct BatchedFusedGatedRegion;
    impl Composable for BatchedFusedGatedRegion {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            let b0 = batch_dimension(0);
            recorder.dims(&[(b0, 2), (M, 64), (S, 2), (N, 128), (K, 256)]);
            let lhs = recorder.input(&[b0, M, K]);
            let rhs = recorder.input(&[K, S, N]);
            recorder.set_roles(rhs, ColumnRoles::Pairs);
            let proj = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
            recorder.set_roles(proj, ColumnRoles::Pairs);
            let gate = recorder.restrict(proj, S, 0);
            let up = recorder.restrict(proj, S, 1);
            let silu = recorder.map(MapOp::Silu, &[gate]);
            let gated = recorder.map(MapOp::Mul, &[silu, up]);
            recorder.output(gated);
            recorder.bind(
                OperandBindingSpec::plain(lhs, F16)
                    .with_inner_dim(K)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(256),
                        start_bytes: 0,
                    }),
            );
            let scheme = tile_order::nvfp4_scheme();
            let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
                .expect("NVFP4 tile order")
                .in_roles(ColumnRoles::Pairs);
            recorder.bind(
                OperandBindingSpec::stored(rhs, F16, scheme)
                    .with_inner_dim(K)
                    .with_tile_order(order)
                    .with_stored_tile(StoredTileSpec {
                        tile_row_count: 8,
                        tile_col_count: 128,
                    }),
            );
            recorder.bind(
                OperandBindingSpec::plain(gated, F16)
                    .with_inner_dim(N)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(128),
                        start_bytes: 0,
                    }),
            );
        }
    }

    let hw = devices::rtx_pro_6000();
    let staged_region = cube_staged_settings(
        CubeStagedMatmulMicrokernelSettings::in_steps((2, 4), (2, 2), Pipelining::DOUBLE)
            .stage_steps(2),
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Region,
    );
    let shuffle_region = ScopeSettings::Cube(CubeCompositionSettings {
        tiled_contract: Some(CubeTiledContractSettings::Shuffle {
            microkernel: CubeShuffleMatmulMicrokernelSettings::PACKED,
            cubes_per_worker_count: None,
            store: CubeShuffleStoreKind::Region,
        }),
        ..CubeCompositionSettings::DEFAULT
    });
    assert_eq!(
        PreparedLaunch::prepare_composable(&hw, &BatchedFusedGatedRegion, &staged_region)
            .unwrap_err(),
        REGION_EPILOGUE_UNSUPPORTED
    );
    assert_eq!(
        PreparedLaunch::prepare_composable(&hw, &BatchedFusedGatedRegion, &shuffle_region)
            .unwrap_err(),
        REGION_EPILOGUE_UNSUPPORTED
    );
}

#[test]
fn quantize_after_amax_fuses_and_declines_quantized_amax_unserved() {
    struct AmaxThenQuantizeRegion;
    impl Composable for AmaxThenQuantizeRegion {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            recorder.dims(&[(M, 64), (S, 2), (N, 128), (K, 256)]);
            let lhs = recorder.input(&[M, K]);
            let rhs = recorder.input(&[K, S, N]);
            recorder.set_roles(rhs, ColumnRoles::Pairs);
            let proj = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
            recorder.set_roles(proj, ColumnRoles::Pairs);
            let gate = recorder.restrict(proj, S, 0);
            let up = recorder.restrict(proj, S, 1);
            let silu = recorder.map(MapOp::Silu, &[gate]);
            let gated = recorder.map(MapOp::Mul, &[silu, up]);
            // Record Reduce(MaxAbs) BEFORE Map(QuantizeTo) to verify recording-order independence.
            let amax = recorder.reduce(gated, Algebra::MaxAbs, &[M, N]);
            let q = recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: QuantScheme::nvfp4(),
                },
                &[gated],
            );
            recorder.output(amax).output(q);
            recorder.bind(
                OperandBindingSpec::plain(lhs, F16)
                    .with_inner_dim(K)
                    .with_placement(Placement {
                        elem_alignment: ElemAlignment::dense_rows(256),
                        start_bytes: 0,
                    }),
            );
            let scheme = tile_order::nvfp4_scheme();
            let order = TileOrder::laid(&scheme, TileWords::RowByRow, (128, 8))
                .expect("NVFP4 tile order")
                .in_roles(ColumnRoles::Pairs);
            recorder.bind(
                OperandBindingSpec::stored(rhs, F16, scheme)
                    .with_inner_dim(K)
                    .with_tile_order(order)
                    .with_stored_tile(StoredTileSpec {
                        tile_row_count: 8,
                        tile_col_count: 128,
                    }),
            );
            recorder.bind_plain(amax, F32);
            recorder.bind(OperandBindingSpec::stored(q, F16, QuantScheme::nvfp4()));
        }
    }

    let hw = devices::rtx_pro_6000();
    let staged_region = cube_staged_settings(
        CubeStagedMatmulMicrokernelSettings::in_steps((2, 4), (2, 2), Pipelining::DOUBLE)
            .stage_steps(2),
        CubeFillEngineKind::Auto,
        0,
        CubeTiledStoreKind::Region,
    );
    assert_eq!(
        PreparedLaunch::prepare_composable(&hw, &AmaxThenQuantizeRegion, &staged_region)
            .unwrap_err(),
        REGION_QUANTIZED_AMAX_UNSERVED
    );
}
