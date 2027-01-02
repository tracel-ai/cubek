//! Pure launch preparation output ([`PreparedStage`]) and unified stage preparation
//! ([`StagePreparer`]).

use cubecl::ir::{Type, features::AtomicUsage};
use cubecl::tile::Space;
use cubecl::tile::launch::Decline;
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::reduce::{ReduceOperation, ReduceWrites};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::algebra::{NanOrder, TopKOrder};
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Grid;
use cubek_std::sink::{SinkContract, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::launch::bind_meta::StageBindMeta;
use crate::planning::StagePlan;
use crate::prepare::contract::{
    ContractPreparer, ContractSpecs, CubeShuffleContractPreparer, CubeStagedContractPreparer,
    CubeStagedIntegerContractPreparer, CubeStagedRegistersContractPreparer,
    CubeUnitsContractPreparer, HypercubeContractPreparer, PlaneContractPreparer,
    TiledContractSpecs, UnitContractPreparer,
};
use crate::prepare::domain_transform::{DomainTransformPreparer, DomainTransformSpecs};
use crate::prepare::dual_contract::{DualContractPreparer, DualContractSpecs};
use crate::prepare::dual_contract_grad::{DualContractGradPreparer, DualContractGradSpecs};
use crate::prepare::map::{
    GenerateSpecs, MapPreparer, MapSpecs, PlaneCopyCastSpecs, PlaneTileCastSpecs, TileCastSpecs,
    UnitCodecSpecs, UnitIndexComposeSpecs, UnitStridedCastSpecs,
};
use crate::prepare::online_softmax_merge::{OnlineSoftmaxMergePreparer, OnlineSoftmaxMergeSpecs};
use crate::prepare::radix_top_k::{MAX_REGISTER_TOP_K_COUNT, RadixTopKPreparer, RadixTopKSpecs};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::resampled::{ResampledReducePreparer, ResampledReduceSpecs};
use crate::prepare::row_reduce::{RowDotSpecs, RowReducePreparer, RowReduceSpecs};
use crate::prepare::window_reduce::{WindowReducePreparer, WindowReduceSpecs};
use crate::prepare::workspace::{WorkspaceLayout, WorkspacePolicy};
use crate::settings::{
    CubeCompositionSettings, CubeTiledContractSettings, CubeTopKMethod,
    CubeWindowedContractSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
    PlaneStageSettings, ScopeSettings, UnitCompositionSettings,
};

const DEFAULT_UNIT_COUNTS: [u32; 3] = [128, 64, 256];
const DEFAULT_PLANE_COUNTS: [u32; 4] = [4, 1, 2, 8];
const ZERO_UNITS: &str = "unit composition requires at least one unit per cube";
const ZERO_PLANES: &str = "composition requires at least one plane per cube";
const ZERO_CUBE_PLANES: &str = "cube composition requires at least one compute plane";
const UNSUPPORTED_STAGE: &str = "stage is not served by this composition scope routine";
const REGISTER_TOP_K_UNSUPPORTED: &str =
    "register top-k does not support runtime k, index order, or lowest-NaN order";

enum StageKind {
    DualContraction(Box<DualContractSpecs>),
    DualContractionGrad(Box<DualContractGradSpecs>),
    Contract(ContractSpecs),
    TiledContract(Box<TiledContractSpecs>),
    OnlineSoftmaxMerge(OnlineSoftmaxMergeSpecs),
    RowDotReduce(RowDotSpecs),
    WindowReduce(WindowReduceSpecs),
    ResampledReduce(ResampledReduceSpecs),
    DomainTransform(DomainTransformSpecs),
    Selection,
    Reduce,
    RowReduce,
    ZeroFill,
    Generate(GenerateSpecs),
    UnitCodec(UnitCodecSpecs),
    UnitIndexCompose(UnitIndexComposeSpecs),
    TileCast(TileCastSpecs),
    PlaneTileCast(PlaneTileCastSpecs),
    UnitStridedCast(UnitStridedCastSpecs),
    PlaneCopyCast(PlaneCopyCastSpecs),
    PointwiseMap,
    Unsupported,
}

impl StageKind {
    fn classify(stage: &StagePlan) -> Self {
        let problem = &stage.problem;
        if problem.has_contraction() {
            return Self::classify_contraction(stage);
        }
        if problem.has_domain_transform() {
            return DomainTransformSpecs::extract(stage)
                .map_or(Self::Unsupported, Self::DomainTransform);
        }
        if problem.has_selection() {
            return Self::Selection;
        }
        if problem.has_reduction() {
            return Self::classify_reduction(stage);
        }
        if problem.is_pointwise() {
            return Self::classify_pointwise(stage);
        }
        Self::Unsupported
    }

    fn classify_contraction(stage: &StagePlan) -> Self {
        if stage.problem.has_dual_contraction() {
            return DualContractSpecs::extract(stage).map_or(Self::Unsupported, |specs| {
                Self::DualContraction(Box::new(specs))
            });
        }
        if stage.problem.has_dual_contraction_grad() {
            return DualContractGradSpecs::extract(stage).map_or(Self::Unsupported, |specs| {
                Self::DualContractionGrad(Box::new(specs))
            });
        }
        if let Ok(specs) = ContractSpecs::extract(stage) {
            return Self::Contract(specs);
        }
        TiledContractSpecs::extract(stage).map_or(Self::Unsupported, |specs| {
            Self::TiledContract(Box::new(specs))
        })
    }

    fn classify_reduction(stage: &StagePlan) -> Self {
        if stage.problem.has_online_softmax() {
            return OnlineSoftmaxMergeSpecs::extract(stage)
                .map_or(Self::Unsupported, Self::OnlineSoftmaxMerge);
        }
        if let Ok(specs) = WindowReduceSpecs::extract(stage) {
            return Self::WindowReduce(specs);
        }
        if let Ok(specs) = ResampledReduceSpecs::extract(stage) {
            return Self::ResampledReduce(specs);
        }
        if let Ok(specs) = RowDotSpecs::extract(stage) {
            return Self::RowDotReduce(specs);
        }
        if ReduceSpecs::is_standalone(stage) {
            Self::Reduce
        } else {
            Self::RowReduce
        }
    }

    fn classify_pointwise(stage: &StagePlan) -> Self {
        if ReduceSpecs::is_zero(stage) {
            return Self::ZeroFill;
        }
        if let Ok(specs) = GenerateSpecs::extract(stage) {
            return Self::Generate(specs);
        }
        if let Ok(specs) = UnitCodecSpecs::extract(stage) {
            return Self::UnitCodec(specs);
        }
        if let Ok(specs) = UnitIndexComposeSpecs::extract(stage) {
            return Self::UnitIndexCompose(specs);
        }
        if let Ok(specs) = TileCastSpecs::extract(stage) {
            return Self::TileCast(specs);
        }
        if let Ok(specs) = PlaneTileCastSpecs::extract(stage) {
            return Self::PlaneTileCast(specs);
        }
        if let Ok(specs) = UnitStridedCastSpecs::extract(stage) {
            return Self::UnitStridedCast(specs);
        }
        if let Ok(specs) = PlaneCopyCastSpecs::extract(stage) {
            return Self::PlaneCopyCast(specs);
        }
        Self::PointwiseMap
    }
}

/// Result of purely preparing one [`StagePlan`](crate::planning::StagePlan) at a chosen
/// [`ScopeSettings`](crate::settings::ScopeSettings).
#[derive(Debug, Clone)]
pub struct PreparedStage {
    /// Compile-time blueprint crossed into the scope's launch function.
    pub blueprint: CompositionBlueprint,
    /// Concrete coordinate space extents used to settle the tile launcher alongside `blueprint`.
    pub concrete_space: Space,
    /// Validated launch grid and cube resource footprint.
    pub grid: Grid,
    /// Output shape and dispatch metadata exposed to sink callers.
    pub output_shape: SinkOutputShape,
    /// Settled `[in0, in1, out]` operand vector widths for multi-operand contraction launches.
    pub operand_widths: Option<[usize; 3]>,
    /// Whether the prepared launch forces output overhang masking regardless of extent.
    pub masks_out: bool,
    /// Whether the prepared launch stores its output through TMA bulk tensor copies rather than a
    /// general buffer or external sink.
    pub uses_tma_store: bool,
    /// Whether the prepared launch can write directly into a caller-supplied external sink.
    pub supports_sink: bool,
    /// Whether the prepared launch drains each cube's region whole for region handoff.
    pub supports_region_handoff: bool,
    /// Settled binding metadata for launches requiring caller-side binding details, when applicable.
    pub bind_meta: Option<Box<StageBindMeta>>,
    /// Total non-retained scratch workspace required by the stage, in bytes.
    pub workspace_bytes: usize,
    /// Structured scratch buffer layout for multi-cube split stages, when required.
    pub workspace_layout: Option<WorkspaceLayout>,
    /// Analytical cost estimate for the prepared launch, when computable.
    pub estimate: Option<KernelEstimate>,
}

/// Classifies [`StagePlan`]s, enumerates hardware-admitted scope settings, and dispatches pure
/// stage preparation to the owning preparer.
#[derive(Debug, Default, Clone, Copy)]
pub struct StagePreparer;

impl StagePreparer {
    /// Creates a stage preparer.
    pub const fn new() -> Self {
        Self
    }

    /// Purely prepares `stage` on `hw` under `settings`, `workspace`, and optional `contract`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `settings` are degenerate, `stage` is unsupported for `settings`,
    /// `hw` declines the microkernel or grid, `workspace` is insufficient, or `contract` is
    /// violated.
    pub fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        workspace: WorkspacePolicy,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        check_nonzero_workers(settings)?;
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        match (StageKind::classify(stage), settings) {
            (StageKind::DualContraction(specs), ScopeSettings::Unit(unit)) => {
                DualContractPreparer::prepare_unit(
                    hw,
                    stage,
                    &specs,
                    unit,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::DualContractionGrad(specs), ScopeSettings::Unit(unit)) => {
                DualContractGradPreparer::prepare_unit(
                    hw,
                    stage,
                    &specs,
                    unit,
                    effective_contract,
                    include_estimate,
                )
            }
            (
                StageKind::TiledContract(specs),
                ScopeSettings::Unit(UnitCompositionSettings {
                    contract: Some(contract_settings),
                    ..
                }),
            ) => UnitContractPreparer::prepare(
                hw,
                stage,
                &specs,
                contract_settings,
                effective_contract,
                include_estimate,
            ),
            (StageKind::Selection, ScopeSettings::Unit(unit)) => {
                prepare_unit_selection(hw, stage, unit, effective_contract, include_estimate)
            }
            (StageKind::Reduce, ScopeSettings::Unit(unit)) => {
                ReducePreparer::prepare_unit(hw, stage, unit, effective_contract, include_estimate)
            }
            (StageKind::ZeroFill, ScopeSettings::Unit(unit)) => ReducePreparer::prepare_unit_zero(
                hw,
                stage,
                unit,
                effective_contract,
                include_estimate,
            ),
            (StageKind::Generate(specs), ScopeSettings::Unit(unit)) => MapPreparer::prepare_unit(
                hw,
                stage,
                &specs,
                unit,
                effective_contract,
                include_estimate,
            ),
            (StageKind::UnitCodec(specs), ScopeSettings::Unit(unit)) => {
                MapPreparer::prepare_unit_codec(
                    hw,
                    stage,
                    &specs,
                    unit,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::UnitIndexCompose(specs), ScopeSettings::Unit(unit)) => {
                MapPreparer::prepare_unit_index_compose(
                    hw,
                    stage,
                    &specs,
                    unit,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::UnitStridedCast(specs), ScopeSettings::Unit(unit)) => {
                MapPreparer::prepare_unit_strided_cast(
                    hw,
                    stage,
                    &specs,
                    unit,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::PlaneCopyCast(specs), ScopeSettings::Unit(unit)) => prepare_unit_copy_cast(
                hw,
                stage,
                &specs,
                unit,
                effective_contract,
                include_estimate,
            ),
            (StageKind::DomainTransform(specs), ScopeSettings::Unit(unit)) => {
                DomainTransformPreparer::prepare_unit(
                    hw,
                    stage,
                    &specs,
                    unit,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::DualContractionGrad(specs), ScopeSettings::Plane(plane)) => {
                DualContractGradPreparer::prepare_plane(
                    hw,
                    stage,
                    &specs,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::OnlineSoftmaxMerge(specs), ScopeSettings::Plane(plane)) => {
                OnlineSoftmaxMergePreparer::prepare_plane(
                    hw,
                    stage,
                    &specs,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::RowDotReduce(specs), ScopeSettings::Plane(plane)) => {
                RowReducePreparer::prepare_plane_row_dot(
                    hw,
                    stage,
                    &specs,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::PlaneCopyCast(specs), ScopeSettings::Plane(plane)) => {
                MapPreparer::prepare_plane_copy_cast(
                    hw,
                    stage,
                    &specs,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::Generate(specs), ScopeSettings::Plane(plane)) => {
                MapPreparer::prepare_plane(
                    hw,
                    stage,
                    &specs,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::Contract(specs), ScopeSettings::Plane(plane)) => {
                ContractPreparer::prepare_plane(
                    hw,
                    stage,
                    &specs,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (
                StageKind::TiledContract(specs),
                ScopeSettings::Plane(PlaneCompositionSettings {
                    stage: Some(PlaneStageSettings::ShuffleContract(shuffle_settings)),
                    ..
                }),
            ) => PlaneContractPreparer::prepare(
                hw,
                stage,
                &specs,
                shuffle_settings,
                effective_contract,
                include_estimate,
            ),
            (
                StageKind::PlaneTileCast(specs),
                ScopeSettings::Plane(PlaneCompositionSettings {
                    stage: Some(PlaneStageSettings::TileCast(cast_settings)),
                    ..
                }),
            ) => MapPreparer::prepare_plane_tile_cast(
                hw,
                stage,
                &specs,
                cast_settings,
                effective_contract,
                include_estimate,
            ),
            (StageKind::Selection, ScopeSettings::Plane(plane)) => {
                prepare_plane_selection(hw, stage, plane, effective_contract, include_estimate)
            }
            (StageKind::Reduce, ScopeSettings::Plane(plane)) => ReducePreparer::prepare_plane(
                hw,
                stage,
                plane,
                effective_contract,
                include_estimate,
            ),
            (StageKind::RowReduce, ScopeSettings::Plane(plane)) => {
                RowReducePreparer::prepare_plane(
                    hw,
                    stage,
                    plane,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::DualContraction(specs), ScopeSettings::Cube(cube)) => {
                DualContractPreparer::prepare_cube(
                    hw,
                    stage,
                    &specs,
                    cube,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::DualContractionGrad(specs), ScopeSettings::Cube(cube)) => {
                DualContractGradPreparer::prepare_cube(
                    hw,
                    stage,
                    &specs,
                    cube,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::Contract(specs), ScopeSettings::Cube(cube)) => {
                prepare_cube_windowed_contract(
                    hw,
                    stage,
                    &specs,
                    cube.contract.as_ref(),
                    effective_contract,
                    include_estimate,
                )
            }
            (
                StageKind::TiledContract(specs),
                ScopeSettings::Cube(CubeCompositionSettings {
                    tiled_contract: Some(tiled_settings),
                    ..
                }),
            ) => prepare_cube_tiled_contract(
                hw,
                stage,
                &specs,
                tiled_settings,
                effective_contract,
                include_estimate,
            ),
            (StageKind::WindowReduce(specs), ScopeSettings::Cube(cube)) => {
                WindowReducePreparer::prepare_cube(
                    hw,
                    stage,
                    &specs,
                    cube,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::ResampledReduce(specs), ScopeSettings::Cube(cube)) => {
                ResampledReducePreparer::prepare_cube(
                    hw,
                    stage,
                    &specs,
                    cube,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::Selection, ScopeSettings::Cube(cube)) => {
                prepare_cube_selection(hw, stage, cube, effective_contract, include_estimate)
            }
            (StageKind::Reduce, ScopeSettings::Cube(cube)) => {
                ReducePreparer::prepare_cube(hw, stage, cube, effective_contract, include_estimate)
            }
            (StageKind::RowReduce, ScopeSettings::Cube(cube)) => RowReducePreparer::prepare_cube(
                hw,
                stage,
                cube,
                effective_contract,
                include_estimate,
            ),
            (StageKind::TileCast(specs), ScopeSettings::Cube(cube)) => {
                MapPreparer::prepare_cube_tile_cast(
                    hw,
                    stage,
                    &specs,
                    cube,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::PointwiseMap | StageKind::ZeroFill, ScopeSettings::Cube(cube)) => {
                MapPreparer::prepare_cube(hw, stage, cube, effective_contract, include_estimate)
            }
            (StageKind::DomainTransform(specs), ScopeSettings::Cube(cube)) => {
                DomainTransformPreparer::prepare_cube(
                    hw,
                    stage,
                    &specs,
                    cube,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::DualContraction(specs), ScopeSettings::Hypercube(hc)) => {
                DualContractPreparer::prepare_hypercube(
                    hw,
                    stage,
                    &specs,
                    hc,
                    workspace,
                    effective_contract,
                    include_estimate,
                )
            }
            (StageKind::DualContractionGrad(specs), ScopeSettings::Hypercube(hc)) => {
                DualContractGradPreparer::prepare_hypercube(
                    hw,
                    stage,
                    &specs,
                    hc,
                    effective_contract,
                    include_estimate,
                )
            }
            (
                StageKind::TiledContract(specs),
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    contract: Some(hc_settings),
                    ..
                }),
            ) => HypercubeContractPreparer::prepare(
                hw,
                stage,
                &specs,
                hc_settings,
                workspace,
                effective_contract,
                include_estimate,
            ),
            (StageKind::Selection, ScopeSettings::Hypercube(hc)) => prepare_hypercube_selection(
                hw,
                stage,
                hc,
                workspace,
                effective_contract,
                include_estimate,
            ),
            (StageKind::Reduce, ScopeSettings::Hypercube(hc)) => ReducePreparer::prepare_hypercube(
                hw,
                stage,
                hc,
                workspace,
                effective_contract,
                include_estimate,
            ),
            _ => Err(Decline::Unserved {
                why: UNSUPPORTED_STAGE,
            }),
        }
    }

    /// Classifies `stage` once and lists all hardware-admitted settings across unit, plane, cube,
    /// and hypercube scopes.
    pub fn all_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        let kind = StageKind::classify(stage);
        unit_settings_for(hw, stage, &kind)
            .into_iter()
            .map(ScopeSettings::Unit)
            .chain(
                plane_settings_for(hw, stage, &kind)
                    .into_iter()
                    .map(ScopeSettings::Plane),
            )
            .chain(
                cube_settings_for_kind(hw, stage, &kind)
                    .into_iter()
                    .map(ScopeSettings::Cube),
            )
            .chain(
                hypercube_settings_for(hw, stage, &kind)
                    .into_iter()
                    .map(ScopeSettings::Hypercube),
            )
            .collect()
    }
}

fn check_nonzero_workers(settings: &ScopeSettings) -> Result<(), Decline> {
    match settings {
        ScopeSettings::Unit(unit) if unit.units_per_cube_count == 0 => {
            Err(Decline::Unserved { why: ZERO_UNITS })
        }
        ScopeSettings::Plane(plane) if plane.planes_per_cube_count == 0 => {
            Err(Decline::Unserved { why: ZERO_PLANES })
        }
        ScopeSettings::Cube(cube) if cube.planes_per_cube_count == 0 => Err(Decline::Unserved {
            why: ZERO_CUBE_PLANES,
        }),
        ScopeSettings::Hypercube(hc) if hc.planes_per_cube_count == 0 => {
            Err(Decline::Unserved { why: ZERO_PLANES })
        }
        _ => Ok(()),
    }
}

fn prepare_unit_selection(
    hw: &Hardware,
    stage: &StagePlan,
    unit: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    if RadixTopKSpecs::has_runtime_k(stage) {
        return Err(Decline::Unserved {
            why: REGISTER_TOP_K_UNSUPPORTED,
        });
    }
    ReducePreparer::prepare_unit(hw, stage, unit, contract, include_estimate)
}

fn prepare_unit_copy_cast(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &PlaneCopyCastSpecs,
    unit: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    let Some(unit_specs) = specs.as_unit_strided_cast() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        });
    };
    MapPreparer::prepare_unit_strided_cast(hw, stage, &unit_specs, unit, contract, include_estimate)
}

fn prepare_plane_selection(
    hw: &Hardware,
    stage: &StagePlan,
    plane: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    if RadixTopKSpecs::has_runtime_k(stage) {
        return Err(Decline::Unserved {
            why: REGISTER_TOP_K_UNSUPPORTED,
        });
    }
    ReducePreparer::prepare_plane(hw, stage, plane, contract, include_estimate)
}

fn prepare_cube_windowed_contract(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &ContractSpecs,
    settings: Option<&CubeWindowedContractSettings>,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    let staged = |settings| {
        ContractPreparer::prepare_cube(hw, stage, specs, settings, contract, include_estimate)
    };
    match settings {
        Some(CubeWindowedContractSettings::Units(microkernel)) => {
            CubeUnitsContractPreparer::prepare(
                hw,
                stage,
                specs,
                microkernel,
                contract,
                include_estimate,
            )
        }
        Some(CubeWindowedContractSettings::Staged(settings)) => staged(Some(settings)),
        None => staged(None),
    }
}

fn prepare_cube_tiled_contract(
    hw: &Hardware,
    stage: &StagePlan,
    specs: &TiledContractSpecs,
    tiled_settings: &CubeTiledContractSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    match tiled_settings {
        CubeTiledContractSettings::Staged {
            microkernel,
            fill_engine,
            filling_planes_count,
            store,
            cube_order,
        } => CubeStagedContractPreparer::prepare_staged(
            hw,
            stage,
            specs,
            microkernel,
            *fill_engine,
            *filling_planes_count,
            *store,
            *cube_order,
            contract,
            include_estimate,
        ),
        CubeTiledContractSettings::StagedWgmma {
            microkernel,
            cube_order,
        } => CubeStagedContractPreparer::prepare_wgmma(
            hw,
            stage,
            specs,
            microkernel,
            *cube_order,
            contract,
            include_estimate,
        ),
        CubeTiledContractSettings::StagedRegisters { microkernel } => {
            CubeStagedRegistersContractPreparer::prepare(
                hw,
                stage,
                specs,
                microkernel,
                contract,
                include_estimate,
            )
        }
        CubeTiledContractSettings::StagedInteger { microkernel } => {
            CubeStagedIntegerContractPreparer::prepare(
                hw,
                stage,
                specs,
                microkernel,
                contract,
                include_estimate,
            )
        }
        CubeTiledContractSettings::Shuffle {
            microkernel,
            cubes_per_worker_count,
            store,
        } => CubeShuffleContractPreparer::prepare(
            hw,
            stage,
            specs,
            microkernel,
            *cubes_per_worker_count,
            *store,
            contract,
            include_estimate,
        ),
    }
}

fn unit_settings_for(
    hw: &Hardware,
    stage: &StagePlan,
    kind: &StageKind,
) -> Vec<UnitCompositionSettings> {
    match kind {
        StageKind::DualContraction(_) => DualContractPreparer::unit_settings(hw),
        StageKind::DualContractionGrad(specs) => DualContractGradPreparer::unit_settings(hw, specs),
        StageKind::Generate(_) => GenerateSpecs::unit_settings(hw),
        StageKind::UnitIndexCompose(_) => UnitIndexComposeSpecs::unit_settings(hw),
        StageKind::UnitStridedCast(_) => UnitStridedCastSpecs::unit_settings(hw),
        StageKind::PlaneCopyCast(specs) if specs.paired.is_none() => {
            UnitStridedCastSpecs::unit_settings(hw)
        }
        StageKind::ZeroFill | StageKind::UnitCodec(_) => default_unit_settings(hw),
        StageKind::DomainTransform(specs) if specs.is_unit_stage() => default_unit_settings(hw),
        StageKind::Selection
            if !RadixTopKSpecs::has_runtime_k(stage) && ReduceSpecs::extract(stage).is_ok() =>
        {
            default_unit_settings(hw)
        }
        StageKind::Reduce if ReduceSpecs::extract(stage).is_ok() => default_unit_settings(hw),
        _ => Vec::new(),
    }
}

fn default_unit_settings(hw: &Hardware) -> Vec<UnitCompositionSettings> {
    let max_units = hw.properties.hardware.max_units_per_cube.max(1);
    let mut listed: Vec<UnitCompositionSettings> = DEFAULT_UNIT_COUNTS
        .into_iter()
        .filter(|&count| count <= max_units)
        .map(|units_per_cube_count| UnitCompositionSettings {
            units_per_cube_count,
            ..UnitCompositionSettings::DEFAULT
        })
        .collect();
    if listed.is_empty() {
        listed.push(UnitCompositionSettings {
            units_per_cube_count: max_units,
            ..UnitCompositionSettings::DEFAULT
        });
    }
    listed
}

fn plane_settings_for(
    hw: &Hardware,
    stage: &StagePlan,
    kind: &StageKind,
) -> Vec<PlaneCompositionSettings> {
    match kind {
        StageKind::DualContractionGrad(specs) => {
            DualContractGradPreparer::plane_settings(hw, specs)
        }
        StageKind::OnlineSoftmaxMerge(_) => OnlineSoftmaxMergePreparer::plane_settings(hw),
        StageKind::RowDotReduce(_) => RowDotSpecs::plane_settings(hw),
        StageKind::PlaneCopyCast(_) => PlaneCopyCastSpecs::plane_settings(hw),
        StageKind::Contract(_) => ContractSpecs::plane_settings(hw),
        StageKind::Generate(_) => GenerateSpecs::plane_settings(hw),
        StageKind::Selection
            if !RadixTopKSpecs::has_runtime_k(stage) && supports_plane_reduce(hw, stage) =>
        {
            default_plane_settings()
        }
        StageKind::Reduce if supports_plane_reduce(hw, stage) => default_plane_settings(),
        StageKind::RowReduce
            if hw.plane_dim().is_ok()
                && RowReduceSpecs::extract(stage).is_ok_and(|s| {
                    s.store == RowStore::Plain && RowReducePreparer::supports_amax_stage(hw, &s)
                }) =>
        {
            default_plane_settings()
        }
        _ => Vec::new(),
    }
}

fn default_plane_settings() -> Vec<PlaneCompositionSettings> {
    DEFAULT_PLANE_COUNTS
        .into_iter()
        .map(|planes_per_cube_count| PlaneCompositionSettings {
            planes_per_cube_count,
            ..PlaneCompositionSettings::DEFAULT
        })
        .collect()
}

fn cube_settings_for_kind(
    hw: &Hardware,
    stage: &StagePlan,
    kind: &StageKind,
) -> Vec<CubeCompositionSettings> {
    match kind {
        StageKind::DualContraction(_) => DualContractPreparer::cube_settings(hw),
        StageKind::DualContractionGrad(specs) => DualContractGradPreparer::cube_settings(hw, specs),
        StageKind::Contract(_) => ContractSpecs::cube_settings(hw),
        StageKind::WindowReduce(_) => WindowReduceSpecs::default_settings(),
        StageKind::ResampledReduce(_) => ResampledReduceSpecs::default_settings(),
        StageKind::Selection => selection_cube_settings(hw, stage),
        StageKind::Reduce if supports_plane_reduce(hw, stage) => {
            cube_settings_for(&DEFAULT_PLANE_COUNTS)
        }
        StageKind::RowReduce
            if RowReduceSpecs::extract(stage)
                .is_ok_and(|s| RowReducePreparer::supports_amax_stage(hw, &s)) =>
        {
            cube_settings_for(&DEFAULT_PLANE_COUNTS)
        }
        StageKind::TileCast(specs)
            if specs.per_word_count <= hw.properties.hardware.max_vector_size =>
        {
            vec![CubeCompositionSettings::DEFAULT]
        }
        StageKind::PointwiseMap | StageKind::ZeroFill if MapSpecs::extract(stage).is_ok() => {
            cube_settings_for(&[1, 4])
        }
        StageKind::DomainTransform(specs) if specs.is_cube_stage() => {
            vec![CubeCompositionSettings::DEFAULT]
        }
        _ => Vec::new(),
    }
}

fn hypercube_settings_for(
    hw: &Hardware,
    stage: &StagePlan,
    kind: &StageKind,
) -> Vec<HypercubeCompositionSettings> {
    match kind {
        StageKind::DualContraction(_) => DualContractPreparer::hypercube_settings(hw),
        StageKind::DualContractionGrad(specs) => {
            DualContractGradPreparer::hypercube_settings(hw, specs)
        }
        StageKind::Selection => selection_hypercube_settings(hw, stage),
        StageKind::Reduce if supports_hypercube_reduce_inner(hw, stage) => {
            vec![HypercubeCompositionSettings::DEFAULT]
        }
        _ => Vec::new(),
    }
}

fn prepare_selection(
    specs: &RadixTopKSpecs,
    method: CubeTopKMethod,
    order: TopKOrder,
    nan_order: NanOrder,
    run_radix: impl FnOnce() -> Result<PreparedStage, Decline>,
    run_register: impl FnOnce() -> Result<PreparedStage, Decline>,
) -> Result<PreparedStage, Decline> {
    let requires_radix = specs.has_runtime_k
        || specs.slot_count > MAX_REGISTER_TOP_K_COUNT
        || order != TopKOrder::Score
        || nan_order != NanOrder::Highest;
    match method {
        CubeTopKMethod::Radix => run_radix(),
        CubeTopKMethod::Register if requires_radix => Err(Decline::Unserved {
            why: REGISTER_TOP_K_UNSUPPORTED,
        }),
        CubeTopKMethod::Register => run_register(),
        CubeTopKMethod::Auto if requires_radix => run_radix(),
        CubeTopKMethod::Auto => run_register().or_else(|_| run_radix()),
    }
}

fn prepare_cube_selection(
    hw: &Hardware,
    stage: &StagePlan,
    cube: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    let specs = RadixTopKSpecs::extract(stage)?;
    prepare_selection(
        &specs,
        cube.top_k_method,
        cube.top_k_order,
        cube.top_k_nan_order,
        || RadixTopKPreparer::prepare_cube(hw, stage, &specs, cube, contract, include_estimate),
        || ReducePreparer::prepare_cube(hw, stage, cube, contract, include_estimate),
    )
}

fn prepare_hypercube_selection(
    hw: &Hardware,
    stage: &StagePlan,
    hc: &HypercubeCompositionSettings,
    workspace: WorkspacePolicy,
    contract: Option<&SinkContract>,
    include_estimate: bool,
) -> Result<PreparedStage, Decline> {
    let specs = RadixTopKSpecs::extract(stage)?;
    prepare_selection(
        &specs,
        hc.top_k_method,
        hc.top_k_order,
        hc.top_k_nan_order,
        || {
            RadixTopKPreparer::prepare_hypercube(
                hw,
                stage,
                &specs,
                hc,
                workspace,
                contract,
                include_estimate,
            )
        },
        || ReducePreparer::prepare_hypercube(hw, stage, hc, workspace, contract, include_estimate),
    )
}

fn supports_register_selection(stage: &StagePlan) -> bool {
    RadixTopKSpecs::extract(stage)
        .is_ok_and(|specs| !specs.has_runtime_k && specs.slot_count <= MAX_REGISTER_TOP_K_COUNT)
}

fn selection_cube_settings(hw: &Hardware, stage: &StagePlan) -> Vec<CubeCompositionSettings> {
    let register = (supports_register_selection(stage) && supports_plane_reduce(hw, stage))
        .then(|| cube_settings_for(&DEFAULT_PLANE_COUNTS))
        .into_iter()
        .flatten();
    let radix = RadixTopKPreparer::supports(hw, stage)
        .cube
        .then_some(CubeCompositionSettings {
            top_k_method: CubeTopKMethod::Radix,
            ..CubeCompositionSettings::DEFAULT
        });
    register.chain(radix).collect()
}

fn selection_hypercube_settings(
    hw: &Hardware,
    stage: &StagePlan,
) -> Vec<HypercubeCompositionSettings> {
    let register = (supports_register_selection(stage)
        && supports_hypercube_reduce_inner(hw, stage))
    .then_some(HypercubeCompositionSettings::DEFAULT);
    let radix =
        RadixTopKPreparer::supports(hw, stage)
            .hypercube
            .then_some(HypercubeCompositionSettings {
                top_k_method: CubeTopKMethod::Radix,
                ..HypercubeCompositionSettings::DEFAULT
            });
    register.into_iter().chain(radix).collect()
}

fn supports_plane_reduce(hw: &Hardware, stage: &StagePlan) -> bool {
    hw.plane_size().is_ok() && ReduceSpecs::extract(stage).is_ok()
}

fn supports_hypercube_reduce_inner(hw: &Hardware, stage: &StagePlan) -> bool {
    if hw.plane_size().is_err() {
        return false;
    }
    let Ok(specs) = ReduceSpecs::extract(stage) else {
        return false;
    };
    let can_atomic = specs.operation == ReduceOperation::Sum
        && specs.writes == ReduceWrites::Values
        && hw
            .properties
            .atomic_type_usage(Type::atomic(specs.out_elem))
            .contains(AtomicUsage::Add);
    HypercubeArrivalGate::runs_on(hw).is_ok() || can_atomic
}

fn cube_settings_for(plane_counts: &[u32]) -> Vec<CubeCompositionSettings> {
    plane_counts
        .iter()
        .map(|&planes_per_cube_count| CubeCompositionSettings {
            planes_per_cube_count,
            ..CubeCompositionSettings::DEFAULT
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Monoid, Space};
    use cubek_std::devices;
    use cubek_std::operand::OperandBindingSpec;

    use super::{StagePreparer, ZERO_CUBE_PLANES, ZERO_PLANES, ZERO_UNITS};
    use crate::launch::prepared::PreparedLaunch;
    use crate::plan::ExecutionPlan;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{Composable, CompositionRecorder, MapOp, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, HypercubeCompositionSettings, PlaneCompositionSettings,
        ScopeSettings, UnitCompositionSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    struct RmsNormFixture {
        rows: usize,
        dim: usize,
    }
    impl Composable for RmsNormFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            const R: Dimension = Dimension(0);
            const D: Dimension = Dimension(1);
            recorder.dims(&[(R, self.rows), (D, self.dim)]);
            let x = recorder.input(&[R, D]);
            let w = recorder.input(&[D]);
            let eps = recorder.scalar();
            let sq = recorder.map(MapOp::Mul, &[x, x]);
            let sum = recorder.reduce(sq, Monoid::Sum, &[D]);
            let mean = recorder.map(MapOp::DivExtent { dim: D }, &[sum]);
            let rsqrt = recorder.map(MapOp::RsqrtEps, &[mean, eps]);
            let norm = recorder.map(MapOp::Mul, &[x, rsqrt]);
            let out = recorder.map(MapOp::Mul, &[norm, w]);
            recorder.output(out).dynamic(&[R]);
            recorder.bind(OperandBindingSpec::plain(x, F16));
            recorder.bind(OperandBindingSpec::plain(w, F16));
            recorder.bind(OperandBindingSpec::plain(out, F16));
        }
    }

    struct SwigluFixture {
        rows: usize,
        dim: usize,
    }
    impl Composable for SwigluFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            const R: Dimension = Dimension(0);
            const H: Dimension = Dimension(1);
            const D: Dimension = Dimension(2);
            recorder.dims(&[(R, self.rows), (H, 2), (D, self.dim)]);
            let input = recorder.input(&[R, H, D]);
            let gate = recorder.restrict(input, H, 0);
            let up = recorder.restrict(input, H, 1);
            let silu = recorder.map(MapOp::Silu, &[gate]);
            let out = recorder.map(MapOp::Mul, &[silu, up]);
            recorder.output(out).dynamic(&[R]);
            recorder.bind(OperandBindingSpec::plain(input, F16));
            recorder.bind(OperandBindingSpec::plain(out, F16));
        }
    }

    struct PoolFixture {
        batch: usize,
        oh: usize,
        ow: usize,
        channels: usize,
    }
    impl Composable for PoolFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            const BATCH: Dimension = Dimension(0);
            const OH: Dimension = Dimension(1);
            const OW: Dimension = Dimension(2);
            const KH: Dimension = Dimension(3);
            const KW: Dimension = Dimension(4);
            const CH: Dimension = Dimension(5);
            recorder.dims(&[
                (BATCH, self.batch),
                (OH, self.oh),
                (OW, self.ow),
                (KH, 3),
                (KW, 3),
                (CH, self.channels),
            ]);
            let input = recorder.input(&[BATCH, OH, OW, KH, KW, CH]);
            recorder.set_windowed_projection(input, &[2, 2], &[1, 1], &[1, 1]);
            let out = recorder.reduce(input, Monoid::Max, &[KH, KW]);
            recorder.output(out);
            recorder.bind(OperandBindingSpec::plain(input, F32));
            recorder.bind(OperandBindingSpec::plain(out, F32));
        }
    }

    struct ReduceFixture {
        rows: usize,
        reduced: usize,
    }
    impl Composable for ReduceFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            const R: Dimension = Dimension(0);
            const K: Dimension = Dimension(1);
            recorder.dims(&[(R, self.rows), (K, self.reduced)]);
            let input = recorder.input(&[R, K]);
            let out = recorder.reduce(input, Monoid::Sum, &[K]);
            recorder.output(out).dynamic(&[R, K]);
            recorder.bind(OperandBindingSpec::plain(input, F32));
            recorder.bind(OperandBindingSpec::plain(out, F32));
        }
    }

    struct ResampledFixture {
        batch: usize,
        oh: usize,
        ow: usize,
        channels: usize,
    }
    impl Composable for ResampledFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            use cubek_std::operand::{ResampleAxis, ResampleMode, ResampleRational};
            const BATCH: Dimension = Dimension(0);
            const OH: Dimension = Dimension(1);
            const OW: Dimension = Dimension(2);
            const TH: Dimension = Dimension(3);
            const TW: Dimension = Dimension(4);
            const CH: Dimension = Dimension(5);
            recorder.dims(&[
                (BATCH, self.batch),
                (OH, self.oh),
                (OW, self.ow),
                (TH, 2),
                (TW, 2),
                (CH, self.channels),
            ]);
            let input = recorder.input(&[BATCH, OH, OW, TH, TW, CH]);
            let axis = ResampleAxis {
                rational: ResampleRational {
                    scale: 1,
                    offset: 0,
                    divisor: 2,
                },
                source_extent_count: 8,
            };
            recorder.set_resampled_projection(input, ResampleMode::Bilinear, &[axis, axis]);
            let out = recorder.reduce(input, Monoid::Sum, &[TH, TW]);
            recorder.output(out).dynamic(&[BATCH]);
            recorder.bind(OperandBindingSpec::plain(input, F32));
            recorder.bind(OperandBindingSpec::plain(out, F32));
        }
    }

    struct RandomFixture {
        values: usize,
    }
    impl Composable for RandomFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            use cubek_std::operand::PrngDistribution;
            const V: Dimension = Dimension(0);
            recorder.dims(&[(V, self.values)]);
            let out = recorder.map_into(MapOp::Generate(PrngDistribution::Normal), &[], &[V]);
            recorder.output(out).dynamic(&[V]);
            recorder.bind(OperandBindingSpec::plain(out, F32));
        }
    }

    struct QuantizeFixture {
        work_items: usize,
        has_coarser: bool,
    }
    impl Composable for QuantizeFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            use cubecl::ir::UIntKind;
            use cubecl::quant::scheme::{
                BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype,
            };
            const W: Dimension = Dimension(0);
            let scheme = if self.has_coarser {
                QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0)).with_levels([
                    BlockScale::per_block([32], ScaleDtype::F32),
                    BlockScale::per_tensor(ScaleDtype::F32),
                ])
            } else {
                QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
                    .with_levels([BlockScale::per_tensor(ScaleDtype::F32)])
            };
            recorder.dims(&[(W, self.work_items)]);
            let x = recorder.input(&[W]);
            let s = recorder.input(&[W]);
            let c = self.has_coarser.then(|| recorder.input(&[W]));
            let q = match c {
                Some(c_in) => recorder.map(
                    MapOp::QuantizeTo {
                        target_scheme: scheme,
                    },
                    &[x, s, c_in],
                ),
                None => recorder.map(
                    MapOp::QuantizeTo {
                        target_scheme: scheme,
                    },
                    &[x, s],
                ),
            };
            let s_out = recorder.map(MapOp::RoundScaleUp, &[s]);
            let c_out = c.map(|c_in| recorder.map(MapOp::Identity, &[c_in]));
            recorder.output(q);
            recorder.output(s_out);
            if let Some(co) = c_out {
                recorder.output(co);
            }
            recorder.dynamic(&[W]);
            recorder.bind_plain(x, F32);
            recorder.bind_plain(s, F32);
            recorder.bind(OperandBindingSpec::stored(
                q,
                ElemType::UInt(UIntKind::U32),
                scheme,
            ));
            recorder.bind_plain(s_out, F32);
            if let (Some(ci), Some(co)) = (c, c_out) {
                recorder.bind_plain(ci, F32);
                recorder.bind_plain(co, F32);
            }
        }
    }

    struct DequantizeFixture {
        work_items: usize,
        has_coarser: bool,
    }
    impl Composable for DequantizeFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            use cubecl::ir::UIntKind;
            use cubecl::quant::scheme::{
                BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype,
            };
            const W: Dimension = Dimension(0);
            let scheme = if self.has_coarser {
                QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0)).with_levels([
                    BlockScale::per_block([32], ScaleDtype::F32),
                    BlockScale::per_tensor(ScaleDtype::F32),
                ])
            } else {
                QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
                    .with_levels([BlockScale::per_tensor(ScaleDtype::F32)])
            };
            recorder.dims(&[(W, self.work_items)]);
            let q = recorder.input(&[W]);
            let s = recorder.input(&[W]);
            let c = self.has_coarser.then(|| recorder.input(&[W]));
            let out = match c {
                Some(c_in) => recorder.map(MapOp::Cast, &[q, s, c_in]),
                None => recorder.map(MapOp::Cast, &[q, s]),
            };
            recorder.output(out).dynamic(&[W]);
            recorder.bind(OperandBindingSpec::stored(
                q,
                ElemType::UInt(UIntKind::U32),
                scheme,
            ));
            recorder.bind_plain(s, F32);
            if let Some(ci) = c {
                recorder.bind_plain(ci, F32);
            }
            recorder.bind_plain(out, F32);
        }
    }

    struct DequantizeTiledFixture {
        rows: usize,
        cols: usize,
    }
    impl Composable for DequantizeTiledFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            use cubecl::ir::UIntKind;
            use cubecl::quant::scheme::{
                BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype,
            };
            const ROW: Dimension = Dimension(0);
            const COL: Dimension = Dimension(1);
            let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
                .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
            recorder.dims(&[(ROW, self.rows), (COL, self.cols)]);
            let q = recorder.input(&[ROW, COL]);
            let out = recorder.map(MapOp::Cast, &[q]);
            recorder.output(out);
            recorder.bind(OperandBindingSpec::stored(
                q,
                ElemType::UInt(UIntKind::U32),
                scheme,
            ));
            recorder.bind_plain(out, F32);
        }
    }

    struct FftFixture {
        stage: cubek_std::operand::FftStageKind,
        layout: cubek_std::operand::FftLayout,
        work_count: usize,
        fft_len: usize,
    }
    impl Composable for FftFixture {
        fn describe(&self, recorder: &mut CompositionRecorder) {
            use crate::problem::DomainTransformKind;
            const WORK: Dimension = Dimension(255);
            const AXIS: Dimension = Dimension(1);
            recorder.dims(&[(WORK, self.work_count), (AXIS, self.fft_len)]);
            let x = recorder.input(&[WORK, AXIS]);
            let y = recorder.domain_transform(
                DomainTransformKind::Fft {
                    inverse: false,
                    real: false,
                    stage: self.stage,
                    layout: self.layout,
                    dim: AXIS,
                },
                &[x],
                &[WORK, AXIS],
            );
            recorder.output(y).dynamic(&[WORK]);
            recorder.bind_plain(x, F32);
            recorder.bind_plain(y, F32);
        }
    }

    #[test]
    fn all_seven_synthetic_hardware_profiles_prepare_supported_scopes() {
        use crate::settings::PlaneCompositionSettings;
        let profiles = [
            ("h100", devices::h100()),
            ("strix_halo", devices::strix_halo()),
            ("cdna_wave64", devices::cdna_wave64()),
            ("m2_pro", devices::m2_pro()),
            ("rdna_range", devices::rdna_range()),
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
            ("cpu_12", devices::cpu_12()),
        ];
        let rms = RmsNormFixture { rows: 8, dim: 256 };
        let swiglu = SwigluFixture { rows: 8, dim: 256 };
        let pool = PoolFixture {
            batch: 1,
            oh: 8,
            ow: 8,
            channels: 16,
        };
        let reduce = ReduceFixture {
            rows: 8,
            reduced: 256,
        };
        let resampled = ResampledFixture {
            batch: 2,
            oh: 16,
            ow: 16,
            channels: 16,
        };
        let random = RandomFixture { values: 1024 };
        let quant1 = QuantizeFixture {
            work_items: 256,
            has_coarser: false,
        };
        let quant2 = QuantizeFixture {
            work_items: 256,
            has_coarser: true,
        };
        let dequant1 = DequantizeFixture {
            work_items: 256,
            has_coarser: false,
        };
        let dequant2 = DequantizeFixture {
            work_items: 256,
            has_coarser: true,
        };
        let dequant_tiled = DequantizeTiledFixture { rows: 16, cols: 16 };
        let fft_cube_stages = [
            FftFixture {
                stage: cubek_std::operand::FftStageKind::Direct,
                layout: cubek_std::operand::FftLayout::Planar,
                work_count: 8,
                fft_len: 256,
            },
            FftFixture {
                stage: cubek_std::operand::FftStageKind::FourStepRadix1,
                layout: cubek_std::operand::FftLayout::Interleaved,
                work_count: 32,
                fft_len: 64,
            },
            FftFixture {
                stage: cubek_std::operand::FftStageKind::FourStepRadix2,
                layout: cubek_std::operand::FftLayout::Planar,
                work_count: 32,
                fft_len: 64,
            },
        ];
        let fft_unit_stages = [
            FftFixture {
                stage: cubek_std::operand::FftStageKind::FourStepTranspose,
                layout: cubek_std::operand::FftLayout::Interleaved,
                work_count: 4096,
                fft_len: 1,
            },
            FftFixture {
                stage: cubek_std::operand::FftStageKind::RealPack,
                layout: cubek_std::operand::FftLayout::Planar,
                work_count: 2048,
                fft_len: 1,
            },
            FftFixture {
                stage: cubek_std::operand::FftStageKind::RealPost,
                layout: cubek_std::operand::FftLayout::Interleaved,
                work_count: 2056,
                fft_len: 1,
            },
            FftFixture {
                stage: cubek_std::operand::FftStageKind::RealPre,
                layout: cubek_std::operand::FftLayout::Interleaved,
                work_count: 2048,
                fft_len: 1,
            },
            FftFixture {
                stage: cubek_std::operand::FftStageKind::RealUnpack,
                layout: cubek_std::operand::FftLayout::Planar,
                work_count: 2048,
                fft_len: 1,
            },
        ];

        for (name, hw) in profiles {
            let rms_cube = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
            assert!(
                PreparedLaunch::prepare_composable(&hw, &rms, &rms_cube).is_ok(),
                "{name}: cube rms-norm should prepare"
            );
            let swiglu_cube = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
            assert!(
                PreparedLaunch::prepare_composable(&hw, &swiglu, &swiglu_cube).is_ok(),
                "{name}: cube swiglu should prepare"
            );
            let pool_planes = (hw.properties.hardware.max_units_per_cube
                / hw.dispatch_plane_size().max(1))
            .clamp(1, 4);
            let pool_cube = ScopeSettings::Cube(CubeCompositionSettings {
                planes_per_cube_count: pool_planes,
                ..CubeCompositionSettings::DEFAULT
            });
            assert!(
                PreparedLaunch::prepare_composable(&hw, &pool, &pool_cube).is_ok(),
                "{name}: cube window reduce should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &resampled, &pool_cube).is_ok(),
                "{name}: cube resampled contraction should prepare"
            );
            let unit_count = UnitCompositionSettings::DEFAULT
                .units_per_cube_count
                .min(hw.properties.hardware.max_units_per_cube.max(1));
            let reduce_unit = ScopeSettings::Unit(UnitCompositionSettings {
                units_per_cube_count: unit_count,
                ..UnitCompositionSettings::DEFAULT
            });
            assert!(
                PreparedLaunch::prepare_composable(&hw, &reduce, &reduce_unit).is_ok(),
                "{name}: unit reduce should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &random, &reduce_unit).is_ok(),
                "{name}: unit random generator should prepare"
            );
            let rand_plane = ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count: pool_planes,
                ..PlaneCompositionSettings::DEFAULT
            });
            assert!(
                PreparedLaunch::prepare_composable(&hw, &random, &rand_plane).is_ok(),
                "{name}: feature-free plane random generator should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &quant1, &reduce_unit).is_ok(),
                "{name}: unit 1-level quantize codec should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &quant2, &reduce_unit).is_ok(),
                "{name}: unit 2-level quantize codec should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &dequant1, &reduce_unit).is_ok(),
                "{name}: unit 1-level dequantize codec should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &dequant2, &reduce_unit).is_ok(),
                "{name}: unit 2-level dequantize codec should prepare"
            );
            assert!(
                PreparedLaunch::prepare_composable(&hw, &dequant_tiled, &rms_cube).is_ok(),
                "{name}: cube tiled dequantize should prepare"
            );
            for fixture in &fft_cube_stages {
                assert!(
                    PreparedLaunch::prepare_composable(&hw, fixture, &rms_cube).is_ok(),
                    "{name}: cube FFT {:?} should prepare",
                    fixture.stage
                );
            }
            for fixture in &fft_unit_stages {
                assert!(
                    PreparedLaunch::prepare_composable(&hw, fixture, &reduce_unit).is_ok(),
                    "{name}: unit FFT {:?} should prepare",
                    fixture.stage
                );
            }
            struct TiledConvFixture {
                elem: ElemType,
                sum: ElemType,
            }
            impl Composable for TiledConvFixture {
                fn describe(&self, recorder: &mut CompositionRecorder) {
                    use cubecl::tile::Semiring;
                    use cubek_std::operand::WindowDirection;
                    const B: Dimension = Dimension(0);
                    const CO: Dimension = Dimension(1);
                    const CI: Dimension = Dimension(2);
                    const OH: Dimension = Dimension(5);
                    const TH: Dimension = Dimension(6);
                    const OW: Dimension = Dimension(8);
                    const TW: Dimension = Dimension(9);
                    recorder.dims(&[
                        (B, 2),
                        (OH, 8),
                        (OW, 8),
                        (CO, 32),
                        (TH, 3),
                        (TW, 3),
                        (CI, 32),
                    ]);
                    let lhs = recorder.input(&[B, OH, OW, TH, TW, CI]);
                    recorder.set_windowed_projection_with(
                        lhs,
                        &[1, 1],
                        &[1, 1],
                        &[0, 0],
                        WindowDirection::Forward,
                        false,
                    );
                    let rhs = recorder.input(&[CO, TH, TW, CI]);
                    let prod = recorder.contract(lhs, rhs, Semiring::SumProd, &[TH, TW, CI]);
                    let bias = recorder.input(&[CO]);
                    let out = recorder.map(MapOp::Add, &[prod, bias]);
                    recorder.output(out).dynamic(&[B]);
                    recorder.bind(OperandBindingSpec::plain(lhs, self.elem).with_inner_dim(CI));
                    recorder.bind(OperandBindingSpec::plain(rhs, self.elem).with_inner_dim(CI));
                    recorder.bind_plain(bias, self.elem);
                    recorder.bind(
                        OperandBindingSpec::plain(out, self.elem)
                            .with_inner_dim(CO)
                            .with_accumulator_elem(self.sum),
                    );
                }
            }
            let conv_f32 = TiledConvFixture {
                elem: F32,
                sum: F32,
            };
            assert!(
                PreparedLaunch::prepare_composable(&hw, &conv_f32, &rand_plane).is_ok(),
                "{name}: plane window tiled conv should prepare"
            );
            struct RadixTopKFixture;
            impl Composable for RadixTopKFixture {
                fn describe(&self, recorder: &mut CompositionRecorder) {
                    use cubecl::ir::UIntKind;
                    use cubek_std::algebra::Algebra;
                    const B: Dimension = Dimension(0);
                    const R: Dimension = Dimension(1);
                    const S: Dimension = Dimension(2);
                    recorder.dims(&[(B, 4), (R, 512), (S, 32)]);
                    let x = recorder.input(&[B, R]);
                    let k = recorder.scalar();
                    let (vals, idxs) =
                        recorder.reduce_indexed(x, Algebra::TopK, &[R], &[B, S], Some(k));
                    recorder.output(vals).output(idxs).dynamic(&[B, R, S]);
                    recorder.bind_plain(x, F32);
                    recorder.bind_plain(k, ElemType::UInt(UIntKind::U32));
                    recorder.bind_plain(vals, F32);
                    recorder.bind_plain(idxs, ElemType::UInt(UIntKind::U32));
                }
            }
            assert!(
                PreparedLaunch::prepare_composable(&hw, &RadixTopKFixture, &rms_cube).is_ok(),
                "{name}: cube radix top-k with runtime k should prepare"
            );
        }
    }

    #[test]
    fn hypercube_settings_admits_atomic_sum_without_arrival_gate() {
        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let mut hw = devices::h100();
        devices::features(&mut hw).device_memory_scope = false;

        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 1024)]));
        let x = pc.input(&[R, K]);
        let out = pc.reduce(x, Monoid::Sum, &[K]);
        pc.output(out).dynamic(&[R, K]);
        let stage = ExecutionPlan::plan(
            &hw,
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("sum plans")
        .stages()[0]
            .clone();

        assert!(
            StagePreparer::new()
                .all_settings(&hw, &stage)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Hypercube(_)))
        );
    }

    #[test]
    fn stage_preparer_all_settings_matches_scope_union() {
        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let hw = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 1024)]));
        let x = pc.input(&[R, K]);
        let out = pc.reduce(x, Monoid::Sum, &[K]);
        pc.output(out).dynamic(&[R, K]);
        let stage = ExecutionPlan::plan(
            &hw,
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("sum plans")
        .stages()[0]
            .clone();

        let kind = super::StageKind::classify(&stage);
        let expected: Vec<ScopeSettings> = super::unit_settings_for(&hw, &stage, &kind)
            .into_iter()
            .map(ScopeSettings::Unit)
            .chain(
                super::plane_settings_for(&hw, &stage, &kind)
                    .into_iter()
                    .map(ScopeSettings::Plane),
            )
            .chain(
                super::cube_settings_for_kind(&hw, &stage, &kind)
                    .into_iter()
                    .map(ScopeSettings::Cube),
            )
            .chain(
                super::hypercube_settings_for(&hw, &stage, &kind)
                    .into_iter()
                    .map(ScopeSettings::Hypercube),
            )
            .collect();
        assert_eq!(StagePreparer::new().all_settings(&hw, &stage), expected);
    }

    #[test]
    fn stage_preparer_declines_zero_worker_settings() {
        use cubecl::tile::launch::Decline;

        const R: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let hw = devices::h100();
        let mut pc = ProblemComposition::new(Space::new(&[(R, 4), (K, 1024)]));
        let x = pc.input(&[R, K]);
        let out = pc.reduce(x, Monoid::Sum, &[K]);
        pc.output(out).dynamic(&[R, K]);
        let stage = ExecutionPlan::plan(
            &hw,
            pc,
            &[
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ],
        )
        .expect("sum plans")
        .stages()[0]
            .clone();

        let preparer = StagePreparer::new();
        let zero_cases = [
            (
                ScopeSettings::Unit(UnitCompositionSettings {
                    units_per_cube_count: 0,
                    ..UnitCompositionSettings::DEFAULT
                }),
                ZERO_UNITS,
            ),
            (
                ScopeSettings::Plane(PlaneCompositionSettings {
                    planes_per_cube_count: 0,
                    ..PlaneCompositionSettings::DEFAULT
                }),
                ZERO_PLANES,
            ),
            (
                ScopeSettings::Cube(CubeCompositionSettings {
                    planes_per_cube_count: 0,
                    ..CubeCompositionSettings::DEFAULT
                }),
                ZERO_CUBE_PLANES,
            ),
            (
                ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    planes_per_cube_count: 0,
                    ..HypercubeCompositionSettings::DEFAULT
                }),
                ZERO_PLANES,
            ),
        ];
        for (settings, expected_why) in zero_cases {
            let err = preparer
                .prepare(
                    &hw,
                    &stage,
                    &settings,
                    WorkspacePolicy::Unbounded,
                    None,
                    false,
                )
                .expect_err("zero-worker settings must decline");
            assert!(matches!(err, Decline::Unserved { why } if why == expected_why));
        }
    }
}
