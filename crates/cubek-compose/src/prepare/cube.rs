//! Cube-scope launch preparer ([`CubeLaunchPreparer`]) backed by [`CubeStagedMatmulMicrokernel`]
//! and [`CubeShuffleMatmulMicrokernel`].

use core::num::NonZeroUsize;

use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{CopyEngine, Decline};
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Partitioning, Scratch, StageStorage};
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeShuffleMatmulMicrokernelSettings, CubeStagedBoxDecline,
    CubeStagedFill, CubeStagedMatmulMicrokernel, CubeStagedMatmulMicrokernelSettings,
    CubeStagedNeighbours, CubeStagedStore, CubeStagedTmaDecline, CubeStagedTmaStoreDecline,
    MatmulCubeSpace, MatmulCubeWrite, MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::{
    PlaneFragmentMatmulMicrokernelSettings, PlaneShuffleMatmulMicrokernel,
};
use cubek_microkernel::matmul::{
    MatmulBuffers, MatmulDim, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRows,
    MatmulWorkItem,
};
use cubek_microkernel::rms_norm::cube::{
    CubeGroupsRmsNormMicrokernel, CubeGroupsRmsNormMicrokernelSettings, CubeRmsNormMicrokernel,
    CubeRmsNormMicrokernelSettings,
};
use cubek_microkernel::rms_norm::plane::PlaneRmsNormMicrokernelSettings;
use cubek_microkernel::rms_norm::{B as RMS_B, R as RMS_R, RmsNormWorkItem};
use cubek_microkernel::row_store::OwnerMemory;
use cubek_microkernel::swiglu::cube::{CubeSwigluMicrokernel, CubeSwigluMicrokernelSettings};
use cubek_microkernel::swiglu::{H as SWIGLU_H, R as SWIGLU_R, SwigluWorkItem};
use cubek_std::launch::tma::swizzle_span_bytes;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel, StageLayout};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};

use crate::blueprint::CompositionBlueprint;
use crate::planning::{
    ContractMicrokernel, MapMicrokernel, MicrokernelNode, RowNormMicrokernel, StagePlan,
};
use crate::prepare::attention::{AttentionPreparer, AttentionSpecs};
use crate::prepare::contraction::{ContractionSpecs, MAX_REDUCTION_UNROLL_COUNT};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::pool::{PoolPreparer, PoolSpecs};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::row_ops::{RmsNormSpecs, RowOpLaunch, RowOpPreparer, SwigluSpecs};
use crate::settings::{CubeCompositionSettings, CubeRowNormMode, ScopeSettings};

const BITS_PER_BYTE_COUNT: usize = 8;
const WGMMA_PLANE_GROUP_COUNT: core::num::NonZeroU32 = core::num::NonZeroU32::new(4).unwrap();
const WGMMA_GRID_M_COUNT: usize = 1;
const WGMMA_GRID_N_COUNT: usize = 16;
const WGMMA_GRID_K_COUNT: usize = 4;
const WGMMA_PLANES_M_COUNT: usize = 2;
const WGMMA_PLANES_N_COUNT: usize = 1;

const UNSUPPORTED_SCOPE_SETTINGS: &str = "cube launch preparer accepts only cube scope settings";
const UNSUPPORTED_STAGE: &str = "cube launch preparer currently serves contraction, reduction, pooling, RMS normalization, and SwiGLU stages";
const UNSUPPORTED_UNROLL_COUNT: &str =
    "cube composition reduction_unroll_count must be between 1 and 16";
const ZERO_PLANES: &str =
    "cube composition requires at least one compute plane and one plane along K";
const FILLER_REQUIRES_MULTI_STAGE: &str =
    "planes set aside to fill require at least two stages in flight";
const FILLER_FORBIDS_SCRATCH: &str =
    "planes set aside to fill forbid bounce scratch on fragment drain";
const FILLER_FORBIDS_SPLIT_K: &str = "planes set aside to fill forbid splitting planes along K";
const WGMMA_REQUIRES_FEATURE: &str =
    "plane-group MMA requires hardware wgmma support and TMA bulk tensor copy";
const WGMMA_REQUIRES_FILLER: &str =
    "plane-group MMA requires at least one plane set aside to fill stages";
const WGMMA_FORBIDS_SPLIT_K: &str = "plane-group MMA forbids splitting planes along K";
const WGMMA_REQUIRES_SWIZZLE: &str =
    "plane-group MMA requires swizzled stage storage (B32, B64, or B128)";
const BLOCK_SCALED_LHS_LAYOUT: &str =
    "block-scaled contraction requires row-major lhs with the contracted dimension innermost";
const BLOCK_SCALED_RHS_LAYOUT: &str =
    "block-scaled contraction requires rhs packed with the contracted dimension as a whole block";
const BLOCK_SCALED_ALIGNMENT: &str =
    "block-scaled contraction requires 16-byte aligned operands and whole 16-byte words along K";
const TMA_SCALES_READ_ALONE: &str =
    "TMA fill requires whole 32-bit block-scale words, not per-block scalar scale reads";
const SHUFFLE_PACKED_UNSUPPORTED: &str =
    "cube shuffle launch preparer requires plain unquantized inputs with a single column role";

/// Prepares and estimates cube-scope contraction, reduction, pooling, RMS normalization, and SwiGLU
/// stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct CubeLaunchPreparer {}

impl CubeLaunchPreparer {
    /// Creates a cube-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }

    /// Validates cube unroll count and plane counts are strictly within bounds.
    pub fn check_unroll_and_planes(settings: &CubeCompositionSettings) -> Result<(), Decline> {
        if settings.reduction_unroll_count == 0
            || settings.reduction_unroll_count > MAX_REDUCTION_UNROLL_COUNT
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_UNROLL_COUNT,
            });
        }
        if settings.planes_per_cube_count == 0 || settings.planes_along_k_count == 0 {
            return Err(Decline::Unserved { why: ZERO_PLANES });
        }
        Ok(())
    }

    /// Converts [`CubeCompositionSettings`] into [`CubeStagedMatmulMicrokernelSettings`].
    pub fn to_microkernel_settings(
        settings: &CubeCompositionSettings,
    ) -> Result<CubeStagedMatmulMicrokernelSettings, Decline> {
        let planes_total = settings.planes_per_cube_count as usize;
        let (planes_m, planes_n) = factor_planes(planes_total);
        let planes_along_k = NonZeroUsize::new(settings.planes_along_k_count as usize)
            .ok_or(Decline::Unserved { why: ZERO_PLANES })?;
        let plane = match settings.holder {
            ComputeScope::MMA_PLANE_GROUP => PlaneFragmentMatmulMicrokernelSettings::grid(
                WGMMA_GRID_M_COUNT,
                WGMMA_GRID_N_COUNT,
                WGMMA_GRID_K_COUNT,
            )
            .held_by(ComputeScope::MMA_PLANE_GROUP),
            _ => PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
        };
        let planes = match settings.holder {
            ComputeScope::MMA_PLANE_GROUP => {
                MatmulPlaneLayout::new(WGMMA_PLANES_M_COUNT, WGMMA_PLANES_N_COUNT)
            }
            _ => MatmulPlaneLayout::new(planes_m, planes_n),
        };
        Ok(CubeStagedMatmulMicrokernelSettings {
            plane,
            planes,
            planes_along_k,
            scratch: settings.scratch,
            pipelining: settings.pipelining,
            stage_layout: settings.stage_layout,
            ..CubeStagedMatmulMicrokernelSettings::DEFAULT
        })
    }

    /// Validates TMA bulk-tensor-copy fill preconditions for a staged cube microkernel.
    pub fn check_tma_fill_guards(
        hw: &Hardware,
        contracted: &MatmulWorkItem,
        buffers: &MatmulBuffers,
        cube_space: &MatmulCubeSpace,
        microkernel: &CubeStagedMatmulMicrokernel,
        n_len: usize,
        roles: ColumnRoles,
    ) -> Result<(), Decline> {
        CopyEngine::Tma.runs_on(&hw.properties)?;
        if let Some(decline) = CubeStagedTmaDecline::new(
            contracted,
            buffers,
            cube_space,
            microkernel,
            (roles, n_len.saturating_mul(roles.count())),
        ) {
            return Err(decline.into());
        }
        Ok(())
    }
}

impl LaunchPreparer for CubeLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        let problem = &stage.problem;
        if problem.has_dual_contraction() {
            if hw.plane_dim().is_err()
                || !AttentionSpecs::extract(stage).is_ok_and(|s| !s.has_qjl_residual)
            {
                return Vec::new();
            }
            return vec![ScopeSettings::Cube(CubeCompositionSettings::DEFAULT)];
        }
        if problem.has_contraction() {
            if hw.plane_dim().is_err() {
                return Vec::new();
            }
            return list_cube_settings(hw, stage)
                .into_iter()
                .map(ScopeSettings::Cube)
                .collect();
        }
        if problem.has_reduction() && PoolSpecs::extract(stage).is_ok() {
            return PoolSpecs::default_settings();
        }
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            return match hw.plane_size().is_ok() && ReduceSpecs::extract(stage).is_ok() {
                true => cube_settings_for(&[4, 1, 2, 8]),
                false => Vec::new(),
            };
        }
        if problem.has_reduction() {
            return match RmsNormSpecs::extract(stage).is_ok() {
                true => cube_settings_for(&[4, 1, 2, 8]),
                false => Vec::new(),
            };
        }
        if problem.is_pointwise() {
            return match SwigluSpecs::extract(stage).is_ok() {
                true => cube_settings_for(&[1, 4]),
                false => Vec::new(),
            };
        }
        Vec::new()
    }

    fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let ScopeSettings::Cube(cube) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        let problem = &stage.problem;
        if problem.has_dual_contraction() {
            return AttentionPreparer::prepare_cube(hw, stage, &cube, effective_contract);
        }
        if problem.has_contraction() {
            return match cube.use_shuffle {
                true => prepare_cube_shuffle(hw, stage, &cube, effective_contract),
                false => prepare_cube_contraction(hw, stage, &cube, effective_contract),
            };
        }
        if problem.has_reduction()
            && let Ok(specs) = PoolSpecs::extract(stage)
        {
            return PoolPreparer::prepare_cube(hw, stage, &specs, &cube, effective_contract);
        }
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            return ReducePreparer::prepare_cube(hw, stage, &cube, effective_contract);
        }
        if problem.has_reduction() {
            return prepare_cube_rms_norm(hw, stage, &cube, effective_contract);
        }
        if problem.is_pointwise() {
            return prepare_cube_swiglu(hw, stage, &cube, effective_contract);
        }
        Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        })
    }

    fn estimate(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
    ) -> Option<KernelEstimate> {
        self.prepare(hw, stage, settings, None).ok()?.estimate
    }
}

fn cube_settings_for(counts: &[u32]) -> Vec<ScopeSettings> {
    counts
        .iter()
        .copied()
        .map(|planes_per_cube_count| {
            ScopeSettings::Cube(CubeCompositionSettings {
                planes_per_cube_count,
                ..CubeCompositionSettings::DEFAULT
            })
        })
        .collect()
}

fn list_cube_settings(hw: &Hardware, stage: &StagePlan) -> Vec<CubeCompositionSettings> {
    let mut listed = Vec::new();
    push_staged_cube_settings(hw, &mut listed);
    maybe_push_wgmma_setting(hw, &mut listed);
    maybe_push_shuffle_setting(hw, stage, &mut listed);
    listed
}

fn push_staged_cube_settings(hw: &Hardware, listed: &mut Vec<CubeCompositionSettings>) {
    let has_async = hw.unit_async_copy() || hw.bulk_tensor_copy();
    for planes_per_cube_count in [8, 4, 2, 1] {
        listed.push(CubeCompositionSettings {
            planes_per_cube_count,
            ..CubeCompositionSettings::DEFAULT
        });
        if has_async {
            listed.push(CubeCompositionSettings {
                planes_per_cube_count,
                pipelining: Pipelining::DOUBLE,
                ..CubeCompositionSettings::DEFAULT
            });
        }
    }
}

fn maybe_push_wgmma_setting(hw: &Hardware, listed: &mut Vec<CubeCompositionSettings>) {
    if !hw.bulk_tensor_copy() || !has_wgmma(hw) {
        return;
    }
    listed.push(CubeCompositionSettings {
        planes_per_cube_count: 8,
        pipelining: Pipelining::DOUBLE,
        filling_planes_count: 1,
        scratch: Scratch::None,
        holder: ComputeScope::MMA_PLANE_GROUP,
        ..CubeCompositionSettings::DEFAULT
    });
}

fn maybe_push_shuffle_setting(
    hw: &Hardware,
    stage: &StagePlan,
    listed: &mut Vec<CubeCompositionSettings>,
) {
    if hw.plane_size().is_err() {
        return;
    }
    let Ok(specs) = ContractionSpecs::extract(stage) else {
        return;
    };
    let m_len = stage.problem.space().extent(specs.m_dim);
    if m_len == 0 || m_len > PlaneShuffleMatmulMicrokernel::MAX_ROWS {
        return;
    }
    listed.push(CubeCompositionSettings {
        use_shuffle: true,
        ..CubeCompositionSettings::DEFAULT
    });
}

fn has_wgmma(hw: &Hardware) -> bool {
    hw.properties.features.matmul.wgmma.iter().next().is_some()
}

fn prepare_cube_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if !stage.problem.has_contraction() || stage.problem.has_dual_contraction() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        });
    }
    CubeLaunchPreparer::check_unroll_and_planes(settings)?;
    hw.plane_dim()?;
    check_filler_guards(hw, settings)?;
    check_wgmma_pre_guards(hw, settings)?;

    let extractor = StageExtractor::new(stage);
    let specs = ContractionSpecs::extract(stage)?;
    let (m_len, n_len, k_len) = (
        stage.problem.space().extent(specs.m_dim),
        stage.problem.space().extent(specs.n_dim),
        stage.problem.space().extent(specs.k_dim),
    );
    let packings = specs.build_packings(hw);
    let is_block_scaled = packings.lhs.is_some() && packings.rhs.is_some();
    if is_block_scaled {
        check_block_scaled_guards(&specs, k_len)?;
    }

    let mk_settings = CubeLaunchPreparer::to_microkernel_settings(settings)?;
    let fill = choose_fill(hw, settings);
    if fill.engine == CopyEngine::Tma {
        check_tma_scale_words(&packings)?;
    }

    let item = specs.build_work_item(
        packings,
        m_len,
        n_len,
        k_len,
        MatmulRows::Tiled,
        contract.is_some(),
    );
    CubeStagedMatmulMicrokernel::admits(&item)?;
    let microkernel = pick_microkernel(hw, &item, &mk_settings, fill, settings.store)?;

    let roles = specs.rhs.roles.count();
    if let Some(decline) = CubeStagedBoxDecline::of_planes(microkernel.planes(), roles) {
        return Err(decline.into());
    }
    let work_space = specs.build_work_space(m_len, n_len, k_len, &item, stage.problem.space());
    let batch_count = specs.batch_dims.len();
    let cube_space = ContractionSpecs::build_cube_space(
        &work_space,
        microkernel.tiling_in(roles),
        settings.cube_order,
        &item,
        batch_count > 0,
        None,
    );
    let contracted = microkernel.contracted(&item);
    let buffers = specs.build_buffers();

    if fill.engine == CopyEngine::Tma {
        CubeLaunchPreparer::check_tma_fill_guards(
            hw,
            &contracted,
            &buffers,
            &cube_space,
            &microkernel,
            n_len,
            specs.rhs.roles,
        )?;
    }
    if settings.store == CubeStagedStore::Tma {
        check_tma_store_guards(hw, &contracted, &buffers, &cube_space, &microkernel)?;
    }

    let resolved = microkernel.resolve(
        hw,
        &contracted,
        packings,
        &cube_space,
        CubeStagedNeighbours::NONE,
    )?;

    if settings.holder == ComputeScope::MMA_PLANE_GROUP {
        check_wgmma_swizzle(
            &contracted,
            &cube_space,
            &resolved.microkernel,
            &resolved.storage,
        )?;
    }

    let launch_tiling = resolved.microkernel.launch_tiling_in(cube_space.roles());
    let levels = launch_tiling
        .cubes(&[item.dimensions.m, item.dimensions.n])
        .ordered(settings.cube_order)
        .batches(&specs.batch_dims)
        .build();
    let partitioning = Partitioning::new(work_space, levels);
    let cube_resources = CubeResources {
        plane_width: resolved.plane_width,
        shared_memory: resolved.shared_memory_bytes,
    };
    let grid = Grid::new(hw, &partitioning, cube_resources)?;

    let out_width = ContractionSpecs::compute_output_width(
        hw,
        specs.out_binding.storage_elem,
        Some(specs.out_binding),
        resolved.microkernel.plane().leaf_extent(MatmulDim::N),
        n_len,
    );
    let element_count = specs.output_element_count(stage.problem.space(), m_len, n_len);
    let output_scope = match settings.holder {
        ComputeScope::MMA_PLANE_GROUP => Scope::PlaneGroup(WGMMA_PLANE_GROUP_COUNT),
        _ => Scope::Cube,
    };
    let output_shape = StageSinkCheck {
        scope: output_scope,
        width_count: out_width,
        element_count,
        elem_size_bytes: specs.out_binding.storage_elem.size().max(1),
        cube_order: settings.cube_order,
        supports_sink: settings.store == CubeStagedStore::Fragments,
        supports_region_handoff: settings.store == CubeStagedStore::Tma
            && fill.engine == CopyEngine::Tma,
    }
    .validate(hw, &grid, contract)?;

    let mut estimate = KernelEstimate::from(&grid);
    resolved
        .microkernel
        .estimate(&item, &cube_space, grid.planes(), &mut estimate);

    let blueprint = CompositionBlueprint::single_with(
        Scope::Cube,
        partitioning,
        MicrokernelNode::Contract(ContractMicrokernel::CubeStaged(resolved.walk)),
        resolved.storage,
        settings.pipelining.stage_count() as u16,
        settings.reduction_unroll_count,
    );

    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: extractor.workspace_bytes(),
        estimate: Some(estimate),
    })
}

fn prepare_cube_shuffle(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if !stage.problem.has_contraction() || stage.problem.has_dual_contraction() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        });
    }
    CubeLaunchPreparer::check_unroll_and_planes(settings)?;
    hw.plane_size()?;

    let extractor = StageExtractor::new(stage);
    let specs = ContractionSpecs::extract(stage)?;
    if ContractionSpecs::is_packed(specs.lhs_binding)
        || ContractionSpecs::is_packed(specs.rhs_binding)
        || specs.rhs.roles != ColumnRoles::Single
    {
        return Err(Decline::Unserved {
            why: SHUFFLE_PACKED_UNSUPPORTED,
        });
    }
    let (m_len, n_len, k_len) = (
        stage.problem.space().extent(specs.m_dim),
        stage.problem.space().extent(specs.n_dim),
        stage.problem.space().extent(specs.k_dim),
    );
    let item = specs.build_work_item(
        MatmulOperands::all(None),
        m_len,
        n_len,
        k_len,
        MatmulRows::Whole(m_len),
        contract.is_some(),
    );
    let microkernel = CubeShuffleMatmulMicrokernel::best(
        hw,
        &item,
        &CubeShuffleMatmulMicrokernelSettings::DEFAULT,
    )?;
    let work_space = specs.build_work_space(m_len, n_len, k_len, &item, stage.problem.space());
    let levels = microkernel
        .statement()
        .tiling
        .cubes(&[M, N])
        .ordered(CubeOrder::RowMajor)
        .batches(&specs.batch_dims)
        .build();
    let partitioning = Partitioning::new(work_space, levels);
    let cube_box = partitioning.box_of(ComputeScope::Cube);
    let cells = cube_box.extent(M).saturating_mul(cube_box.extent(N));
    let shared_memory = microkernel.shared_memory(&item, cells);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory,
        },
    )?;

    let out_width = ContractionSpecs::compute_output_width(
        hw,
        specs.out_binding.storage_elem,
        Some(specs.out_binding),
        partitioning.leaf().extent(N).max(1),
        n_len,
    );
    let element_count = specs.output_element_count(stage.problem.space(), m_len, n_len);
    let output_shape = StageSinkCheck::row_major(
        Scope::Cube,
        out_width,
        element_count,
        specs.out_binding.storage_elem.size().max(1),
        true,
    )
    .validate(hw, &grid, contract)?;

    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);

    let blueprint = CompositionBlueprint::single_with(
        Scope::Cube,
        partitioning,
        MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
            microkernel: microkernel.resolved(),
            reads: microkernel.reads(&item),
            persistent: false,
        }),
        StageStorage::STRIDED,
        1,
        settings.reduction_unroll_count,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: extractor.workspace_bytes(),
        estimate: Some(estimate),
    })
}

fn prepare_cube_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    CubeLaunchPreparer::check_unroll_and_planes(settings)?;
    let specs = RmsNormSpecs::extract(stage)?;
    let item = specs.widest_width(hw, stage);
    let target_planes =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let plane_mk_settings = CubeRmsNormMicrokernelSettings {
        plane: PlaneRmsNormMicrokernelSettings,
        planes: target_planes,
    };

    match settings.row_norm {
        CubeRowNormMode::Auto => {
            if let Ok(microkernel) = CubeRmsNormMicrokernel::best(hw, &item, &plane_mk_settings) {
                return finalize_cube_rms_norm(hw, stage, contract, &specs, item, microkernel);
            }
            finalize_cube_groups_rms_norm(hw, stage, contract, &specs, item, settings)
        }
        CubeRowNormMode::Plane => {
            let microkernel = CubeRmsNormMicrokernel::best(hw, &item, &plane_mk_settings)?;
            finalize_cube_rms_norm(hw, stage, contract, &specs, item, microkernel)
        }
        CubeRowNormMode::Groups => {
            finalize_cube_groups_rms_norm(hw, stage, contract, &specs, item, settings)
        }
    }
}

fn finalize_cube_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RmsNormSpecs,
    item: RmsNormWorkItem,
    microkernel: CubeRmsNormMicrokernel,
) -> Result<PreparedStage, Decline> {
    let store = specs.store;
    store.runs_on(hw)?;
    let plane_box = [vec![(RMS_R, 1)], store.width_dimensions(microkernel.run())].concat();
    let levels = Levels::leaf(&plane_box)
        .planes(&[(store.cut(), microkernel.planes())])
        .cubes(&[RMS_R])
        .batches(&[RMS_B])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RmsNormWorkItem {
        lane_count: width,
        ..item
    };
    let stage_bytes = store.stage_bytes(specs.dim_count, specs.element);
    let staging = specs.cube_staging(1, microkernel.run());
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lanes() as u32,
                shared_memory: microkernel.shared_memory() + stage_bytes,
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store,
        },
        MicrokernelNode::RowNorm(RowNormMicrokernel::CubeRmsNorm { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn finalize_cube_groups_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    specs: &RmsNormSpecs,
    item: RmsNormWorkItem,
    settings: &CubeCompositionSettings,
) -> Result<PreparedStage, Decline> {
    let mk_settings = CubeGroupsRmsNormMicrokernelSettings {
        units: settings
            .units_per_group_count
            .unwrap_or(CubeGroupsRmsNormMicrokernelSettings::DEFAULT.units),
    };
    let microkernel = CubeGroupsRmsNormMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: specs.dim_count,
            element: specs.element,
            scratch_bytes: microkernel.shared_memory(),
        },
    );
    let max_by_units =
        (hw.properties.hardware.max_units_per_cube as usize / microkernel.units().max(1)).max(1);
    let target_groups =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let groups = target_groups.get().min(max_by_units).min(staged).max(1);
    let row_box = [vec![(RMS_R, 1)], store.width_dimensions(specs.dim_count)].concat();
    let levels = Levels::leaf(&row_box)
        .planes(&[(RMS_R, groups)])
        .cubes(&[RMS_R])
        .batches(&[RMS_B])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RmsNormWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Cube).extent(RMS_R);
    let staging = specs.cube_staging(rows, specs.dim_count);
    let stage_bytes = store.stage_bytes(groups.saturating_mul(specs.dim_count), specs.element);
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.units() as u32,
                shared_memory: groups
                    .saturating_mul(microkernel.shared_memory())
                    .saturating_add(stage_bytes),
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store,
        },
        MicrokernelNode::RowNorm(RowNormMicrokernel::CubeGroupsRmsNorm { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn prepare_cube_swiglu(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    CubeLaunchPreparer::check_unroll_and_planes(settings)?;
    let specs = SwigluSpecs::extract(stage)?;
    let item = specs.widest_width(hw, stage);
    let max_cubes_x = hw.properties.hardware.max_cube_count.0.max(1) as usize;
    let groups_to_fit = specs.row_count.div_ceil(max_cubes_x).max(1);
    let max_units = hw.properties.hardware.max_units_per_cube as usize;
    let target_units = settings
        .units_per_group_count
        .unwrap_or(CubeSwigluMicrokernelSettings::DEFAULT.units)
        .get();
    let capped_units = (max_units / groups_to_fit).max(1).min(target_units);
    let mk_settings = CubeSwigluMicrokernelSettings {
        units: NonZeroUsize::new(capped_units).unwrap_or(NonZeroUsize::MIN),
        lines: settings
            .lines_per_unit_count
            .unwrap_or(CubeSwigluMicrokernelSettings::DEFAULT.lines),
    };
    let microkernel = CubeSwigluMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: microkernel.run(),
            element: specs.element,
            scratch_bytes: 0,
        },
    );
    let groups = (settings.planes_per_cube_count as usize)
        .max(groups_to_fit)
        .min((max_units / microkernel.units().max(1)).max(1))
        .min(staged)
        .max(1);
    let run_box = [
        vec![(SWIGLU_R, 1), (SWIGLU_H, 2)],
        store.width_dimensions(microkernel.run()),
    ]
    .concat();
    let levels = Levels::leaf(&run_box)
        .planes(&[(SWIGLU_R, groups)])
        .cubes(&[SWIGLU_R, store.cut()])
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = SwigluWorkItem {
        lane_count: width,
        ..item
    };
    let cube_box = partitioning.box_of(ComputeScope::Cube);
    let staging = specs.cube_staging(&cube_box);
    let stage_bytes = store.stage_bytes(groups.saturating_mul(microkernel.run()), specs.element);
    let element_count = specs.row_count.saturating_mul(specs.dim_count);
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.units() as u32,
                shared_memory: stage_bytes,
            },
            lane_count: width,
            element_count,
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: false,
            store,
        },
        MicrokernelNode::Map(MapMicrokernel::CubeSwiglu { microkernel, store }),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn check_filler_guards(hw: &Hardware, settings: &CubeCompositionSettings) -> Result<(), Decline> {
    if settings.filling_planes_count == 0 {
        return Ok(());
    }
    CopyEngine::Tma.runs_on(&hw.properties)?;
    if settings.pipelining.stage_count() < 2 {
        return Err(Decline::Unserved {
            why: FILLER_REQUIRES_MULTI_STAGE,
        });
    }
    if settings.scratch != Scratch::None {
        return Err(Decline::Unserved {
            why: FILLER_FORBIDS_SCRATCH,
        });
    }
    if settings.planes_along_k_count > 1 {
        return Err(Decline::Unserved {
            why: FILLER_FORBIDS_SPLIT_K,
        });
    }
    Ok(())
}

fn check_wgmma_pre_guards(
    hw: &Hardware,
    settings: &CubeCompositionSettings,
) -> Result<(), Decline> {
    if settings.holder != ComputeScope::MMA_PLANE_GROUP {
        return Ok(());
    }
    if !hw.bulk_tensor_copy() || !has_wgmma(hw) {
        return Err(Decline::Unserved {
            why: WGMMA_REQUIRES_FEATURE,
        });
    }
    if settings.filling_planes_count == 0 {
        return Err(Decline::Unserved {
            why: WGMMA_REQUIRES_FILLER,
        });
    }
    if settings.planes_along_k_count > 1 {
        return Err(Decline::Unserved {
            why: WGMMA_FORBIDS_SPLIT_K,
        });
    }
    if settings.stage_layout != StageLayout::SwizzledBlocks {
        return Err(Decline::Unserved {
            why: WGMMA_REQUIRES_SWIZZLE,
        });
    }
    Ok(())
}

fn check_wgmma_swizzle(
    contracted: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
    storage: &StageStorage,
) -> Result<(), Decline> {
    let stage = microkernel.stage(cube_space);
    let orders = microkernel.plane().statement().orders;
    for operand in MatmulOperand::INPUTS {
        let space = stage.operand_space(operand, orders);
        let elem = contracted.elements.get(operand);
        let swizzle = storage
            .tma_swizzle(&space, 1, elem.size_bits())
            .map_err(|_| Decline::Unserved {
                why: WGMMA_REQUIRES_SWIZZLE,
            })?;
        if swizzle_span_bytes(swizzle).is_none() {
            return Err(Decline::Unserved {
                why: WGMMA_REQUIRES_SWIZZLE,
            });
        }
    }
    Ok(())
}

fn check_block_scaled_guards(specs: &ContractionSpecs<'_>, k_len: usize) -> Result<(), Decline> {
    let lhs_last = specs.lhs.dims.last().copied();
    if lhs_last != Some(specs.k_dim) {
        return Err(Decline::Unserved {
            why: BLOCK_SCALED_LHS_LAYOUT,
        });
    }
    let rhs_last = specs.rhs.dims.last().copied();
    let rhs_is_packed_u32 = matches!(specs.rhs_binding.scheme.store, QuantStore::PackedU32(_));
    if rhs_last != Some(specs.k_dim) && !rhs_is_packed_u32 {
        return Err(Decline::Unserved {
            why: BLOCK_SCALED_RHS_LAYOUT,
        });
    }
    let required_align = TMA_ALIGNMENT_BYTES as u32;
    for binding in [specs.lhs_binding, specs.rhs_binding] {
        if binding.alignment_bytes != 0 && !binding.alignment_bytes.is_multiple_of(required_align) {
            return Err(Decline::Unserved {
                why: BLOCK_SCALED_ALIGNMENT,
            });
        }
    }
    let lhs_bits = specs.lhs_binding.storage_elem.size_bits().max(1);
    let rhs_bits = specs.rhs_binding.storage_elem.size_bits().max(1);
    let required_bits = TMA_ALIGNMENT_BYTES * BITS_PER_BYTE_COUNT;
    if !k_len.saturating_mul(lhs_bits).is_multiple_of(required_bits)
        || !k_len.saturating_mul(rhs_bits).is_multiple_of(required_bits)
    {
        return Err(Decline::Unserved {
            why: BLOCK_SCALED_ALIGNMENT,
        });
    }
    Ok(())
}

fn check_tma_scale_words(packings: &MatmulOperands<Option<Packing>>) -> Result<(), Decline> {
    for operand in MatmulOperand::INPUTS {
        if packings
            .get(operand)
            .is_some_and(|packing| packing.reads_scales_alone())
        {
            return Err(Decline::Unserved {
                why: TMA_SCALES_READ_ALONE,
            });
        }
    }
    Ok(())
}

fn factor_planes(total: usize) -> (usize, usize) {
    match total {
        1 => (1, 1),
        2 => (1, 2),
        4 => (2, 2),
        8 => (2, 4),
        16 => (4, 4),
        other => {
            let mut rows = 1usize;
            while rows.saturating_mul(rows) <= other {
                if other.is_multiple_of(rows) {
                    let next = rows + 1;
                    if next.saturating_mul(next) > other {
                        return (rows, other / rows);
                    }
                }
                rows += 1;
            }
            (1, other.max(1))
        }
    }
}

fn choose_fill(hw: &Hardware, settings: &CubeCompositionSettings) -> CubeStagedFill {
    if settings.filling_planes_count > 0 || settings.store == CubeStagedStore::Tma {
        return CubeStagedFill {
            engine: CopyEngine::Tma,
            filling_planes: settings.filling_planes_count as usize,
        };
    }
    CubeStagedFill::on(hw)
}

fn pick_microkernel(
    hw: &Hardware,
    item: &MatmulWorkItem,
    settings: &CubeStagedMatmulMicrokernelSettings,
    fill: CubeStagedFill,
    store: CubeStagedStore,
) -> Result<CubeStagedMatmulMicrokernel, Decline> {
    let landed = fill.engine == CopyEngine::Tma;
    CubeStagedMatmulMicrokernel::candidates(hw, item, settings)
        .filter(|candidate| !landed || item.blocks.is_some() || candidate.decoded().is_none())
        .find_map(|candidate| candidate.with_fill(fill).with_store(store).summed(hw, item))
        .ok_or(Decline::Unserved {
            why: CubeStagedMatmulMicrokernel::decline(settings),
        })
}

fn check_tma_store_guards(
    hw: &Hardware,
    contracted: &MatmulWorkItem,
    buffers: &MatmulBuffers,
    cube_space: &MatmulCubeSpace,
    microkernel: &CubeStagedMatmulMicrokernel,
) -> Result<(), Decline> {
    if let Some(decline) = CubeStagedTmaStoreDecline::new(
        hw,
        contracted,
        buffers,
        cube_space,
        MatmulCubeWrite::Replace,
        microkernel.planes(),
        microkernel.planes_along_k(),
    ) {
        return Err(decline.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ExecutionPlan;
    use crate::planning::{ProblemCompositionParts, ProblemNode};
    use crate::problem::{ElementaryProblem, ProblemComposition};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Semiring, Space};
    use cubek_std::devices;
    use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};
    use cubek_std::matmul_dimensions::K;
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};
    use cubek_std::tensor::Placement;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn h100_with_mma() -> Hardware {
        let cfg = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m: 16,
            n: 16,
            k: 16,
        };
        devices::offering_cmma(devices::h100(), [cfg])
    }

    fn float_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    fn f16_triple_bindings() -> [OperandBindingSpec; 3] {
        [
            OperandBindingSpec::plain(TensorId::new(0), F16),
            OperandBindingSpec::plain(TensorId::new(1), F16),
            OperandBindingSpec::plain(TensorId::new(2), F16),
        ]
    }

    fn matmul_stage(hw: &Hardware, m: usize, n: usize, k: usize) -> StagePlan {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, m), (N, n), (K, k)]),
            operands: vec![
                float_operand(0, &[M, K]),
                float_operand(1, &[K, N]),
                float_operand(2, &[M, N]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::SumProd,
                    dims: vec![K],
                    accum_elem: F32,
                },
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs: vec![TensorId::new(2)],
                subspace_dims: vec![M, N, K],
            }],
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(2)],
            dynamic_dims: vec![],
        });
        ExecutionPlan::plan(hw, comp, &f16_triple_bindings())
            .expect("valid matmul composition")
            .stages()[0]
            .clone()
    }

    #[test]
    fn declines_on_featureless_hardware_without_subgroups() {
        let hw = devices::wgpu_no_subgroups();
        let stage = matmul_stage(&hw, 64, 64, 64);
        let preparer = CubeLaunchPreparer::new();
        assert!(preparer.prepare_settings(&hw, &stage).is_empty());
        let err = preparer
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect_err("featureless device must decline");
        assert!(!err.is_broken());
    }

    #[test]
    fn prepares_float_contraction_on_h100() {
        let hw = h100_with_mma();
        let stage = matmul_stage(&hw, 128, 128, 64);
        let preparer = CubeLaunchPreparer::new();
        let prepared = preparer
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                None,
            )
            .expect("h100 should prepare default cube contraction");
        assert_eq!(prepared.output_shape.element_count, 128 * 128);
        assert!(prepared.estimate.is_some());
    }

    #[test]
    fn filler_guards_reject_single_stage_scratch_and_split_k() {
        let hw = h100_with_mma();
        let stage = matmul_stage(&hw, 128, 128, 64);
        let preparer = CubeLaunchPreparer::new();

        let single = CubeCompositionSettings {
            filling_planes_count: 1,
            pipelining: Pipelining::SINGLE,
            scratch: Scratch::None,
            ..CubeCompositionSettings::DEFAULT
        };
        assert_eq!(
            preparer
                .prepare(&hw, &stage, &ScopeSettings::Cube(single), None)
                .err(),
            Some(Decline::Unserved {
                why: FILLER_REQUIRES_MULTI_STAGE
            })
        );

        let bounce = CubeCompositionSettings {
            filling_planes_count: 1,
            pipelining: Pipelining::DOUBLE,
            scratch: Scratch::OneTile,
            ..CubeCompositionSettings::DEFAULT
        };
        assert_eq!(
            preparer
                .prepare(&hw, &stage, &ScopeSettings::Cube(bounce), None)
                .err(),
            Some(Decline::Unserved {
                why: FILLER_FORBIDS_SCRATCH
            })
        );

        let split_k = CubeCompositionSettings {
            filling_planes_count: 1,
            pipelining: Pipelining::DOUBLE,
            scratch: Scratch::None,
            planes_along_k_count: 2,
            ..CubeCompositionSettings::DEFAULT
        };
        assert_eq!(
            preparer
                .prepare(&hw, &stage, &ScopeSettings::Cube(split_k), None)
                .err(),
            Some(Decline::Unserved {
                why: FILLER_FORBIDS_SPLIT_K
            })
        );
    }

    #[test]
    fn wgmma_guard_rejects_missing_feature_and_non_swizzled_layout() {
        let hw_no_wgmma = h100_with_mma();
        let stage = matmul_stage(&hw_no_wgmma, 128, 128, 64);
        let preparer = CubeLaunchPreparer::new();
        let wgmma = CubeCompositionSettings {
            holder: ComputeScope::MMA_PLANE_GROUP,
            filling_planes_count: 1,
            pipelining: Pipelining::DOUBLE,
            scratch: Scratch::None,
            stage_layout: StageLayout::SwizzledBlocks,
            ..CubeCompositionSettings::DEFAULT
        };
        assert_eq!(
            preparer
                .prepare(&hw_no_wgmma, &stage, &ScopeSettings::Cube(wgmma), None)
                .err(),
            Some(Decline::Unserved {
                why: WGMMA_REQUIRES_FEATURE
            })
        );

        let hw_wgmma = devices::offering_wgmma(
            h100_with_mma(),
            [cubecl::features::WgmmaConfig {
                elems: cubecl::features::WgmmaElems {
                    a: F16,
                    b: F16,
                    cd: F32,
                },
                m: 64,
                n_granularity: 8,
                n_max: 256,
                k: 16,
            }],
        );
        let unswizzled = CubeCompositionSettings {
            stage_layout: StageLayout::Strided,
            ..wgmma
        };
        assert_eq!(
            preparer
                .prepare(&hw_wgmma, &stage, &ScopeSettings::Cube(unswizzled), None)
                .err(),
            Some(Decline::Unserved {
                why: WGMMA_REQUIRES_SWIZZLE
            })
        );
    }

    #[test]
    fn block_scaled_guard_rejects_transposed_lhs_and_unaligned_binding() {
        let hw = h100_with_mma();
        let preparer = CubeLaunchPreparer::new();
        let packed_comp = |lhs_dims: &[Dimension]| {
            ProblemComposition::from_parts(ProblemCompositionParts {
                space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
                operands: vec![
                    float_operand(0, lhs_dims),
                    float_operand(1, &[K, N]),
                    float_operand(2, &[M, N]),
                ],
                nodes: vec![ProblemNode {
                    id: NodeId::new(0),
                    problem: ElementaryProblem::Contract {
                        semiring: Semiring::SumProd,
                        dims: vec![K],
                        accum_elem: F32,
                    },
                    inputs: vec![TensorId::new(0), TensorId::new(1)],
                    outputs: vec![TensorId::new(2)],
                    subspace_dims: vec![M, N, K],
                }],
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs: vec![TensorId::new(2)],
                dynamic_dims: vec![],
            })
        };

        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let packed_bindings = |lhs_align: u32| {
            [
                OperandBindingSpec::stored(TensorId::new(0), e2m1, nvfp4_row_scheme())
                    .with_alignment_bytes(lhs_align)
                    .with_placement(Placement::dense_rows_of_value_count(128)),
                OperandBindingSpec::stored(TensorId::new(1), e2m1, nvfp4_scheme()),
                OperandBindingSpec::plain(TensorId::new(2), F16),
            ]
        };

        let transposed_stage = ExecutionPlan::plan(&hw, packed_comp(&[K, M]), &packed_bindings(0))
            .expect("valid")
            .stages()[0]
            .clone();
        assert_eq!(
            preparer
                .prepare(
                    &hw,
                    &transposed_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    None,
                )
                .err(),
            Some(Decline::Unserved {
                why: BLOCK_SCALED_LHS_LAYOUT
            })
        );

        let unaligned_stage = ExecutionPlan::plan(&hw, packed_comp(&[M, K]), &packed_bindings(4))
            .expect("valid")
            .stages()[0]
            .clone();
        assert_eq!(
            preparer
                .prepare(
                    &hw,
                    &unaligned_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    None,
                )
                .err(),
            Some(Decline::Unserved {
                why: BLOCK_SCALED_ALIGNMENT
            })
        );
    }

    #[test]
    fn sink_contract_validation_enforces_shared_memory_and_unit_bounds() {
        let hw = h100_with_mma();
        let stage = matmul_stage(&hw, 128, 128, 64);
        let preparer = CubeLaunchPreparer::new();
        let settings = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);

        let tight_smem = SinkContract {
            extra_shared_memory_bytes: hw.shared_memory_budget(),
            ..SinkContract::default()
        };
        let err = preparer
            .prepare(&hw, &stage, &settings, Some(&tight_smem))
            .expect_err("over-budget sink shared memory must decline");
        assert!(!err.is_broken());

        let tight_units = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        let err = preparer
            .prepare(&hw, &stage, &settings, Some(&tight_units))
            .expect_err("over-budget total units must decline");
        assert!(!err.is_broken());
    }

    #[test]
    fn prepares_cube_shuffle_for_few_rows_and_declines_without_committed_plane() {
        let hw = devices::strix_halo();
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, 1), (N, 2048), (K, 2048)]),
            operands: vec![
                float_operand(0, &[M, K]),
                float_operand(1, &[N, K]),
                float_operand(2, &[M, N]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::SumProd,
                    dims: vec![K],
                    accum_elem: F32,
                },
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs: vec![TensorId::new(2)],
                subspace_dims: vec![M, N, K],
            }],
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(2)],
            dynamic_dims: vec![],
        });
        let bindings = f16_triple_bindings();
        let stage = ExecutionPlan::plan(&hw, comp.clone(), &bindings)
            .expect("valid stage")
            .stages()[0]
            .clone();
        let settings = ScopeSettings::Cube(CubeCompositionSettings {
            use_shuffle: true,
            ..CubeCompositionSettings::DEFAULT
        });
        let prepared = CubeLaunchPreparer::new()
            .prepare(&hw, &stage, &settings, None)
            .expect("cube shuffle prepares on strix_halo");
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Contract(
                ContractMicrokernel::CubeShuffle { .. }
            ))
        ));

        let uncommitted = devices::rdna_range();
        let uncommitted_stage = ExecutionPlan::plan(&uncommitted, comp, &bindings)
            .expect("valid stage")
            .stages()[0]
            .clone();
        let err = CubeLaunchPreparer::new()
            .prepare(&uncommitted, &uncommitted_stage, &settings, None)
            .expect_err("cube shuffle declines without committed plane width");
        assert!(!err.is_broken());
    }
}
