//! Cube-scope launch preparer ([`CubeLaunchPreparer`]) backed by [`CubeStagedMatmulMicrokernel`].

use core::num::NonZeroUsize;

use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Partitioning, Scratch, Space, StageStorage};
use cubek_microkernel::matmul::cube::{
    CubeStagedBoxDecline, CubeStagedFill, CubeStagedMatmulMicrokernel,
    CubeStagedMatmulMicrokernelSettings, CubeStagedNeighbours, CubeStagedStore,
    CubeStagedTmaDecline, CubeStagedTmaStoreDecline, MatmulCubeSpace, MatmulCubeWrite,
    MatmulPlaneLayout,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulDestination, MatmulDim, MatmulDimensions,
    MatmulDimensionsKind, MatmulLayout, MatmulMicrokernel, MatmulOperand, MatmulOperands,
    MatmulReading, MatmulRows, MatmulWorkItem,
};
use cubek_std::algebra::Semiring;
use cubek_std::launch::tma::swizzle_span_bytes;
use cubek_std::layout::ColumnRoles;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel, OperandSource, StageLayout};
use cubek_std::operand::{OperandBindingSpec, OperandSpec, TensorId};
use cubek_std::routine::{CubeResources, Grid, ScratchSpec};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};

use crate::blueprint::CompositionBlueprint;
use crate::compile::{Pattern, StagePlan};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::problem::ElementaryProblem;
use crate::settings::{CubeCompositionSettings, ScopeSettings};

const MAX_REDUCTION_UNROLL_COUNT: u8 = 16;
const BITS_PER_BYTE_COUNT: usize = 8;
const WGMMA_PLANE_GROUP_COUNT: u32 = 4;

const UNSUPPORTED_SCOPE_SETTINGS: &str = "cube launch preparer accepts only cube scope settings";
const UNSUPPORTED_PATTERN: &str = "cube launch preparer currently serves only contraction stages";
const UNSUPPORTED_CONTRACTION_SHAPE: &str =
    "cube launch preparer requires a single AddMul contraction with two inputs and one output";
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
const MISSING_OPERAND_SPEC: &str = "stage problem omits operand metadata referenced by its node";

/// Prepares and estimates cube-scope contraction stages using [`CubeStagedMatmulMicrokernel`].
#[derive(Debug, Default, Clone, Copy)]
pub struct CubeLaunchPreparer {}

impl CubeLaunchPreparer {
    /// Creates a cube-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

impl LaunchPreparer for CubeLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        if stage.problem.pattern != Pattern::Contraction || hw.plane_dim().is_err() {
            return Vec::new();
        }
        list_cube_settings(hw)
            .into_iter()
            .map(ScopeSettings::Cube)
            .collect()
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
        prepare_cube_contraction(hw, stage, &cube, effective_contract)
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

fn list_cube_settings(hw: &Hardware) -> Vec<CubeCompositionSettings> {
    let mut listed = Vec::new();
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
    if hw.bulk_tensor_copy() && has_wgmma(hw) {
        listed.push(CubeCompositionSettings {
            planes_per_cube_count: 8,
            pipelining: Pipelining::DOUBLE,
            filling_planes_count: 1,
            scratch: Scratch::None,
            holder: ComputeScope::MMA_PLANE_GROUP,
            ..CubeCompositionSettings::DEFAULT
        });
    }
    listed
}

fn has_wgmma(hw: &Hardware) -> bool {
    hw.properties.features.matmul.wgmma.iter().next().is_some()
}

struct ContractionSpecs<'a> {
    lhs: &'a OperandSpec,
    rhs: &'a OperandSpec,
    out: &'a OperandSpec,
    m_dim: Dimension,
    n_dim: Dimension,
    k_dim: Dimension,
    batch_dims: Vec<Dimension>,
    accum_elem: ElemType,
}

fn prepare_cube_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &CubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if stage.problem.pattern != Pattern::Contraction {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_PATTERN,
        });
    }
    check_unroll_and_planes(settings)?;
    hw.plane_dim()?;
    check_filler_guards(hw, settings)?;
    check_wgmma_pre_guards(hw, settings)?;

    let specs = extract_contraction(stage)?;
    let lhs_binding = find_binding(&stage.bindings, specs.lhs.id);
    let rhs_binding = find_binding(&stage.bindings, specs.rhs.id);
    let out_binding = find_binding(&stage.bindings, specs.out.id);

    let (m_len, n_len, k_len) = (
        stage.problem.space.extent(specs.m_dim),
        stage.problem.space.extent(specs.n_dim),
        stage.problem.space.extent(specs.k_dim),
    );
    let packings = build_packings(hw, &specs, lhs_binding, rhs_binding)?;
    let is_block_scaled = packings.lhs.is_some() && packings.rhs.is_some();
    if is_block_scaled {
        check_block_scaled_guards(&specs, lhs_binding, rhs_binding, k_len)?;
    }

    let mk_settings = to_microkernel_settings(settings)?;
    let fill = choose_fill(hw, settings);
    if fill.engine == CopyEngine::Tma {
        check_tma_scale_words(&packings)?;
    }

    let item = build_work_item(&specs, packings, m_len, n_len, k_len, contract.is_some());
    CubeStagedMatmulMicrokernel::admits(&item)?;
    let microkernel = pick_microkernel(hw, &item, &mk_settings, fill, settings.store)?;

    let roles = specs.rhs.roles.count();
    if let Some(decline) = CubeStagedBoxDecline::of_planes(microkernel.planes(), roles) {
        return Err(decline.into());
    }
    let work_space = build_work_space(&specs, m_len, n_len, k_len, &item, &stage.problem.space);
    let batch_count = specs.batch_dims.len();
    let cube_space = build_cube_space(
        &work_space,
        &microkernel,
        roles,
        settings.cube_order,
        &item,
        batch_count > 0,
    );
    let contracted = microkernel.contracted(&item);
    let buffers = build_buffers(&specs, lhs_binding, rhs_binding, out_binding, &packings);

    if fill.engine == CopyEngine::Tma {
        check_tma_fill_guards(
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

    let out_width = compute_output_width(
        hw,
        specs.out.storage_elem,
        out_binding,
        &resolved.microkernel,
        n_len,
    );
    let element_count = specs
        .batch_dims
        .iter()
        .fold(m_len.saturating_mul(n_len), |acc, &dim| {
            acc.saturating_mul(stage.problem.space.extent(dim))
        });
    let output_shape = SinkOutputShape {
        width_count: out_width,
        element_count,
        elem_size_bytes: specs.out.storage_elem.size().max(1),
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order: settings.cube_order,
    };
    let output_scope = match settings.holder {
        ComputeScope::MMA_PLANE_GROUP => Scope::PlaneGroup(WGMMA_PLANE_GROUP_COUNT),
        _ => Scope::Cube,
    };
    let supports_sink = settings.store == CubeStagedStore::Fragments;
    let supports_region_handoff =
        settings.store == CubeStagedStore::Tma && fill.engine == CopyEngine::Tma;

    if let Some(sink_contract) = contract {
        let validation = SinkValidationInput {
            contract: *sink_contract,
            output_shape: output_shape.clone(),
            base_shared_memory_bytes: grid.shared_memory,
            scope: output_scope,
            supports_sink,
            has_uniform_control_flow: true,
            supports_region_handoff,
        };
        SinkValidator::new()
            .validate(hw, &validation)
            .map_err(SinkError::into_decline)?;
    }

    let mut estimate = KernelEstimate::from(&grid);
    resolved
        .microkernel
        .estimate(&item, &cube_space, grid.planes(), &mut estimate);

    let blueprint = CompositionBlueprint::for_cube_staged(
        partitioning,
        resolved.walk,
        resolved.storage,
        settings.pipelining.stage_count() as u16,
        settings.reduction_unroll_count,
    );
    let workspace_bytes = total_workspace_bytes(&stage.scratch);

    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes,
        estimate: Some(estimate),
    })
}

fn check_unroll_and_planes(settings: &CubeCompositionSettings) -> Result<(), Decline> {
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

fn extract_contraction(stage: &StagePlan) -> Result<ContractionSpecs<'_>, Decline> {
    let [node] = stage.problem.nodes.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACTION_SHAPE,
        });
    };
    let ElementaryProblem::Contract {
        semiring: Semiring::AddMul,
        dims,
        accum_elem,
    } = &node.problem
    else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACTION_SHAPE,
        });
    };
    let ([lhs_id, rhs_id], [out_id], [k_dim]) = (
        node.inputs.as_slice(),
        node.outputs.as_slice(),
        dims.as_slice(),
    ) else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACTION_SHAPE,
        });
    };
    let lhs = find_operand(&stage.problem.operands, *lhs_id)?;
    let rhs = find_operand(&stage.problem.operands, *rhs_id)?;
    let out = find_operand(&stage.problem.operands, *out_id)?;
    if out.dims.len() < 2 {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACTION_SHAPE,
        });
    }
    let m_dim = out.dims[out.dims.len() - 2];
    let n_dim = out.dims[out.dims.len() - 1];
    let batch_dims = out.dims[..out.dims.len() - 2].to_vec();
    if !lhs.dims.contains(k_dim)
        || !lhs.dims.contains(&m_dim)
        || !rhs.dims.contains(k_dim)
        || !rhs.dims.contains(&n_dim)
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACTION_SHAPE,
        });
    }
    Ok(ContractionSpecs {
        lhs,
        rhs,
        out,
        m_dim,
        n_dim,
        k_dim: *k_dim,
        batch_dims,
        accum_elem: *accum_elem,
    })
}

fn find_operand(operands: &[OperandSpec], id: TensorId) -> Result<&OperandSpec, Decline> {
    operands
        .iter()
        .find(|spec| spec.id == id)
        .ok_or(Decline::Unserved {
            why: MISSING_OPERAND_SPEC,
        })
}

fn find_binding(bindings: &[OperandBindingSpec], id: TensorId) -> Option<&OperandBindingSpec> {
    bindings.iter().find(|spec| spec.id == id)
}

fn build_packings(
    hw: &Hardware,
    specs: &ContractionSpecs<'_>,
    lhs_binding: Option<&OperandBindingSpec>,
    rhs_binding: Option<&OperandBindingSpec>,
) -> Result<MatmulOperands<Option<Packing>>, Decline> {
    let lhs = build_one_packing(hw, specs.lhs, lhs_binding, [M, K], M);
    let rhs = build_one_packing(hw, specs.rhs, rhs_binding, [K, N], N);
    Ok(MatmulOperands {
        lhs,
        rhs,
        out: None,
    })
}

fn build_one_packing(
    hw: &Hardware,
    spec: &OperandSpec,
    binding: Option<&OperandBindingSpec>,
    dims: [Dimension; 2],
    across: Dimension,
) -> Option<Packing> {
    if spec.scheme.levels().count() == 0 && matches!(spec.scheme.store, QuantStore::Native) {
        return None;
    }
    let operand = Operand::of_scheme(&spec.scheme, K, dims)?;
    let operand = match binding.and_then(|b| b.tile_order) {
        Some(order) => {
            let read = hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32));
            operand.in_tile_order(order, across, read)?
        }
        None => operand,
    };
    Some(Packing {
        operand,
        scheme: spec.scheme,
    })
}

fn check_block_scaled_guards(
    specs: &ContractionSpecs<'_>,
    lhs_binding: Option<&OperandBindingSpec>,
    rhs_binding: Option<&OperandBindingSpec>,
    k_len: usize,
) -> Result<(), Decline> {
    let lhs_last = specs.lhs.dims.last().copied();
    if lhs_last != Some(specs.k_dim) {
        return Err(Decline::Unserved {
            why: BLOCK_SCALED_LHS_LAYOUT,
        });
    }
    let rhs_last = specs.rhs.dims.last().copied();
    let rhs_is_packed_u32 = matches!(specs.rhs.scheme.store, QuantStore::PackedU32(_));
    if rhs_last != Some(specs.k_dim) && !rhs_is_packed_u32 {
        return Err(Decline::Unserved {
            why: BLOCK_SCALED_RHS_LAYOUT,
        });
    }
    let required_align = TMA_ALIGNMENT_BYTES as u32;
    for binding in [lhs_binding, rhs_binding].into_iter().flatten() {
        if binding.alignment_bytes != 0 && !binding.alignment_bytes.is_multiple_of(required_align) {
            return Err(Decline::Unserved {
                why: BLOCK_SCALED_ALIGNMENT,
            });
        }
    }
    let lhs_bits = specs.lhs.storage_elem.size_bits().max(1);
    let rhs_bits = specs.rhs.storage_elem.size_bits().max(1);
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

fn to_microkernel_settings(
    settings: &CubeCompositionSettings,
) -> Result<CubeStagedMatmulMicrokernelSettings, Decline> {
    let planes_total = settings.planes_per_cube_count as usize;
    let (planes_m, planes_n) = factor_planes(planes_total);
    let planes_along_k = NonZeroUsize::new(settings.planes_along_k_count as usize)
        .ok_or(Decline::Unserved { why: ZERO_PLANES })?;
    let plane = match settings.holder {
        ComputeScope::MMA_PLANE_GROUP => PlaneFragmentMatmulMicrokernelSettings::grid(1, 16, 4)
            .held_by(ComputeScope::MMA_PLANE_GROUP),
        _ => PlaneFragmentMatmulMicrokernelSettings::DEFAULT,
    };
    let planes = match settings.holder {
        ComputeScope::MMA_PLANE_GROUP => MatmulPlaneLayout::new(2, 1),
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

fn build_work_item(
    specs: &ContractionSpecs<'_>,
    packings: MatmulOperands<Option<Packing>>,
    m_len: usize,
    n_len: usize,
    k_len: usize,
    is_sink: bool,
) -> MatmulWorkItem {
    let lhs_layout = match specs.lhs.dims.last().copied() == Some(specs.k_dim) {
        true => MatmulLayout::Row,
        false => MatmulLayout::Col,
    };
    let rhs_layout = match specs.rhs.dims.last().copied() == Some(specs.n_dim) {
        true => MatmulLayout::Row,
        false => MatmulLayout::Col,
    };
    let blocks = (packings.lhs.is_some() || packings.rhs.is_some()).then_some(MatmulBlocks {
        packings,
        m: m_len,
        n: n_len,
        k: k_len,
    });
    let destination = match is_sink {
        true => MatmulDestination::Sink,
        false => MatmulDestination::Buffer,
    };
    MatmulWorkItem {
        elements: MatmulOperands {
            lhs: specs.lhs.storage_elem,
            rhs: specs.rhs.storage_elem,
            out: specs.out.storage_elem,
        },
        sum: specs.accum_elem,
        layouts: MatmulOperands {
            lhs: lhs_layout,
            rhs: rhs_layout,
            out: MatmulLayout::Row,
        },
        blocks,
        rows: MatmulRows::Tiled,
        destination,
        dimensions: MatmulDimensions::MNK,
        reading: MatmulReading::AsStored,
        sources: MatmulOperands::all(OperandSource::Direct),
    }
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

fn build_work_space(
    specs: &ContractionSpecs<'_>,
    m_len: usize,
    n_len: usize,
    k_len: usize,
    item: &MatmulWorkItem,
    original: &Space,
) -> Space {
    if item.blocks.is_some() {
        return original.clone();
    }
    let mut extents = Vec::with_capacity(specs.batch_dims.len() + 3);
    for &dim in &specs.batch_dims {
        extents.push((dim, original.extent(dim)));
    }
    extents.push((M, m_len));
    extents.push((N, n_len));
    extents.push((K, k_len));
    let mut dynamic = Vec::new();
    for &(orig_dim, mapped_dim) in &[(specs.m_dim, M), (specs.n_dim, N), (specs.k_dim, K)] {
        if original.is_dynamic(orig_dim) {
            dynamic.push(mapped_dim);
        }
    }
    for &dim in &specs.batch_dims {
        if original.is_dynamic(dim) {
            dynamic.push(dim);
        }
    }
    Space::new(&extents).with_dynamic(&dynamic)
}

fn build_cube_space(
    space: &Space,
    microkernel: &CubeStagedMatmulMicrokernel,
    roles: usize,
    cube_order: cubecl::tile::space::CubeOrder,
    item: &MatmulWorkItem,
    batched: bool,
) -> MatmulCubeSpace {
    let levels = microkernel
        .tiling_in(roles)
        .cubes(&[item.dimensions.m, item.dimensions.n])
        .ordered(cube_order)
        .build();
    let partitioning = Partitioning::new(space.clone(), levels);
    let cube = partitioning.box_of(ComputeScope::Cube);
    let leaf = partitioning.leaf();
    let dimensions_kind = MatmulDimensionsKind::from_space(space);
    let overhangs_output =
        partitioning.overhangs(item.dimensions.m) || partitioning.overhangs(item.dimensions.n);
    MatmulCubeSpace {
        space: cube,
        leaf,
        dimensions_kind,
        overhangs_output,
        batched,
    }
}

fn build_buffers(
    specs: &ContractionSpecs<'_>,
    lhs: Option<&OperandBindingSpec>,
    rhs: Option<&OperandBindingSpec>,
    out: Option<&OperandBindingSpec>,
    packings: &MatmulOperands<Option<Packing>>,
) -> MatmulBuffers {
    let align_of = |binding: Option<&OperandBindingSpec>, elem: ElemType| match binding {
        Some(spec) if spec.alignment_bytes > 0 => {
            ElemAlignment::at_start(u64::from(spec.alignment_bytes), elem.size().max(1))
        }
        Some(spec) => ElemAlignment::at_start(spec.placement.start_bytes, elem.size().max(1)),
        None => ElemAlignment::at_start(TMA_ALIGNMENT_BYTES as u64, elem.size().max(1)),
    };
    let start_of =
        |binding: Option<&OperandBindingSpec>| binding.map_or(0, |spec| spec.placement.start_bytes);
    let _ = packings;
    MatmulBuffers {
        alignments: MatmulOperands {
            lhs: align_of(lhs, specs.lhs.storage_elem),
            rhs: align_of(rhs, specs.rhs.storage_elem),
            out: align_of(out, specs.out.storage_elem),
        },
        start_bytes: MatmulOperands {
            lhs: start_of(lhs),
            rhs: start_of(rhs),
            out: start_of(out),
        },
        stored_tiles: MatmulOperands::all(None),
    }
}

fn check_tma_fill_guards(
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

fn compute_output_width(
    hw: &Hardware,
    out_elem: ElemType,
    out_binding: Option<&OperandBindingSpec>,
    microkernel: &CubeStagedMatmulMicrokernel,
    n_len: usize,
) -> usize {
    let mut vec = Vectorization::new();
    let operand = MatmulOperand::Out;
    vec.require(VectorRequirement::Access {
        operand,
        elements: n_len.max(1),
    });
    vec.require(VectorRequirement::Access {
        operand,
        elements: microkernel.plane().leaf_extent(MatmulDim::N).max(1),
    });
    if let Some(binding) = out_binding {
        let align_bytes = binding.alignment_bytes.max(1) as u64;
        vec.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(align_bytes, out_elem.size().max(1)),
        });
    }
    vec.width(operand, |_| hw.vector_ceiling(out_elem)).max(1)
}

fn total_workspace_bytes(scratch: &[ScratchSpec]) -> usize {
    scratch
        .iter()
        .filter(|spec| !spec.is_arrival_counter)
        .fold(0usize, |acc, spec| {
            let align = spec.alignment_bytes.max(1);
            let bytes = spec.element_count.saturating_mul(spec.elem.size().max(1));
            acc.saturating_add(bytes.next_multiple_of(align))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ExecutionPlan;
    use crate::problem::{ProblemComposition, ProblemNode};
    use cubecl::features::MmaConfig;
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubek_std::devices;
    use cubek_std::layout::stored::OuterScaleSpread;
    use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};
    use cubek_std::operand::{NodeId, ProjectionKind};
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
            scheme: QuantScheme::new(QuantValue::F16, QuantStore::Native),
            storage_elem: F16,
            dims: dims.to_vec(),
            codebook: None,
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    fn matmul_stage(hw: &Hardware, m: usize, n: usize, k: usize) -> StagePlan {
        let comp = ProblemComposition {
            space: Space::new(&[(M, m), (N, n), (K, k)]),
            operands: vec![
                float_operand(0, &[M, K]),
                float_operand(1, &[K, N]),
                float_operand(2, &[M, N]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::AddMul,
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
        };
        ExecutionPlan::compile(hw, comp, &[])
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
        let packed_comp = |lhs_dims: &[Dimension]| ProblemComposition {
            space: Space::new(&[(M, 64), (N, 64), (K, 128)]),
            operands: vec![
                OperandSpec {
                    id: TensorId::new(0),
                    scheme: nvfp4_row_scheme(),
                    storage_elem: ElemType::Float(FloatKind::E2M1),
                    dims: lhs_dims.to_vec(),
                    codebook: None,
                    projection: ProjectionKind::Direct,
                    roles: ColumnRoles::Single,
                    is_scalar: false,
                },
                OperandSpec {
                    id: TensorId::new(1),
                    scheme: nvfp4_scheme(),
                    storage_elem: ElemType::Float(FloatKind::E2M1),
                    dims: vec![K, N],
                    codebook: None,
                    projection: ProjectionKind::Direct,
                    roles: ColumnRoles::Single,
                    is_scalar: false,
                },
                float_operand(2, &[M, N]),
            ],
            nodes: vec![ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::AddMul,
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
        };

        let transposed_stage = ExecutionPlan::compile(&hw, packed_comp(&[K, M]), &[])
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

        let bad_binding = OperandBindingSpec {
            id: TensorId::new(0),
            alignment_bytes: 4,
            tile_order: None,
            placement: Placement::dense_rows_of_value_count(128),
            outer_scale_spread: OuterScaleSpread::Whole,
            static_dims: vec![],
        };
        let unaligned_stage = ExecutionPlan::compile(&hw, packed_comp(&[M, K]), &[bad_binding])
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
}
