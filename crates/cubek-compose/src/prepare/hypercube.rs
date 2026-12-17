//! Hypercube-scope launch preparer ([`HypercubeLaunchPreparer`]) backed by
//! [`HypercubeStagedMatmulMicrokernel`] and [`HypercubeArrivalGate`].

use cubecl::tile::Partitioning;
use cubecl::tile::launch::{CopyEngine, Decline};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::matmul::cube::{
    CubeStagedFill, CubeStagedNeighbours, CubeStagedWindowPlacement,
};
use cubek_microkernel::matmul::hypercube::{
    HypercubeStagedMatmulMicrokernel, HypercubeStagedMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulDim, MatmulMicrokernel, MatmulRows};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::compile::{Pattern, StagePlan};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::prepare::attention::{extract_attention, prepare_hypercube_attention};
use crate::prepare::contraction::{
    build_buffers, build_cube_space_from_levels, build_packings, build_work_item, build_work_space,
    compute_output_width, extract_contraction, find_binding, output_element_count,
    total_workspace_bytes,
};
use crate::prepare::cube::{
    check_tma_fill_guards, check_unroll_and_planes, to_microkernel_settings,
};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{extract_reduce, prepare_hypercube_reduce};
use crate::settings::{CubeCompositionSettings, HypercubeCompositionSettings, ScopeSettings};

const ARRIVAL_SLOT_BYTES: usize = size_of::<u32>();
const DEFAULT_SPLIT_COUNTS: [u32; 3] = [4, 2, 1];

const UNSUPPORTED_SCOPE_SETTINGS: &str =
    "hypercube launch preparer accepts only hypercube scope settings";
const UNSUPPORTED_PATTERN: &str =
    "hypercube launch preparer currently serves only contraction stages";
const ZERO_SPLIT_COUNT: &str = "hypercube composition split_count must be at least 1";
const UNSIZED_WORKERS: &str =
    "hypercube launch preparer requires a device reporting at least one compute worker";
const ZERO_EXTENT: &str = "hypercube last-arrival composition requires non-zero extents";
const MULTI_ROLE_UNSUPPORTED: &str =
    "hypercube launch preparer requires a single column role on rhs";
const FILLER_UNSUPPORTED: &str =
    "hypercube last-arrival composition forbids dedicated filling planes and split-K planes";
const WGMMA_UNSUPPORTED: &str = "hypercube last-arrival composition forbids plane-group MMA";

/// Prepares and estimates hypercube-scope split-reduction contraction stages using
/// [`HypercubeStagedMatmulMicrokernel`] merged by last arrival.
#[derive(Debug, Default, Clone, Copy)]
pub struct HypercubeLaunchPreparer {}

impl HypercubeLaunchPreparer {
    /// Creates a hypercube-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

impl LaunchPreparer for HypercubeLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        match stage.problem.pattern {
            Pattern::RowReduction | Pattern::RadixSelect => {
                if hw.plane_size().is_err()
                    || HypercubeArrivalGate::runs_on(hw).is_err()
                    || extract_reduce(stage).is_err()
                {
                    return Vec::new();
                }
                return vec![ScopeSettings::Hypercube(
                    HypercubeCompositionSettings::DEFAULT,
                )];
            }
            Pattern::AttentionDiamond => {
                if hw.plane_dim().is_err()
                    || HypercubeArrivalGate::runs_on(hw).is_err()
                    || extract_attention(stage).is_err()
                {
                    return Vec::new();
                }
                return vec![ScopeSettings::Hypercube(
                    HypercubeCompositionSettings::DEFAULT,
                )];
            }
            Pattern::Contraction => {}
            _ => return Vec::new(),
        }
        if HypercubeArrivalGate::runs_on(hw).is_err()
            || hw.workers().is_none_or(|workers| workers == 0)
            || hw.plane_dim().is_err()
        {
            return Vec::new();
        }
        let has_async = hw.unit_async_copy() || hw.bulk_tensor_copy();
        let mut listed = Vec::new();
        for split_count in DEFAULT_SPLIT_COUNTS {
            listed.push(ScopeSettings::Hypercube(HypercubeCompositionSettings {
                split_count,
                ..HypercubeCompositionSettings::DEFAULT
            }));
            if has_async {
                listed.push(ScopeSettings::Hypercube(HypercubeCompositionSettings {
                    split_count,
                    cube: CubeCompositionSettings {
                        pipelining: Pipelining::DOUBLE,
                        ..CubeCompositionSettings::DEFAULT
                    },
                    ..HypercubeCompositionSettings::DEFAULT
                }));
            }
        }
        listed
    }

    fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let ScopeSettings::Hypercube(hc) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        match stage.problem.pattern {
            Pattern::Contraction => {
                prepare_hypercube_contraction(hw, stage, &hc, effective_contract)
            }
            Pattern::AttentionDiamond => {
                prepare_hypercube_attention(hw, stage, &hc, effective_contract)
            }
            Pattern::RowReduction | Pattern::RadixSelect => {
                prepare_hypercube_reduce(hw, stage, &hc, effective_contract)
            }
            _ => Err(Decline::Unserved {
                why: UNSUPPORTED_PATTERN,
            }),
        }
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

fn prepare_hypercube_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &HypercubeCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if stage.problem.pattern != Pattern::Contraction {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_PATTERN,
        });
    }
    HypercubeArrivalGate::runs_on(hw)?;
    if settings.split_count == 0 {
        return Err(Decline::Unserved {
            why: ZERO_SPLIT_COUNT,
        });
    }
    let workers = hw
        .workers()
        .filter(|&count| count > 0)
        .ok_or(Decline::Unserved {
            why: UNSIZED_WORKERS,
        })?;
    check_unroll_and_planes(&settings.cube)?;
    hw.plane_dim()?;
    if settings.cube.filling_planes_count > 0 || settings.cube.planes_along_k_count > 1 {
        return Err(Decline::Unserved {
            why: FILLER_UNSUPPORTED,
        });
    }
    if settings.cube.holder == ComputeScope::MMA_PLANE_GROUP {
        return Err(Decline::Unserved {
            why: WGMMA_UNSUPPORTED,
        });
    }

    let specs = extract_contraction(stage)?;
    if specs.rhs.roles != ColumnRoles::Single {
        return Err(Decline::Unserved {
            why: MULTI_ROLE_UNSUPPORTED,
        });
    }
    let (m_len, n_len, k_len) = (
        stage.problem.space.extent(specs.m_dim),
        stage.problem.space.extent(specs.n_dim),
        stage.problem.space.extent(specs.k_dim),
    );
    if m_len == 0
        || n_len == 0
        || k_len == 0
        || specs
            .batch_dims
            .iter()
            .any(|&dim| stage.problem.space.extent(dim) == 0)
    {
        return Err(Decline::Unserved { why: ZERO_EXTENT });
    }

    let lhs_binding = find_binding(&stage.bindings, specs.lhs.id);
    let rhs_binding = find_binding(&stage.bindings, specs.rhs.id);
    let out_binding = find_binding(&stage.bindings, specs.out.id);
    let packings = build_packings(hw, &specs, lhs_binding, rhs_binding);
    let item = build_work_item(
        &specs,
        packings,
        m_len,
        n_len,
        k_len,
        MatmulRows::Tiled,
        contract.is_some(),
    );
    HypercubeStagedMatmulMicrokernel::admits(&item)?;

    let cube_mk_settings = to_microkernel_settings(&settings.cube)?;
    let hc_settings = HypercubeStagedMatmulMicrokernelSettings {
        cube: cube_mk_settings,
    };
    let fill = CubeStagedFill::on(hw);
    let landed = fill.engine == CopyEngine::Tma;
    let microkernel = HypercubeStagedMatmulMicrokernel::candidates(hw, &item, &hc_settings)
        .filter(|candidate| {
            !landed || item.blocks.is_some() || candidate.cube().decoded().is_none()
        })
        .find_map(|candidate| candidate.with_fill(fill.engine).summed(hw, &item))
        .ok_or(Decline::Unserved {
            why: HypercubeStagedMatmulMicrokernel::DECLINE,
        })?;

    let target_cubes = (workers as usize).saturating_mul(settings.split_count as usize);
    let work_space = build_work_space(&specs, m_len, n_len, k_len, &item, &stage.problem.space);
    let cube_space = build_cube_space_from_levels(
        &work_space,
        microkernel.cube().statement().tiling,
        settings.cube_order,
        &item,
        !specs.batch_dims.is_empty(),
        Some(target_cubes),
    );
    let contracted = microkernel.cube().contracted(&item);
    let buffers = build_buffers(&specs, lhs_binding, rhs_binding, out_binding);
    let neighbours = CubeStagedNeighbours {
        windows: CubeStagedWindowPlacement::BesideStages,
        routine_bytes: ARRIVAL_SLOT_BYTES,
    };
    let resolved = microkernel.resolve(hw, &contracted, packings, &cube_space, neighbours)?;
    if landed {
        check_tma_fill_guards(
            hw,
            &contracted,
            &buffers,
            &cube_space,
            resolved.microkernel.cube(),
            n_len,
            specs.rhs.roles,
        )?;
    }

    let levels = resolved
        .microkernel
        .cube()
        .launch_tiling()
        .cubes(&[item.dimensions.m, item.dimensions.n])
        .shared_by(target_cubes)
        .batches(&specs.batch_dims)
        .build();
    let partitioning = Partitioning::new(work_space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        },
    )?;

    let out_dims: Vec<_> = specs.batch_dims.iter().copied().chain([M, N]).collect();
    let slots_elems = partitioning
        .arrival_slots(&out_dims)
        .iter()
        .fold(1usize, |acc, &extent| acc.saturating_mul(extent));
    let partials_bytes = slots_elems.saturating_mul(specs.accum_elem.size().max(1));
    let workspace_bytes = total_workspace_bytes(&stage.scratch).saturating_add(partials_bytes);

    let out_width = compute_output_width(
        hw,
        specs.out.storage_elem,
        out_binding,
        resolved
            .microkernel
            .cube()
            .plane()
            .leaf_extent(MatmulDim::N),
        n_len,
    );
    let element_count = output_element_count(&stage.problem.space, &specs.batch_dims, m_len, n_len);
    let output_shape = SinkOutputShape {
        width_count: out_width,
        element_count,
        elem_size_bytes: specs.out.storage_elem.size().max(1),
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order: settings.cube_order,
    };
    if let Some(sink_contract) = contract {
        let validation = SinkValidationInput {
            contract: *sink_contract,
            output_shape: output_shape.clone(),
            base_shared_memory_bytes: grid.shared_memory,
            scope: Scope::Hypercube,
            supports_sink: true,
            has_uniform_control_flow: true,
            supports_region_handoff: false,
        };
        SinkValidator::new()
            .validate(hw, &validation)
            .map_err(SinkError::into_decline)?;
    }

    let mut estimate = KernelEstimate::from(&grid);
    resolved
        .microkernel
        .estimate(&item, &cube_space, grid.planes(), &mut estimate);

    let blueprint = CompositionBlueprint::for_hypercube_staged(
        partitioning,
        resolved.walk,
        resolved.storage,
        settings.cube.pipelining.stage_count() as u16,
        settings.cube.reduction_unroll_count,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes,
        estimate: Some(estimate),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ExecutionPlan;
    use crate::problem::{ElementaryProblem, ProblemComposition, ProblemNode};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Dimension, Space};
    use cubek_std::algebra::Semiring;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::K;
    use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn h100_with_mma() -> Hardware {
        devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    fn f16_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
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
                f16_operand(0, &[M, K]),
                f16_operand(1, &[K, N]),
                f16_operand(2, &[M, N]),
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
            .expect("valid stage")
            .stages()[0]
            .clone()
    }

    #[test]
    fn declines_without_cube_meeting_support() {
        let preparer = HypercubeLaunchPreparer::new();
        let settings = ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT);

        let mut isolated = h100_with_mma();
        devices::features(&mut isolated).device_memory_scope = false;
        let stage = matmul_stage(&isolated, 64, 64, 512);
        assert!(preparer.prepare_settings(&isolated, &stage).is_empty());
        assert_eq!(
            preparer.prepare(&isolated, &stage, &settings, None).err(),
            Some(HypercubeArrivalGate::CUBE_MEETING_UNSUPPORTED)
        );

        let no_sub = devices::wgpu_no_subgroups();
        let no_sub_stage = matmul_stage(&no_sub, 64, 64, 512);
        assert!(preparer.prepare_settings(&no_sub, &no_sub_stage).is_empty());
        assert_eq!(
            preparer
                .prepare(&no_sub, &no_sub_stage, &settings, None)
                .err(),
            Some(HypercubeArrivalGate::CUBE_MEETING_UNSUPPORTED)
        );
    }

    #[test]
    fn prepares_on_h100_and_enforces_sink_contract() {
        let hw = h100_with_mma();
        let stage = matmul_stage(&hw, 128, 128, 512);
        let preparer = HypercubeLaunchPreparer::new();
        let settings = ScopeSettings::Hypercube(HypercubeCompositionSettings::DEFAULT);

        assert!(!preparer.prepare_settings(&hw, &stage).is_empty());
        let prepared = preparer
            .prepare(&hw, &stage, &settings, None)
            .expect("h100 should prepare hypercube last-arrival");
        assert!(prepared.blueprint.hypercube_staged_at(0).is_some());
        assert_eq!(prepared.output_shape.element_count, 128 * 128);
        assert!(prepared.workspace_bytes > 0);

        let single_write = SinkContract {
            requires_uniform_control_flow: true,
            single_write_per_cell: true,
            requires_whole_planes: true,
            ..SinkContract::default()
        };
        assert!(
            preparer
                .prepare(&hw, &stage, &settings, Some(&single_write))
                .is_ok()
        );

        let tight_units = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        let err = preparer
            .prepare(&hw, &stage, &settings, Some(&tight_units))
            .expect_err("tight unit bound must decline");
        assert!(!err.is_broken());
    }
}
