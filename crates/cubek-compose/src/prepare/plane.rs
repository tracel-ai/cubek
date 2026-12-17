//! Plane-scope launch preparer ([`PlaneLaunchPreparer`]) backed by
//! [`PlaneShuffleMatmulMicrokernel`].

use cubecl::tile::Levels;
use cubecl::tile::Partitioning;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperands, MatmulRows};
use cubek_microkernel::rms_norm::plane::{
    PlaneRmsNormMicrokernel, PlaneRmsNormMicrokernelSettings,
};
use cubek_microkernel::rms_norm::{D, R};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::N;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::compile::{Pattern, StagePlan};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::prepare::contraction::{
    MAX_REDUCTION_UNROLL_COUNT, build_work_item, build_work_space, compute_output_width,
    extract_contraction, find_binding, is_packed, output_element_count, total_workspace_bytes,
};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{extract_reduce, is_standalone_reduce, prepare_plane_reduce};
use crate::prepare::row_ops::{
    extract_rms_norm, rms_norm_widest_width, rms_norm_work_space, validate_row_sink,
    with_dynamic_row_dims,
};
use crate::settings::{PlaneCompositionSettings, ScopeSettings};

const DEFAULT_PLANE_COUNTS: [u32; 3] = [4, 1, 8];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "plane launch preparer accepts only plane scope settings";
const UNSUPPORTED_PATTERN: &str =
    "plane launch preparer currently serves contraction and RMS normalization stages";
const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane RMS normalization requires a plain output store; encoded stores require cube scope";
const UNSUPPORTED_UNROLL_COUNT: &str =
    "plane composition reduction_unroll_count must be between 1 and 16";
const ZERO_PLANES: &str = "plane composition requires at least one plane per cube";
const PACKED_UNSUPPORTED: &str =
    "plane launch preparer requires plain unquantized inputs with a single column role";

/// Prepares and estimates plane-scope whole-row contraction stages using
/// [`PlaneShuffleMatmulMicrokernel`].
#[derive(Debug, Default, Clone, Copy)]
pub struct PlaneLaunchPreparer {}

impl PlaneLaunchPreparer {
    /// Creates a plane-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

impl LaunchPreparer for PlaneLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        match stage.problem.pattern {
            Pattern::Contraction => {
                if hw.plane_size().is_err() {
                    return Vec::new();
                }
                let Ok(specs) = extract_contraction(stage) else {
                    return Vec::new();
                };
                let m_len = stage.problem.space.extent(specs.m_dim);
                if m_len == 0 || m_len > PlaneShuffleMatmulMicrokernel::MAX_ROWS {
                    return Vec::new();
                }
                let max_planes = hw.full_cube_planes().max(1) as u32;
                DEFAULT_PLANE_COUNTS
                    .into_iter()
                    .filter(|&count| count <= max_planes)
                    .map(|planes_per_cube_count| {
                        ScopeSettings::Plane(PlaneCompositionSettings {
                            planes_per_cube_count,
                            reduction_unroll_count: 1,
                        })
                    })
                    .collect()
            }
            Pattern::RowReduction => {
                if is_standalone_reduce(stage) {
                    if hw.plane_size().is_err() || extract_reduce(stage).is_err() {
                        return Vec::new();
                    }
                    let max_planes = hw.full_cube_planes().max(1) as u32;
                    return [4u32, 1, 8]
                        .into_iter()
                        .filter(|&count| count <= max_planes)
                        .map(|planes_per_cube_count| {
                            ScopeSettings::Plane(PlaneCompositionSettings {
                                planes_per_cube_count,
                                reduction_unroll_count: 1,
                            })
                        })
                        .collect();
                }
                if hw.plane_dim().is_err() {
                    return Vec::new();
                }
                let Ok(specs) = extract_rms_norm(stage) else {
                    return Vec::new();
                };
                if specs.store != RowStore::Plain {
                    return Vec::new();
                }
                let max_planes = hw.full_cube_planes().max(1) as u32;
                [4u32, 1, 2, 8]
                    .into_iter()
                    .filter(|&count| count <= max_planes)
                    .map(|planes_per_cube_count| {
                        ScopeSettings::Plane(PlaneCompositionSettings {
                            planes_per_cube_count,
                            reduction_unroll_count: 1,
                        })
                    })
                    .collect()
            }
            Pattern::RadixSelect => {
                if hw.plane_size().is_err() || extract_reduce(stage).is_err() {
                    return Vec::new();
                }
                let max_planes = hw.full_cube_planes().max(1) as u32;
                [4u32, 1, 8]
                    .into_iter()
                    .filter(|&count| count <= max_planes)
                    .map(|planes_per_cube_count| {
                        ScopeSettings::Plane(PlaneCompositionSettings {
                            planes_per_cube_count,
                            reduction_unroll_count: 1,
                        })
                    })
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    fn prepare(
        &self,
        hw: &Hardware,
        stage: &StagePlan,
        settings: &ScopeSettings,
        contract: Option<&SinkContract>,
    ) -> Result<PreparedStage, Decline> {
        let ScopeSettings::Plane(plane) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        match stage.problem.pattern {
            Pattern::Contraction => {
                prepare_plane_contraction(hw, stage, &plane, effective_contract)
            }
            Pattern::RowReduction => match is_standalone_reduce(stage) {
                true => prepare_plane_reduce(hw, stage, &plane, effective_contract),
                false => prepare_plane_rms_norm(hw, stage, &plane, effective_contract),
            },
            Pattern::RadixSelect => prepare_plane_reduce(hw, stage, &plane, effective_contract),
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

fn prepare_plane_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if stage.problem.pattern != Pattern::Contraction {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_PATTERN,
        });
    }
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    if settings.reduction_unroll_count == 0
        || settings.reduction_unroll_count > MAX_REDUCTION_UNROLL_COUNT
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNROLL_COUNT,
        });
    }
    hw.plane_size()?;

    let specs = extract_contraction(stage)?;
    if is_packed(specs.lhs) || is_packed(specs.rhs) || specs.rhs.roles != ColumnRoles::Single {
        return Err(Decline::Unserved {
            why: PACKED_UNSUPPORTED,
        });
    }
    let out_binding = find_binding(&stage.bindings, specs.out.id);
    let (m_len, n_len, k_len) = (
        stage.problem.space.extent(specs.m_dim),
        stage.problem.space.extent(specs.n_dim),
        stage.problem.space.extent(specs.k_dim),
    );
    let item = build_work_item(
        &specs,
        MatmulOperands::all(None),
        m_len,
        n_len,
        k_len,
        MatmulRows::Whole(m_len),
        contract.is_some(),
    );
    let microkernel = PlaneShuffleMatmulMicrokernel::best(
        hw,
        &item,
        &PlaneShuffleMatmulMicrokernelSettings::DEFAULT,
    )?;

    let runs = n_len
        .div_ceil((microkernel.columns() * microkernel.groups_along_n()).max(1))
        .max(1);
    let planes = divisor_at_most(runs, settings.planes_per_cube_count as usize).max(1);
    let mut distributed = Vec::with_capacity(specs.batch_dims.len() + 1);
    distributed.push(N);
    distributed.extend_from_slice(&specs.batch_dims);

    let levels = microkernel
        .statement()
        .tiling
        .launch_planes(
            &distributed,
            PlaneOrder::new(&[(N, planes)], CubeOrder::RowMajor),
        )
        .build();
    let work_space = build_work_space(&specs, m_len, n_len, k_len, &item, &stage.problem.space);
    let partitioning = Partitioning::new(work_space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        },
    )?;

    let out_width = compute_output_width(
        hw,
        specs.out.storage_elem,
        out_binding,
        partitioning.leaf().extent(N).max(1),
        n_len,
    );
    let element_count = output_element_count(&stage.problem.space, &specs.batch_dims, m_len, n_len);
    let output_shape = SinkOutputShape {
        width_count: out_width,
        element_count,
        elem_size_bytes: specs.out.storage_elem.size().max(1),
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order: CubeOrder::RowMajor,
    };
    if let Some(sink_contract) = contract {
        let validation = SinkValidationInput {
            contract: *sink_contract,
            output_shape: output_shape.clone(),
            base_shared_memory_bytes: grid.shared_memory,
            scope: Scope::Plane,
            supports_sink: true,
            has_uniform_control_flow: true,
            supports_region_handoff: false,
        };
        SinkValidator::new()
            .validate(hw, &validation)
            .map_err(SinkError::into_decline)?;
    }

    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);

    let blueprint = CompositionBlueprint::for_plane_shuffle(
        partitioning,
        microkernel,
        settings.reduction_unroll_count,
    );
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

fn prepare_plane_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    let specs = extract_rms_norm(stage)?;
    if specs.store != RowStore::Plain {
        return Err(Decline::Unserved {
            why: ENCODED_STORE_NEEDS_CUBE,
        });
    }
    let item = rms_norm_widest_width(hw, &specs, stage);
    let microkernel = PlaneRmsNormMicrokernel::best(hw, &item, &PlaneRmsNormMicrokernelSettings)?;
    let space = rms_norm_work_space(&specs);
    let levels = Levels::leaf(&[(R, 1), (D, specs.dim_count)])
        .launch_planes(
            &[R, cubek_microkernel::rms_norm::B],
            PlaneOrder::new(
                &[(R, settings.planes_per_cube_count as usize)],
                CubeOrder::RowMajor,
            ),
        )
        .build();
    let partitioning = Partitioning::new(space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.lanes() as u32,
            shared_memory: 0,
        },
    )?;
    let element_count = specs
        .batch_count
        .saturating_mul(specs.row_count)
        .saturating_mul(specs.dim_count);
    let output_shape = validate_row_sink(
        hw,
        &grid,
        Scope::Plane,
        item.lane_count,
        element_count,
        specs.out_elem_size_bytes,
        true,
        contract,
    )?;
    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);
    let kernel_partitioning = with_dynamic_row_dims(&partitioning, true, RowStore::Plain);
    let blueprint = CompositionBlueprint::for_plane_rms_norm(kernel_partitioning, microkernel);
    Ok(PreparedStage {
        blueprint,
        grid,
        output_shape,
        workspace_bytes: total_workspace_bytes(&stage.scratch),
        estimate: Some(estimate),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ExecutionPlan;
    use crate::problem::{ElementaryProblem, ProblemComposition, ProblemNode};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
    use cubecl::tile::{Dimension, Space};
    use cubek_std::algebra::Semiring;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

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
                f16_operand(1, &[N, K]),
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
    fn declines_without_committed_plane_size() {
        let preparer = PlaneLaunchPreparer::new();
        let settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            let stage = matmul_stage(&hw, 1, 2048, 2048);
            assert!(preparer.prepare_settings(&hw, &stage).is_empty());
            let err = preparer
                .prepare(&hw, &stage, &settings, None)
                .expect_err("uncommitted plane width must decline");
            assert!(!err.is_broken());
        }
    }

    #[test]
    fn prepares_few_row_contraction_on_committed_device_and_checks_sink_contract() {
        let hw = devices::strix_halo();
        let stage = matmul_stage(&hw, 1, 2048, 2048);
        let preparer = PlaneLaunchPreparer::new();
        let settings = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);

        assert!(!preparer.prepare_settings(&hw, &stage).is_empty());
        let prepared = preparer
            .prepare(&hw, &stage, &settings, None)
            .expect("plane shuffle prepares on strix_halo");
        assert!(prepared.blueprint.plane_shuffle_at(0).is_some());
        assert_eq!(prepared.output_shape.element_count, 2048);

        let tight_units = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        let err = preparer
            .prepare(&hw, &stage, &settings, Some(&tight_units))
            .expect_err("tight unit bound must decline");
        assert!(!err.is_broken());

        let too_many_rows =
            matmul_stage(&hw, PlaneShuffleMatmulMicrokernel::MAX_ROWS + 1, 256, 256);
        assert!(preparer.prepare_settings(&hw, &too_many_rows).is_empty());
    }
}
