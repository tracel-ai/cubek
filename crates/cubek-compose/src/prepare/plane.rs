//! Plane-scope launch preparer ([`PlaneLaunchPreparer`]) backed by
//! [`PlaneShuffleMatmulMicrokernel`].

use cubecl::tile::launch::Decline;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Levels, Partitioning, StageStorage};
use cubek_microkernel::matmul::plane::{
    PlaneShuffleMatmulMicrokernel, PlaneShuffleMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperands, MatmulRows};
use cubek_microkernel::rms_norm::plane::{
    PlaneRmsNormMicrokernel, PlaneRmsNormMicrokernelSettings,
};
use cubek_microkernel::rms_norm::{D, R, RmsNormWorkItem};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::N;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{ContractMicrokernel, MicrokernelNode, RowNormMicrokernel, StagePlan};
use crate::prepare::contraction::{ContractionSpecs, MAX_REDUCTION_UNROLL_COUNT};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::prepare::row_ops::{RmsNormSpecs, RowOpLaunch, RowOpPreparer};
use crate::settings::{PlaneCompositionSettings, ScopeSettings};

const DEFAULT_PLANE_COUNTS: [u32; 3] = [4, 1, 8];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "plane launch preparer accepts only plane scope settings";
const UNSUPPORTED_STAGE: &str =
    "plane launch preparer currently serves contraction, reduction, and RMS normalization stages";
const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane RMS normalization requires a plain output store; encoded stores require cube scope";
const UNSUPPORTED_UNROLL_COUNT: &str =
    "plane composition reduction_unroll_count must be between 1 and 16";
const ZERO_PLANES: &str = "plane composition requires at least one plane per cube";
const PACKED_UNSUPPORTED: &str =
    "plane launch preparer requires plain unquantized inputs with a single column role";

/// Prepares and estimates plane-scope contraction, reduction, and RMS normalization stages.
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
        let problem = &stage.problem;
        if problem.has_dual_contraction() {
            return Vec::new();
        }
        if problem.has_contraction() {
            if hw.plane_size().is_err() {
                return Vec::new();
            }
            let Ok(specs) = ContractionSpecs::extract(stage) else {
                return Vec::new();
            };
            let m_len = stage.problem.space().extent(specs.m_dim);
            if m_len == 0 || m_len > PlaneShuffleMatmulMicrokernel::MAX_ROWS {
                return Vec::new();
            }
            return plane_settings_for(hw, &DEFAULT_PLANE_COUNTS);
        }
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            if hw.plane_size().is_err() || ReduceSpecs::extract(stage).is_err() {
                return Vec::new();
            }
            plane_settings_for(hw, &DEFAULT_PLANE_COUNTS)
        } else if problem.has_reduction() {
            if hw.plane_dim().is_err()
                || !RmsNormSpecs::extract(stage).is_ok_and(|s| s.store == RowStore::Plain)
            {
                return Vec::new();
            }
            plane_settings_for(hw, &[4, 1, 2, 8])
        } else {
            Vec::new()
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
        let problem = &stage.problem;
        if problem.has_dual_contraction() {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_STAGE,
            });
        }
        if problem.has_contraction() {
            return prepare_plane_contraction(hw, stage, &plane, effective_contract);
        }
        if problem.has_selection() || (problem.has_reduction() && ReduceSpecs::is_standalone(stage))
        {
            return ReducePreparer::prepare_plane(hw, stage, &plane, effective_contract);
        }
        if problem.has_reduction() {
            return prepare_plane_rms_norm(hw, stage, &plane, effective_contract);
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

fn plane_settings_for(hw: &Hardware, counts: &[u32]) -> Vec<ScopeSettings> {
    let max_planes = hw.full_cube_planes().max(1) as u32;
    counts
        .iter()
        .copied()
        .filter(|&count| count <= max_planes)
        .map(|planes_per_cube_count| {
            ScopeSettings::Plane(PlaneCompositionSettings {
                planes_per_cube_count,
                reduction_unroll_count: 1,
            })
        })
        .collect()
}

fn prepare_plane_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if !stage.problem.has_contraction() || stage.problem.has_dual_contraction() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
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

    let extractor = StageExtractor::new(stage);
    let specs = ContractionSpecs::extract(stage)?;
    if ContractionSpecs::is_packed(specs.lhs_binding)
        || ContractionSpecs::is_packed(specs.rhs_binding)
        || specs.rhs.roles != ColumnRoles::Single
    {
        return Err(Decline::Unserved {
            why: PACKED_UNSUPPORTED,
        });
    }
    let out_binding = Some(specs.out_binding);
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
    let work_space = specs.build_work_space(m_len, n_len, k_len, &item, stage.problem.space());
    let partitioning = Partitioning::new(work_space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width: microkernel.plane_width() as u32,
            shared_memory: 0,
        },
    )?;

    let out_width = ContractionSpecs::compute_output_width(
        hw,
        specs.out_binding.storage_elem,
        out_binding,
        partitioning.leaf().extent(N).max(1),
        n_len,
    );
    let element_count = specs.output_element_count(stage.problem.space(), m_len, n_len);
    let output_shape = StageSinkCheck::row_major(
        Scope::Plane,
        out_width,
        element_count,
        specs.out_binding.storage_elem.size().max(1),
        true,
    )
    .validate(hw, &grid, contract)?;

    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);

    let blueprint = CompositionBlueprint::single_with(
        Scope::Plane,
        partitioning,
        MicrokernelNode::Contract(ContractMicrokernel::PlaneShuffle(microkernel)),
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

fn prepare_plane_rms_norm(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &PlaneCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if settings.planes_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_PLANES });
    }
    let specs = RmsNormSpecs::extract(stage)?;
    if specs.store != RowStore::Plain {
        return Err(Decline::Unserved {
            why: ENCODED_STORE_NEEDS_CUBE,
        });
    }
    let item = specs.widest_width(hw, stage);
    let microkernel = PlaneRmsNormMicrokernel::best(hw, &item, &PlaneRmsNormMicrokernelSettings)?;
    let planes = settings.planes_per_cube_count as usize;
    let levels = Levels::leaf(&[(R, 1), (D, specs.dim_count)])
        .launch_planes(
            &[R, cubek_microkernel::rms_norm::B],
            PlaneOrder::new(&[(R, planes)], CubeOrder::RowMajor),
        )
        .build();
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RmsNormWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Plane).extent(R) * planes;
    let staging = specs.cube_staging(rows, specs.dim_count);
    RowOpPreparer::finalize(
        hw,
        stage,
        contract,
        RowOpLaunch {
            scope: Scope::Plane,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lanes() as u32,
                shared_memory: 0,
            },
            lane_count: width,
            element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            include_batch: true,
            store: RowStore::Plain,
        },
        MicrokernelNode::RowNorm(RowNormMicrokernel::PlaneRmsNorm(microkernel)),
        |grid, estimate| {
            estimate.staging = Some(staging);
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ExecutionPlan;
    use crate::planning::{ProblemCompositionParts, ProblemNode};
    use crate::problem::{ElementaryProblem, ProblemComposition};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Semiring, Space};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn f16_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            dims: dims.to_vec(),
            projection: ProjectionKind::Direct,
            roles: ColumnRoles::Single,
            is_scalar: false,
        }
    }

    fn matmul_stage(hw: &Hardware, m: usize, n: usize, k: usize) -> StagePlan {
        let comp = ProblemComposition::from_parts(ProblemCompositionParts {
            space: Space::new(&[(M, m), (N, n), (K, k)]),
            operands: vec![
                f16_operand(0, &[M, K]),
                f16_operand(1, &[N, K]),
                f16_operand(2, &[M, N]),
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
        let bindings = [
            OperandBindingSpec::plain(TensorId::new(0), F16),
            OperandBindingSpec::plain(TensorId::new(1), F16),
            OperandBindingSpec::plain(TensorId::new(2), F16),
        ];
        ExecutionPlan::plan(hw, comp, &bindings)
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
        assert!(matches!(
            prepared.blueprint.node_at(0),
            Some(MicrokernelNode::Contract(
                ContractMicrokernel::PlaneShuffle(_)
            ))
        ));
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
