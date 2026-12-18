//! Unit-scope launch preparer ([`UnitLaunchPreparer`]) backed by
//! [`UnitRegistersMatmulMicrokernel`].

use cubecl::tile::launch::Decline;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Partitioning, StageStorage};
use cubek_microkernel::matmul::unit::{
    UnitRegistersMatmulMicrokernel, UnitRegistersMatmulMicrokernelSettings,
};
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperands, MatmulRows};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::selector::divisor_at_most;
use cubek_std::sink::SinkContract;

use crate::blueprint::CompositionBlueprint;
use crate::planning::{ContractMicrokernel, MicrokernelNode, StagePlan};
use crate::prepare::attention::{AttentionPreparer, AttentionSpecs};
use crate::prepare::contraction::{ContractionSpecs, MAX_REDUCTION_UNROLL_COUNT};
use crate::prepare::extract::{StageExtractor, StageSinkCheck};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{ReducePreparer, ReduceSpecs};
use crate::settings::{ScopeSettings, UnitCompositionSettings};

const DEFAULT_BLOCKS_PER_PLANE_COUNT: usize = 32;
const DEFAULT_UNIT_COUNTS: [u32; 3] = [128, 64, 256];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "unit launch preparer accepts only unit scope settings";
const UNSUPPORTED_STAGE: &str =
    "unit launch preparer currently serves contraction, reduction, and zero-fill stages";
const UNSUPPORTED_UNROLL_COUNT: &str =
    "unit composition reduction_unroll_count must be between 1 and 16";
const ZERO_UNITS: &str = "unit composition requires at least one unit per cube";
const PACKED_UNSUPPORTED: &str =
    "unit launch preparer requires plain unquantized inputs with a single column role";

/// Prepares and estimates unit-scope contraction, reduction, and zero-fill stages.
///
/// Runs without requiring subgroup/plane-width guarantees or shared memory.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnitLaunchPreparer {}

impl UnitLaunchPreparer {
    /// Creates a unit-scope launch preparer.
    pub const fn new() -> Self {
        Self {}
    }
}

impl LaunchPreparer for UnitLaunchPreparer {
    fn prepare_settings(&self, hw: &Hardware, stage: &StagePlan) -> Vec<ScopeSettings> {
        if !unit_stage_supported(stage) {
            return Vec::new();
        }
        let max_units = hw.properties.hardware.max_units_per_cube.max(1);
        let mut listed: Vec<ScopeSettings> = DEFAULT_UNIT_COUNTS
            .into_iter()
            .filter(|&count| count <= max_units)
            .map(|units_per_cube_count| {
                ScopeSettings::Unit(UnitCompositionSettings {
                    units_per_cube_count,
                    reduction_unroll_count: 1,
                })
            })
            .collect();
        if listed.is_empty() {
            listed.push(ScopeSettings::Unit(UnitCompositionSettings {
                units_per_cube_count: max_units,
                reduction_unroll_count: 1,
            }));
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
        let ScopeSettings::Unit(unit) = *settings else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_SCOPE_SETTINGS,
            });
        };
        let effective_contract = contract.or(stage.sink_contract.as_ref());
        let problem = &stage.problem;
        if problem.has_dual_contraction() {
            return AttentionPreparer::prepare_unit(hw, stage, &unit, effective_contract);
        }
        if problem.has_contraction() {
            return prepare_unit_contraction(hw, stage, &unit, effective_contract);
        }
        if problem.has_reduction() || problem.has_selection() {
            return ReducePreparer::prepare_unit(hw, stage, &unit, effective_contract);
        }
        if problem.is_pointwise() && ReduceSpecs::is_zero(stage) {
            return ReducePreparer::prepare_unit_zero(hw, stage, &unit, effective_contract);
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

fn unit_stage_supported(stage: &StagePlan) -> bool {
    let problem = &stage.problem;
    if problem.has_dual_contraction() {
        return AttentionSpecs::extract(stage).is_ok_and(|specs| {
            !matches!(
                specs.cache_kind,
                cubek_microkernel::attention::AttentionCacheKind::Packed
            )
        });
    }
    if problem.has_contraction() {
        return true;
    }
    if problem.has_reduction() || problem.has_selection() {
        return ReduceSpecs::extract(stage).is_ok();
    }
    if problem.is_pointwise() {
        return ReduceSpecs::is_zero(stage);
    }
    false
}

fn prepare_unit_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if !stage.problem.has_contraction() || stage.problem.has_dual_contraction() {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_STAGE,
        });
    }
    if settings.units_per_cube_count == 0 {
        return Err(Decline::Unserved { why: ZERO_UNITS });
    }
    if settings.reduction_unroll_count == 0
        || settings.reduction_unroll_count > MAX_REDUCTION_UNROLL_COUNT
    {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_UNROLL_COUNT,
        });
    }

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
    let use_whole_k = m_len > 0
        && m_len <= UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROW_COUNT
        && hw.plane_size().is_err();
    let rows = match use_whole_k {
        true => MatmulRows::Whole(m_len),
        false => MatmulRows::Tiled,
    };
    let item = specs.build_work_item(
        MatmulOperands::all(None),
        m_len,
        n_len,
        k_len,
        rows,
        contract.is_some(),
    );
    let mk_settings = UnitRegistersMatmulMicrokernelSettings::DEFAULT;
    let microkernel = UnitRegistersMatmulMicrokernel::best(hw, &item, &mk_settings)?;

    let (plane_width, unit_cube) = StageExtractor::unit_cube(hw, settings.units_per_cube_count);
    let planes = unit_cube.plane_count;
    let columns = mk_settings.columns.get();
    let blocks_per_plane = match plane_width == 1 && n_len > 0 && n_len.is_multiple_of(columns) {
        true => divisor_at_most(n_len / columns, DEFAULT_BLOCKS_PER_PLANE_COUNT).max(1),
        false => DEFAULT_BLOCKS_PER_PLANE_COUNT,
    };
    let plane_order = match use_whole_k {
        true => PlaneOrder::new(&[(N, planes)], CubeOrder::RowMajor),
        false => PlaneOrder::new(&[(M, planes)], CubeOrder::RowMajor),
    };
    let mut distributed = Vec::with_capacity(specs.batch_dims.len() + 2);
    if !use_whole_k {
        distributed.push(M);
    }
    distributed.push(N);
    distributed.extend_from_slice(&specs.batch_dims);

    let levels = microkernel
        .statement()
        .tiling
        .units_distributed(N, blocks_per_plane)
        .launch_planes(&distributed, plane_order)
        .build();
    let work_space = specs.build_work_space(m_len, n_len, k_len, &item, stage.problem.space());
    let partitioning = Partitioning::new(work_space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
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
        Scope::Unit,
        out_width,
        element_count,
        specs.out_binding.storage_elem.size().max(1),
        true,
    )
    .validate(hw, &grid, contract)?;

    let mut estimate = KernelEstimate::from(&grid);
    microkernel.estimate(&item, &(), grid.planes(), &mut estimate);

    let contract = match use_whole_k {
        true => ContractMicrokernel::UnitWholeK(microkernel),
        false => ContractMicrokernel::UnitRegisters(microkernel),
    };
    let blueprint = CompositionBlueprint::single_with(
        Scope::Unit,
        partitioning,
        MicrokernelNode::Contract(contract),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ExecutionPlan;
    use crate::planning::{ProblemCompositionParts, ProblemNode};
    use crate::problem::{ElementaryProblem, ProblemComposition};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::{Dimension, Semiring, Space};
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::K;
    use cubek_std::operand::{NodeId, OperandBindingSpec, OperandSpec, ProjectionKind, TensorId};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn f32_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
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
                f32_operand(0, &[M, K]),
                f32_operand(1, &[K, N]),
                f32_operand(2, &[M, N]),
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
            OperandBindingSpec::plain(TensorId::new(0), F32),
            OperandBindingSpec::plain(TensorId::new(1), F32),
            OperandBindingSpec::plain(TensorId::new(2), F32),
        ];
        ExecutionPlan::plan(hw, comp, &bindings)
            .expect("valid stage")
            .stages()[0]
            .clone()
    }

    #[test]
    fn prepares_on_featureless_hardware_and_selects_whole_k_for_few_rows() {
        let hw = devices::wgpu_no_subgroups();
        let preparer = UnitLaunchPreparer::new();
        let settings = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);

        let tiled_stage = matmul_stage(&hw, 64, 64, 64);
        let tiled = preparer
            .prepare(&hw, &tiled_stage, &settings, None)
            .expect("unit floor prepares without subgroups");
        assert!(matches!(
            tiled.blueprint.node_at(0),
            Some(MicrokernelNode::Contract(
                ContractMicrokernel::UnitRegisters(_)
            ))
        ));
        assert_eq!(tiled.output_shape.element_count, 64 * 64);

        let whole_stage = matmul_stage(&hw, 2, 64, 64);
        let whole = preparer
            .prepare(&hw, &whole_stage, &settings, None)
            .expect("unit whole-k prepares for few rows without committed plane size");
        assert!(matches!(
            whole.blueprint.node_at(0),
            Some(MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(
                _
            )))
        ));
    }

    #[test]
    fn declines_invalid_settings_and_unsatisfied_sink_contract() {
        let hw = devices::wgpu_no_subgroups();
        let stage = matmul_stage(&hw, 32, 32, 32);
        let preparer = UnitLaunchPreparer::new();

        let zero_units = ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: 0,
            reduction_unroll_count: 1,
        });
        assert_eq!(
            preparer.prepare(&hw, &stage, &zero_units, None).err(),
            Some(Decline::Unserved { why: ZERO_UNITS })
        );

        let bad_unroll = ScopeSettings::Unit(UnitCompositionSettings {
            units_per_cube_count: 64,
            reduction_unroll_count: 0,
        });
        assert_eq!(
            preparer.prepare(&hw, &stage, &bad_unroll, None).err(),
            Some(Decline::Unserved {
                why: UNSUPPORTED_UNROLL_COUNT
            })
        );

        let whole_planes = SinkContract {
            requires_whole_planes: true,
            ..SinkContract::default()
        };
        let err = preparer
            .prepare(
                &hw,
                &stage,
                &ScopeSettings::Unit(UnitCompositionSettings::DEFAULT),
                Some(&whole_planes),
            )
            .expect_err("requires_whole_planes must decline without subgroups");
        assert!(!err.is_broken());
    }
}
