//! Unit-scope launch preparer ([`UnitLaunchPreparer`]) backed by
//! [`UnitRegistersMatmulMicrokernel`].

use cubecl::tile::Partitioning;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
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
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};

use crate::blueprint::CompositionBlueprint;
use crate::compile::{Pattern, StagePlan};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::prepare::attention::{extract_attention, prepare_unit_attention};
use crate::prepare::contraction::{
    MAX_REDUCTION_UNROLL_COUNT, build_work_item, build_work_space, compute_output_width,
    extract_contraction, find_binding, is_packed, output_element_count, total_workspace_bytes,
};
use crate::prepare::preparer::{LaunchPreparer, PreparedStage};
use crate::prepare::reduce::{extract_reduce, prepare_unit_reduce};
use crate::settings::{ScopeSettings, UnitCompositionSettings};

const DEFAULT_BLOCKS_PER_PLANE: usize = 32;
const DEFAULT_UNIT_COUNTS: [u32; 3] = [128, 64, 256];

const UNSUPPORTED_SCOPE_SETTINGS: &str = "unit launch preparer accepts only unit scope settings";
const UNSUPPORTED_PATTERN: &str =
    "unit launch preparer currently serves contraction and reduction stages";
const UNSUPPORTED_UNROLL_COUNT: &str =
    "unit composition reduction_unroll_count must be between 1 and 16";
const ZERO_UNITS: &str = "unit composition requires at least one unit per cube";
const PACKED_UNSUPPORTED: &str =
    "unit launch preparer requires plain unquantized inputs with a single column role";

/// Prepares and estimates unit-scope contraction stages using [`UnitRegistersMatmulMicrokernel`].
///
/// Runs without requiring subgroup/plane-width guarantees or shared memory, serving both
/// tiled-row (`UnitRegisters`) and whole-row (`UnitWholeK`) reductions.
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
        let supported = match stage.problem.pattern {
            Pattern::Contraction => true,
            Pattern::AttentionDiamond => extract_attention(stage).is_ok_and(|s| {
                !matches!(
                    s.cache_kind,
                    cubek_microkernel::attention::AttentionCacheKind::Packed
                )
            }),
            Pattern::RowReduction | Pattern::RadixSelect => extract_reduce(stage).is_ok(),
            _ => false,
        };
        if !supported {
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
        match stage.problem.pattern {
            Pattern::Contraction => prepare_unit_contraction(hw, stage, &unit, effective_contract),
            Pattern::AttentionDiamond => {
                prepare_unit_attention(hw, stage, &unit, effective_contract)
            }
            Pattern::RowReduction | Pattern::RadixSelect => {
                prepare_unit_reduce(hw, stage, &unit, effective_contract)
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

fn prepare_unit_contraction(
    hw: &Hardware,
    stage: &StagePlan,
    settings: &UnitCompositionSettings,
    contract: Option<&SinkContract>,
) -> Result<PreparedStage, Decline> {
    if stage.problem.pattern != Pattern::Contraction {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_PATTERN,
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
    let use_whole_k = m_len > 0
        && m_len <= UnitRegistersMatmulMicrokernel::MAX_WHOLE_ROW_COUNT
        && hw.plane_size().is_err();
    let rows = match use_whole_k {
        true => MatmulRows::Whole(m_len),
        false => MatmulRows::Tiled,
    };
    let item = build_work_item(
        &specs,
        MatmulOperands::all(None),
        m_len,
        n_len,
        k_len,
        rows,
        contract.is_some(),
    );
    let mk_settings = UnitRegistersMatmulMicrokernelSettings::DEFAULT;
    let microkernel = UnitRegistersMatmulMicrokernel::best(hw, &item, &mk_settings)?;

    let dispatch_plane = hw.dispatch_plane_size().max(1);
    let plane_width = settings.units_per_cube_count.min(dispatch_plane).max(1);
    let planes = (settings.units_per_cube_count / plane_width).max(1) as usize;
    let columns = mk_settings.columns.get();
    let blocks_per_plane = match plane_width == 1 && n_len > 0 && n_len.is_multiple_of(columns) {
        true => divisor_at_most(n_len / columns, DEFAULT_BLOCKS_PER_PLANE).max(1),
        false => DEFAULT_BLOCKS_PER_PLANE,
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
    let work_space = build_work_space(&specs, m_len, n_len, k_len, &item, &stage.problem.space);
    let partitioning = Partitioning::new(work_space, levels);
    let grid = Grid::new(
        hw,
        &partitioning,
        CubeResources {
            plane_width,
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
            scope: Scope::Unit,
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

    let blueprint = match use_whole_k {
        true => CompositionBlueprint::for_unit_whole_k(
            partitioning,
            microkernel,
            settings.reduction_unroll_count,
        ),
        false => CompositionBlueprint::for_unit_registers(
            partitioning,
            microkernel,
            settings.reduction_unroll_count,
        ),
    };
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
    use cubek_std::matmul_dimensions::K;
    use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn f32_operand(id: u16, dims: &[Dimension]) -> OperandSpec {
        OperandSpec {
            id: TensorId::new(id),
            scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
            storage_elem: F32,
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
                f32_operand(0, &[M, K]),
                f32_operand(1, &[K, N]),
                f32_operand(2, &[M, N]),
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
    fn prepares_on_featureless_hardware_and_selects_whole_k_for_few_rows() {
        let hw = devices::wgpu_no_subgroups();
        let preparer = UnitLaunchPreparer::new();
        let settings = ScopeSettings::Unit(UnitCompositionSettings::DEFAULT);

        let tiled_stage = matmul_stage(&hw, 64, 64, 64);
        let tiled = preparer
            .prepare(&hw, &tiled_stage, &settings, None)
            .expect("unit floor prepares without subgroups");
        assert!(tiled.blueprint.unit_registers_at(0).is_some());
        assert_eq!(tiled.output_shape.element_count, 64 * 64);

        let whole_stage = matmul_stage(&hw, 2, 64, 64);
        let whole = preparer
            .prepare(&hw, &whole_stage, &settings, None)
            .expect("unit whole-k prepares for few rows without committed plane size");
        assert!(whole.blueprint.unit_whole_k_at(0).is_some());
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
