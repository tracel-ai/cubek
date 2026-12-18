//! Non-generic prepared sink launch ([`MatmulSink`]) for fused destination consumers.

use crate::kernels::{
    CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineSettings, CubeStagedFillerMatmulRoutine,
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineWalk, CubeStagedTmaBinding,
    CubeStagedTmaStoredMatmulRoutine, CubeStagedWgmmaMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, HypercubeLastArrivalMatmulRoutineSettings, MatmulRoutine,
    MatmulRoutineSettings, MatmulSinkOutput, MatmulTensors, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineSettings, UnitRegistersMatmulRoutine, UnitWholeKMatmulRoutine,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubecl::tile::space::ComputeScope;
use cubek_compose::{
    CompositionBlueprint, ContractMicrokernel, ExecutionPlan, HypercubeExchange,
    KernelOperandsLaunch, MicrokernelNode, PreparedSink, SinkBinding,
};
use cubek_microkernel::matmul::MatmulBlocks;
use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkOutputShape};

const WGMMA_PLANE_GROUP_COUNT: core::num::NonZeroU32 = core::num::NonZeroU32::new(4).unwrap();

/// Non-generic prepared matmul ready to write into a caller-supplied [`DestinationLaunch`] sink.
pub struct MatmulSink {
    inner: PreparedSink,
}

impl MatmulSink {
    /// Prepares `settings` on `hw` for a caller-bound sink over `tensors`.
    pub(crate) fn prepare(
        hw: &Hardware,
        tensors: MatmulTensors<MatmulSinkOutput>,
        settings: MatmulRoutineSettings,
    ) -> Result<Self, Decline> {
        let rows_kind = crate::kernels::prepared::MatmulSettingLauncher::rows_kind(settings);
        let tensors = tensors.into_rows_kind(rows_kind)?;
        let inner = match settings {
            MatmulRoutineSettings::UnitRegisters(s) => {
                prepare_composed_unit_sink::<UnitRegistersMatmulRoutine>(hw, tensors, &s, false)?
            }
            MatmulRoutineSettings::UnitWholeK(s) => {
                prepare_composed_unit_sink::<UnitWholeKMatmulRoutine>(hw, tensors, &s, true)?
            }
            MatmulRoutineSettings::PlaneShuffle(s) => prepare_composed_plane_sink(hw, tensors, &s)?,
            MatmulRoutineSettings::CubeShuffle(s) => {
                prepare_composed_cube_shuffle_sink(hw, tensors, &s)?
            }
            MatmulRoutineSettings::CubeStaged(s) => {
                prepare_composed_cube_sink::<CubeStagedMatmulRoutine>(hw, tensors, &s)?
            }
            MatmulRoutineSettings::CubeStagedFiller(s) => {
                prepare_composed_cube_sink::<CubeStagedFillerMatmulRoutine>(hw, tensors, &s)?
            }
            MatmulRoutineSettings::CubeStagedTmaStored(s) => {
                prepare_composed_cube_sink::<CubeStagedTmaStoredMatmulRoutine>(hw, tensors, &s)?
            }
            MatmulRoutineSettings::CubeStagedWgmma(s) => {
                prepare_composed_cube_sink::<CubeStagedWgmmaMatmulRoutine>(hw, tensors, &s)?
            }
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                prepare_composed_hypercube_sink(hw, tensors, &s)?
            }
        };
        Ok(Self { inner })
    }
}

impl SinkLaunch for MatmulSink {
    fn width(&self) -> usize {
        self.inner.width()
    }

    fn elements(&self) -> usize {
        self.inner.elements()
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        self.inner.launch::<O>(sink);
    }
}

fn sink_output_shape(
    tensors: &MatmulTensors<MatmulSinkOutput>,
    width_count: usize,
    grid: &Grid,
    cube_order: cubecl::tile::space::CubeOrder,
) -> SinkOutputShape {
    SinkOutputShape {
        width_count,
        element_count: tensors.out().shape().iter().product(),
        elem_size_bytes: tensors.problem().elements.out.size().max(1),
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order,
    }
}

fn default_sink_contract(requires_whole_planes: bool) -> SinkContract {
    SinkContract {
        requires_uniform_control_flow: true,
        single_write_per_cell: true,
        allow_plane_group_region: true,
        requires_whole_planes,
        ..SinkContract::default()
    }
}

fn prepare_composed_unit_sink<R>(
    hw: &Hardware,
    tensors: MatmulTensors<MatmulSinkOutput>,
    settings: &R::Settings,
    whole_k: bool,
) -> Result<PreparedSink, Decline>
where
    R: MatmulRoutine<UnitRegistersMatmulMicrokernel, (), Extras = ()>,
{
    let problem = tensors.problem();
    let _plan = ExecutionPlan::compile(hw, problem.to_composition(), &[])?;
    let (bp, grid) = R::prepare(hw, &problem, settings)?;
    let binding = tensors.bind(&bp, &grid)?;
    let elements = tensors.work_item().kernel_elements();
    let output_shape =
        sink_output_shape(&tensors, bp.widths.out, &grid, bp.partitioning.cube_order());
    let partitioning = bp.partitioning.kernel();
    let composed = match whole_k {
        true => CompositionBlueprint::single(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Contract(ContractMicrokernel::UnitWholeK(bp.microkernel)),
        ),
        false => CompositionBlueprint::single(
            Scope::Unit,
            partitioning,
            MicrokernelNode::Contract(ContractMicrokernel::UnitRegisters(bp.microkernel)),
        ),
    };
    let sink_binding = SinkBinding {
        scope: Scope::Unit,
        client: tensors.client().clone(),
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
        unbound: binding.out,
        tma_output: None,
        hypercube: None,
        elements,
        output_shape,
        contract: default_sink_contract(false),
        blueprint: composed,
        grid,
        supports_sink: true,
        supports_region_handoff: false,
    };
    PreparedSink::try_new(hw, sink_binding)
}

fn prepare_composed_plane_sink(
    hw: &Hardware,
    tensors: MatmulTensors<MatmulSinkOutput>,
    settings: &PlaneShuffleMatmulRoutineSettings,
) -> Result<PreparedSink, Decline> {
    let problem = tensors.problem();
    let _plan = ExecutionPlan::compile(hw, problem.to_composition(), &[])?;
    let (bp, grid) = PlaneShuffleMatmulRoutine::prepare(hw, &problem, settings)?;
    let binding = tensors.bind(&bp, &grid)?;
    let item = tensors.work_item();
    let elements = item.kernel_elements();
    let compiled = item
        .blocks
        .as_ref()
        .map(MatmulBlocks::scaled_dimensions)
        .unwrap_or_default();
    let output_shape =
        sink_output_shape(&tensors, bp.widths.out, &grid, bp.partitioning.cube_order());
    let composed = CompositionBlueprint::single(
        Scope::Plane,
        bp.partitioning.kernel_compiling(&compiled),
        MicrokernelNode::Contract(ContractMicrokernel::PlaneShuffle(bp.microkernel)),
    );
    let sink_binding = SinkBinding {
        scope: Scope::Plane,
        client: tensors.client().clone(),
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
        unbound: binding.out,
        tma_output: None,
        hypercube: None,
        elements,
        output_shape,
        contract: default_sink_contract(true),
        blueprint: composed,
        grid,
        supports_sink: true,
        supports_region_handoff: false,
    };
    PreparedSink::try_new(hw, sink_binding)
}

fn prepare_composed_cube_shuffle_sink(
    hw: &Hardware,
    tensors: MatmulTensors<MatmulSinkOutput>,
    settings: &CubeShuffleMatmulRoutineSettings,
) -> Result<PreparedSink, Decline> {
    let problem = tensors.problem();
    let _plan = ExecutionPlan::compile(hw, problem.to_composition(), &[])?;
    let (bp, grid) = CubeShuffleMatmulRoutine::prepare(hw, &problem, settings)?;
    let binding = tensors.bind(&bp, &grid)?;
    let item = tensors.work_item();
    let elements = item.kernel_elements();
    let compiled = item
        .blocks
        .as_ref()
        .map(MatmulBlocks::scaled_dimensions)
        .unwrap_or_default();
    let output_shape =
        sink_output_shape(&tensors, bp.widths.out, &grid, bp.partitioning.cube_order());
    let composed = CompositionBlueprint::single(
        Scope::Cube,
        bp.partitioning.kernel_compiling(&compiled),
        MicrokernelNode::Contract(ContractMicrokernel::CubeShuffle {
            microkernel: bp.microkernel.resolved(),
            reads: bp.microkernel.reads(&item),
            persistent: bp.partitioning.shares_boxes(),
        }),
    );
    let sink_binding = SinkBinding {
        scope: Scope::Cube,
        client: tensors.client().clone(),
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(binding.lhs, binding.rhs),
        unbound: binding.out,
        tma_output: None,
        hypercube: None,
        elements,
        output_shape,
        contract: default_sink_contract(true),
        blueprint: composed,
        grid,
        supports_sink: true,
        supports_region_handoff: false,
    };
    PreparedSink::try_new(hw, sink_binding)
}

fn prepare_composed_cube_sink<R>(
    hw: &Hardware,
    tensors: MatmulTensors<MatmulSinkOutput>,
    settings: &R::Settings,
) -> Result<PreparedSink, Decline>
where
    R: MatmulRoutine<
            CubeStagedMatmulMicrokernel,
            CubeStagedMatmulRoutineWalk,
            Extras = CubeStagedTmaBinding,
        >,
{
    let problem = tensors.problem();
    let _plan = ExecutionPlan::compile(hw, problem.to_composition(), &[])?;
    let (bp, grid) = R::prepare(hw, &problem, settings)?;
    let binding = tensors.bind(&bp, &grid)?;
    let tma = R::bind_extras(&tensors, &binding.launcher, &bp)?;
    let (lhs, rhs) = tma.inputs.unwrap_or((binding.lhs, binding.rhs));
    let item = tensors.work_item();
    let elements = bp.microkernel.contracted(&item).kernel_elements();
    let output_shape =
        sink_output_shape(&tensors, bp.widths.out, &grid, bp.partitioning.cube_order());
    let output_scope = match bp.microkernel.plane().grid().holder {
        ComputeScope::MMA_PLANE_GROUP => Scope::PlaneGroup(WGMMA_PLANE_GROUP_COUNT),
        _ => Scope::Cube,
    };
    let composed = bp.to_composition_blueprint(&item);
    let sink_binding = SinkBinding {
        scope: output_scope,
        client: tensors.client().clone(),
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(lhs, rhs),
        unbound: binding.out,
        tma_output: tma.output,
        hypercube: None,
        elements,
        output_shape,
        contract: default_sink_contract(true),
        blueprint: composed,
        grid,
        supports_sink: true,
        supports_region_handoff: false,
    };
    PreparedSink::try_new(hw, sink_binding)
}

fn prepare_composed_hypercube_sink(
    hw: &Hardware,
    tensors: MatmulTensors<MatmulSinkOutput>,
    settings: &HypercubeLastArrivalMatmulRoutineSettings,
) -> Result<PreparedSink, Decline> {
    let problem = tensors.problem();
    let _plan = ExecutionPlan::compile(hw, problem.to_composition(), &[])?;
    let (bp, grid) = HypercubeLastArrivalMatmulRoutine::prepare(hw, &problem, settings)?;
    let binding = tensors.bind(&bp, &grid)?;
    let extras = HypercubeLastArrivalMatmulRoutine::bind_extras(&tensors, &binding.launcher, &bp)?;
    let (lhs, rhs) = extras.inputs.unwrap_or((binding.lhs, binding.rhs));
    let item = tensors.work_item();
    let elements = bp.microkernel.cube().contracted(&item).kernel_elements();
    let compiled = item
        .blocks
        .as_ref()
        .map(MatmulBlocks::scaled_dimensions)
        .unwrap_or_default();
    let output_shape =
        sink_output_shape(&tensors, bp.widths.out, &grid, bp.partitioning.cube_order());
    let composed = CompositionBlueprint::single_with(
        Scope::Hypercube,
        bp.partitioning.kernel_compiling(&compiled),
        MicrokernelNode::Contract(ContractMicrokernel::HypercubeStaged(bp.shared_memory.walk)),
        bp.shared_memory.storage,
        bp.microkernel.cube().pipelining().stage_count() as u16,
        1,
    );
    let sink_binding = SinkBinding {
        scope: Scope::Hypercube,
        client: tensors.client().clone(),
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(lhs, rhs),
        unbound: binding.out,
        tma_output: None,
        hypercube: Some(HypercubeExchange {
            slots: extras.merge.slots.arg(),
            arrivals: extras.merge.arrivals,
        }),
        elements,
        output_shape,
        contract: default_sink_contract(true),
        blueprint: composed,
        grid,
        supports_sink: true,
        supports_region_handoff: false,
    };
    PreparedSink::try_new(hw, sink_binding)
}
