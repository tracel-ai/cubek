//! Non-generic prepared sink launch ([`MatmulSink`]) for fused destination consumers.

use crate::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine,
    CubeStagedMatmulRoutineWalk, CubeStagedTmaBinding, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedWgmmaMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
    HypercubeLastArrivalMatmulRoutineWalk, MatmulRoutine, MatmulRoutineSettings, MatmulSinkLaunch,
    MatmulSinkOutput, MatmulTensors, PlaneShuffleMatmulRoutine, UnitRegistersMatmulRoutine,
    UnitWholeKMatmulRoutine, composition_blueprint, problem_composition,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubecl::tile::space::ComputeScope;
use cubek_compose::{CubeSinkBinding, ExecutionPlan, KernelOperandsLaunch, PreparedSink};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::cube::{CubeShuffleMatmulMicrokernel, CubeStagedMatmulMicrokernel};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernel;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkOutputShape};

const WGMMA_PLANE_GROUP_COUNT: u32 = 4;

/// Non-generic prepared matmul ready to write into a caller-supplied [`DestinationLaunch`] sink.
pub struct MatmulSink {
    inner: SinkInner,
}

enum SinkInner {
    UnitRegisters(
        Box<MatmulSinkLaunch<UnitRegistersMatmulRoutine, UnitRegistersMatmulMicrokernel>>,
    ),
    UnitWholeK(Box<MatmulSinkLaunch<UnitWholeKMatmulRoutine, UnitRegistersMatmulMicrokernel>>),
    PlaneShuffle(Box<MatmulSinkLaunch<PlaneShuffleMatmulRoutine, PlaneShuffleMatmulMicrokernel>>),
    CubeShuffle(Box<MatmulSinkLaunch<CubeShuffleMatmulRoutine, CubeShuffleMatmulMicrokernel>>),
    Composed(Box<PreparedSink>),
    HypercubeLastArrival(
        Box<
            MatmulSinkLaunch<
                HypercubeLastArrivalMatmulRoutine,
                HypercubeStagedMatmulMicrokernel,
                HypercubeLastArrivalMatmulRoutineWalk,
            >,
        >,
    ),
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
                prepare_sink::<UnitRegistersMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::UnitRegisters(Box::new(launch)))?
            }
            MatmulRoutineSettings::UnitWholeK(s) => {
                prepare_sink::<UnitWholeKMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::UnitWholeK(Box::new(launch)))?
            }
            MatmulRoutineSettings::PlaneShuffle(s) => {
                prepare_sink::<PlaneShuffleMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::PlaneShuffle(Box::new(launch)))?
            }
            MatmulRoutineSettings::CubeShuffle(s) => {
                prepare_sink::<CubeShuffleMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::CubeShuffle(Box::new(launch)))?
            }
            MatmulRoutineSettings::CubeStaged(s) => {
                prepare_composed_cube_sink::<CubeStagedMatmulRoutine>(hw, tensors, &s)
                    .map(|sink| SinkInner::Composed(Box::new(sink)))?
            }
            MatmulRoutineSettings::CubeStagedFiller(s) => {
                prepare_composed_cube_sink::<CubeStagedFillerMatmulRoutine>(hw, tensors, &s)
                    .map(|sink| SinkInner::Composed(Box::new(sink)))?
            }
            MatmulRoutineSettings::CubeStagedTmaStored(s) => {
                prepare_composed_cube_sink::<CubeStagedTmaStoredMatmulRoutine>(hw, tensors, &s)
                    .map(|sink| SinkInner::Composed(Box::new(sink)))?
            }
            MatmulRoutineSettings::CubeStagedWgmma(s) => {
                prepare_composed_cube_sink::<CubeStagedWgmmaMatmulRoutine>(hw, tensors, &s)
                    .map(|sink| SinkInner::Composed(Box::new(sink)))?
            }
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                prepare_sink::<HypercubeLastArrivalMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::HypercubeLastArrival(Box::new(launch)))?
            }
        };
        Ok(Self { inner })
    }
}

impl SinkLaunch for MatmulSink {
    fn width(&self) -> usize {
        match &self.inner {
            SinkInner::UnitRegisters(s) => s.width(),
            SinkInner::UnitWholeK(s) => s.width(),
            SinkInner::PlaneShuffle(s) => s.width(),
            SinkInner::CubeShuffle(s) => s.width(),
            SinkInner::Composed(s) => s.width(),
            SinkInner::HypercubeLastArrival(s) => s.width(),
        }
    }

    fn elements(&self) -> usize {
        match &self.inner {
            SinkInner::UnitRegisters(s) => s.elements(),
            SinkInner::UnitWholeK(s) => s.elements(),
            SinkInner::PlaneShuffle(s) => s.elements(),
            SinkInner::CubeShuffle(s) => s.elements(),
            SinkInner::Composed(s) => s.elements(),
            SinkInner::HypercubeLastArrival(s) => s.elements(),
        }
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        match self.inner {
            SinkInner::UnitRegisters(s) => s.launch::<O>(sink),
            SinkInner::UnitWholeK(s) => s.launch::<O>(sink),
            SinkInner::PlaneShuffle(s) => s.launch::<O>(sink),
            SinkInner::CubeShuffle(s) => s.launch::<O>(sink),
            SinkInner::Composed(s) => s.launch::<O>(sink),
            SinkInner::HypercubeLastArrival(s) => s.launch::<O>(sink),
        }
    }
}

fn prepare_sink<R, Mk, SM>(
    hw: &Hardware,
    tensors: MatmulTensors<MatmulSinkOutput>,
    settings: &R::Settings,
) -> Result<MatmulSinkLaunch<R, Mk, SM>, Decline>
where
    R: MatmulRoutine<Mk, SM>,
    Mk: MatmulMicrokernel,
{
    let problem = tensors.problem();
    let (bp, grid) = R::prepare(hw, &problem, settings)?;
    MatmulSinkLaunch::new(tensors, bp, grid)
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
    let _plan = ExecutionPlan::compile(hw, problem_composition(&problem), &[])?;
    let (bp, grid) = R::prepare(hw, &problem, settings)?;
    let binding = tensors.bind(&bp, &grid)?;
    let tma = R::bind_extras(&tensors, &binding.launcher, &bp)?;
    let (lhs, rhs) = tma.inputs.unwrap_or((binding.lhs, binding.rhs));
    let item = tensors.work_item();
    let elements = bp.microkernel.contracted(&item).kernel_elements();
    let output_shape = SinkOutputShape {
        width_count: bp.widths.out,
        element_count: tensors.out().shape().iter().product(),
        elem_size_bytes: problem.elements.out.size().max(1),
        cube_dim: grid.launch.cube_dim,
        cube_count: grid.launch.cube_count.clone(),
        cube_order: bp.partitioning.cube_order(),
    };
    let output_scope = match bp.microkernel.plane().grid().holder {
        ComputeScope::MMA_PLANE_GROUP => Scope::PlaneGroup(WGMMA_PLANE_GROUP_COUNT),
        _ => Scope::Cube,
    };
    let contract = SinkContract {
        requires_uniform_control_flow: true,
        single_write_per_cell: true,
        allow_plane_group_region: true,
        requires_whole_planes: true,
        ..SinkContract::default()
    };
    let composed = composition_blueprint(&item, &bp);
    let sink_binding = CubeSinkBinding {
        client: tensors.client().clone(),
        partitioning: binding.launcher.partitioning_arg(),
        operands: KernelOperandsLaunch::two_inputs(lhs, rhs),
        unbound: binding.out,
        tma_output: tma.output,
        elements,
        output_shape,
        contract,
        blueprint: composed,
        grid,
        output_scope,
        supports_sink: true,
        supports_region_handoff: false,
    };
    PreparedSink::new_cube(hw, sink_binding)
}
