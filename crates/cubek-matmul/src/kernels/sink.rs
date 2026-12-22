//! Non-generic prepared sink launch ([`MatmulSink`]) for fused destination consumers.

use crate::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine, CubeStagedMatmulRoutine,
    CubeStagedMatmulRoutineWalk, CubeStagedRegistersMatmulRoutine,
    CubeStagedRegistersMatmulRoutineWalk, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedWgmmaMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
    HypercubeLastArrivalMatmulRoutineWalk, HypercubeShuffleLastArrivalMatmulRoutine, MatmulRoutine,
    MatmulRoutineSettings, MatmulSinkLaunch, MatmulSinkOutput, MatmulTensors,
    PlaneShuffleMatmulRoutine, UnitRegistersMatmulRoutine, UnitWholeKMatmulRoutine,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::cube::{
    CubeShuffleMatmulMicrokernel, CubeStagedMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernel,
};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMatmulMicrokernel;
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;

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
    CubeStaged(
        Box<
            MatmulSinkLaunch<
                CubeStagedMatmulRoutine,
                CubeStagedMatmulMicrokernel,
                CubeStagedMatmulRoutineWalk,
            >,
        >,
    ),
    CubeStagedFiller(
        Box<
            MatmulSinkLaunch<
                CubeStagedFillerMatmulRoutine,
                CubeStagedMatmulMicrokernel,
                CubeStagedMatmulRoutineWalk,
            >,
        >,
    ),
    CubeStagedTmaStored(
        Box<
            MatmulSinkLaunch<
                CubeStagedTmaStoredMatmulRoutine,
                CubeStagedMatmulMicrokernel,
                CubeStagedMatmulRoutineWalk,
            >,
        >,
    ),
    CubeStagedWgmma(
        Box<
            MatmulSinkLaunch<
                CubeStagedWgmmaMatmulRoutine,
                CubeStagedMatmulMicrokernel,
                CubeStagedMatmulRoutineWalk,
            >,
        >,
    ),
    CubeStagedRegisters(
        Box<
            MatmulSinkLaunch<
                CubeStagedRegistersMatmulRoutine,
                CubeStagedRegistersMatmulMicrokernel,
                CubeStagedRegistersMatmulRoutineWalk,
            >,
        >,
    ),
    HypercubeLastArrival(
        Box<
            MatmulSinkLaunch<
                HypercubeLastArrivalMatmulRoutine,
                HypercubeStagedMatmulMicrokernel,
                HypercubeLastArrivalMatmulRoutineWalk,
            >,
        >,
    ),
    HypercubeShuffleLastArrival(
        Box<
            MatmulSinkLaunch<
                HypercubeShuffleLastArrivalMatmulRoutine,
                CubeShuffleMatmulMicrokernel,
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
                prepare_sink::<CubeStagedMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::CubeStaged(Box::new(launch)))?
            }
            MatmulRoutineSettings::CubeStagedFiller(s) => {
                prepare_sink::<CubeStagedFillerMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::CubeStagedFiller(Box::new(launch)))?
            }
            MatmulRoutineSettings::CubeStagedTmaStored(s) => {
                prepare_sink::<CubeStagedTmaStoredMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::CubeStagedTmaStored(Box::new(launch)))?
            }
            MatmulRoutineSettings::CubeStagedWgmma(s) => {
                prepare_sink::<CubeStagedWgmmaMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::CubeStagedWgmma(Box::new(launch)))?
            }
            MatmulRoutineSettings::CubeStagedRegisters(s) => {
                prepare_sink::<CubeStagedRegistersMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::CubeStagedRegisters(Box::new(launch)))?
            }
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                prepare_sink::<HypercubeLastArrivalMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::HypercubeLastArrival(Box::new(launch)))?
            }
            MatmulRoutineSettings::HypercubeShuffleLastArrival(s) => {
                prepare_sink::<HypercubeShuffleLastArrivalMatmulRoutine, _, _>(hw, tensors, &s)
                    .map(|launch| SinkInner::HypercubeShuffleLastArrival(Box::new(launch)))?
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
            SinkInner::CubeStaged(s) => s.width(),
            SinkInner::CubeStagedFiller(s) => s.width(),
            SinkInner::CubeStagedTmaStored(s) => s.width(),
            SinkInner::CubeStagedWgmma(s) => s.width(),
            SinkInner::CubeStagedRegisters(s) => s.width(),
            SinkInner::HypercubeLastArrival(s) => s.width(),
            SinkInner::HypercubeShuffleLastArrival(s) => s.width(),
        }
    }

    fn elements(&self) -> usize {
        match &self.inner {
            SinkInner::UnitRegisters(s) => s.elements(),
            SinkInner::UnitWholeK(s) => s.elements(),
            SinkInner::PlaneShuffle(s) => s.elements(),
            SinkInner::CubeShuffle(s) => s.elements(),
            SinkInner::CubeStaged(s) => s.elements(),
            SinkInner::CubeStagedFiller(s) => s.elements(),
            SinkInner::CubeStagedTmaStored(s) => s.elements(),
            SinkInner::CubeStagedWgmma(s) => s.elements(),
            SinkInner::CubeStagedRegisters(s) => s.elements(),
            SinkInner::HypercubeLastArrival(s) => s.elements(),
            SinkInner::HypercubeShuffleLastArrival(s) => s.elements(),
        }
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        match self.inner {
            SinkInner::UnitRegisters(s) => s.launch::<O>(sink),
            SinkInner::UnitWholeK(s) => s.launch::<O>(sink),
            SinkInner::PlaneShuffle(s) => s.launch::<O>(sink),
            SinkInner::CubeShuffle(s) => s.launch::<O>(sink),
            SinkInner::CubeStaged(s) => s.launch::<O>(sink),
            SinkInner::CubeStagedFiller(s) => s.launch::<O>(sink),
            SinkInner::CubeStagedTmaStored(s) => s.launch::<O>(sink),
            SinkInner::CubeStagedWgmma(s) => s.launch::<O>(sink),
            SinkInner::CubeStagedRegisters(s) => s.launch::<O>(sink),
            SinkInner::HypercubeLastArrival(s) => s.launch::<O>(sink),
            SinkInner::HypercubeShuffleLastArrival(s) => s.launch::<O>(sink),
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
