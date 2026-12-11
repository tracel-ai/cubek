//! Non-generic prepared launches ([`MatmulPrepared`], [`MatmulSink`]) and crate-private
//! routine-settings launcher ([`MatmulSettingLauncher`]).

use crate::kernels::{
    CubeBlock, CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineBlueprint,
    CubeStagedFillerMatmulRoutine, CubeStagedFillerMatmulRoutineBlueprint, CubeStagedMatmulRoutine,
    CubeStagedMatmulRoutineBlueprint, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineBlueprint, CubeStagedWgmmaMatmulRoutine,
    CubeStagedWgmmaMatmulRoutineBlueprint, HypercubeLastArrivalMatmulRoutine,
    HypercubeLastArrivalMatmulRoutineBlueprint, MatmulRoutine, MatmulRoutineProblem,
    MatmulRoutineSettings, MatmulSinkLaunch, MatmulTensors, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineBlueprint, UnitRegistersMatmulRoutine,
    UnitRegistersMatmulRoutineBlueprint, UnitWholeKMatmulRoutine, UnitWholeKMatmulRoutineBlueprint,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubecl::tile::{Geometry, StageStorage};
use cubek_microkernel::matmul::cube::{CubeShuffleMicrokernel, CubeStagedMicrokernel};
use cubek_microkernel::matmul::hypercube::HypercubeStagedMicrokernel;
use cubek_microkernel::matmul::plane::PlaneShuffleMicrokernel;
use cubek_microkernel::matmul::unit::UnitRegistersMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, Routine};

/// Non-generic prepared launch of any matmul routine.
///
/// Two prepared launches compare equal (`PartialEq` / `Eq`) when they compile to the exact same
/// kernel body and cube dimensions, letting autotuners deduplicate distinct settings that resolve
/// to the same compiled kernel.
#[derive(Clone, Debug)]
pub struct MatmulPrepared {
    inner: PreparedInner,
    grid: Grid,
}

#[derive(Clone, Debug, PartialEq)]
enum PreparedInner {
    UnitRegisters(Box<UnitRegistersMatmulRoutineBlueprint>),
    UnitWholeK(Box<UnitWholeKMatmulRoutineBlueprint>),
    PlaneShuffle(Box<PlaneShuffleMatmulRoutineBlueprint>),
    CubeShuffle(Box<CubeShuffleMatmulRoutineBlueprint>),
    CubeStaged(Box<CubeStagedMatmulRoutineBlueprint>),
    CubeStagedFiller(Box<CubeStagedFillerMatmulRoutineBlueprint>),
    CubeStagedTmaStored(Box<CubeStagedTmaStoredMatmulRoutineBlueprint>),
    CubeStagedWgmma(Box<CubeStagedWgmmaMatmulRoutineBlueprint>),
    HypercubeLastArrival(Box<HypercubeLastArrivalMatmulRoutineBlueprint>),
}

impl PartialEq for MatmulPrepared {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner && self.grid.launch.cube_dim == other.grid.launch.cube_dim
    }
}

impl Eq for MatmulPrepared {}

impl MatmulPrepared {
    /// Output block and `k`-step covered by one cube of this prepared launch.
    pub fn cube_block(&self) -> CubeBlock {
        match &self.inner {
            PreparedInner::UnitRegisters(bp) => bp.partitioning.cube_block(),
            PreparedInner::UnitWholeK(bp) => bp.partitioning.cube_block(),
            PreparedInner::PlaneShuffle(bp) => bp.partitioning.cube_block(),
            PreparedInner::CubeShuffle(bp) => bp.partitioning.cube_block(),
            PreparedInner::CubeStaged(bp)
            | PreparedInner::CubeStagedFiller(bp)
            | PreparedInner::CubeStagedTmaStored(bp)
            | PreparedInner::CubeStagedWgmma(bp) => bp.partitioning.cube_block(),
            PreparedInner::HypercubeLastArrival(bp) => bp.partitioning.cube_block(),
        }
    }

    /// Launch grid resolved by `prepare`.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Cost estimate of this prepared launch on `problem`.
    pub fn estimate(&self, problem: &MatmulRoutineProblem) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(&self.grid);
        match &self.inner {
            PreparedInner::UnitRegisters(bp) => {
                UnitRegistersMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::UnitWholeK(bp) => {
                UnitWholeKMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::PlaneShuffle(bp) => {
                PlaneShuffleMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::CubeShuffle(bp) => {
                CubeShuffleMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::CubeStaged(bp) => {
                CubeStagedMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::CubeStagedFiller(bp) => {
                CubeStagedFillerMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::CubeStagedTmaStored(bp) => {
                CubeStagedTmaStoredMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::CubeStagedWgmma(bp) => {
                CubeStagedWgmmaMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::HypercubeLastArrival(bp) => {
                HypercubeLastArrivalMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
        }
        estimate
    }

    /// Dispatches this prepared kernel onto `tensors`.
    pub fn launch(self, tensors: &MatmulTensors) -> Result<(), Decline> {
        let grid = self.grid;
        match self.inner {
            PreparedInner::UnitRegisters(bp) => {
                let tensors = tensors.as_rows_kind(UnitRegistersMatmulRoutine::ROWS_KIND)?;
                UnitRegistersMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::UnitWholeK(bp) => {
                let tensors = tensors.as_rows_kind(UnitWholeKMatmulRoutine::ROWS_KIND)?;
                UnitWholeKMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::PlaneShuffle(bp) => {
                let tensors = tensors.as_rows_kind(PlaneShuffleMatmulRoutine::ROWS_KIND)?;
                PlaneShuffleMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::CubeShuffle(bp) => {
                let tensors = tensors.as_rows_kind(CubeShuffleMatmulRoutine::ROWS_KIND)?;
                CubeShuffleMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::CubeStaged(bp) => {
                let tensors = tensors.as_rows_kind(CubeStagedMatmulRoutine::ROWS_KIND)?;
                CubeStagedMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::CubeStagedFiller(bp) => {
                let tensors = tensors.as_rows_kind(CubeStagedFillerMatmulRoutine::ROWS_KIND)?;
                CubeStagedFillerMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::CubeStagedTmaStored(bp) => {
                let tensors = tensors.as_rows_kind(CubeStagedTmaStoredMatmulRoutine::ROWS_KIND)?;
                CubeStagedTmaStoredMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::CubeStagedWgmma(bp) => {
                let tensors = tensors.as_rows_kind(CubeStagedWgmmaMatmulRoutine::ROWS_KIND)?;
                CubeStagedWgmmaMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
            PreparedInner::HypercubeLastArrival(bp) => {
                let tensors = tensors.as_rows_kind(HypercubeLastArrivalMatmulRoutine::ROWS_KIND)?;
                HypercubeLastArrivalMatmulRoutine::dispatch_into_buffer(&tensors, *bp, grid)
            }
        }
    }
}

/// Non-generic prepared matmul ready to write into a caller-supplied [`DestinationLaunch`] sink.
pub struct MatmulSink {
    inner: SinkInner,
}

enum SinkInner {
    UnitRegisters(Box<MatmulSinkLaunch<UnitRegistersMatmulRoutine, UnitRegistersMicrokernel>>),
    UnitWholeK(Box<MatmulSinkLaunch<UnitWholeKMatmulRoutine, UnitRegistersMicrokernel>>),
    PlaneShuffle(Box<MatmulSinkLaunch<PlaneShuffleMatmulRoutine, PlaneShuffleMicrokernel>>),
    CubeShuffle(Box<MatmulSinkLaunch<CubeShuffleMatmulRoutine, CubeShuffleMicrokernel>>),
    CubeStaged(Box<MatmulSinkLaunch<CubeStagedMatmulRoutine, CubeStagedMicrokernel, StageStorage>>),
    CubeStagedFiller(
        Box<MatmulSinkLaunch<CubeStagedFillerMatmulRoutine, CubeStagedMicrokernel, StageStorage>>,
    ),
    CubeStagedTmaStored(
        Box<
            MatmulSinkLaunch<CubeStagedTmaStoredMatmulRoutine, CubeStagedMicrokernel, StageStorage>,
        >,
    ),
    CubeStagedWgmma(
        Box<MatmulSinkLaunch<CubeStagedWgmmaMatmulRoutine, CubeStagedMicrokernel, StageStorage>>,
    ),
    HypercubeLastArrival(
        Box<
            MatmulSinkLaunch<
                HypercubeLastArrivalMatmulRoutine,
                HypercubeStagedMicrokernel,
                StageStorage,
            >,
        >,
    ),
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
            SinkInner::HypercubeLastArrival(s) => s.width(),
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
            SinkInner::HypercubeLastArrival(s) => s.elements(),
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
            SinkInner::HypercubeLastArrival(s) => s.launch::<O>(sink),
        }
    }
}

/// Crate-private behavior struct that prepares and launches any [`MatmulRoutineSettings`] variant.
pub(crate) struct MatmulSettingLauncher;

impl MatmulSettingLauncher {
    /// Prepares `settings` on `hw` for `problem`.
    pub(crate) fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Result<MatmulPrepared, Decline> {
        let (inner, grid) = match settings {
            MatmulRoutineSettings::UnitRegisters(s) => {
                let (bp, grid) = UnitRegistersMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::UnitRegisters(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::UnitWholeK(s) => {
                let (bp, grid) = UnitWholeKMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::UnitWholeK(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::PlaneShuffle(s) => {
                let (bp, grid) = PlaneShuffleMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::PlaneShuffle(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::CubeShuffle(s) => {
                let (bp, grid) = CubeShuffleMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::CubeShuffle(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::CubeStaged(s) => {
                let (bp, grid) = CubeStagedMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::CubeStaged(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::CubeStagedFiller(s) => {
                let (bp, grid) = CubeStagedFillerMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::CubeStagedFiller(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::CubeStagedTmaStored(s) => {
                let (bp, grid) = CubeStagedTmaStoredMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::CubeStagedTmaStored(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::CubeStagedWgmma(s) => {
                let (bp, grid) = CubeStagedWgmmaMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::CubeStagedWgmma(Box::new(bp)), grid)
            }
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                let (bp, grid) = HypercubeLastArrivalMatmulRoutine::prepare(hw, problem, &s)?;
                (PreparedInner::HypercubeLastArrival(Box::new(bp)), grid)
            }
        };
        Ok(MatmulPrepared { inner, grid })
    }

    /// Prepares and launches `settings` on `hw` against `tensors`.
    pub(crate) fn launch(
        hw: &Hardware,
        tensors: &MatmulTensors,
        settings: MatmulRoutineSettings,
    ) -> Result<(), Decline> {
        let rows_kind = Self::rows_kind(settings);
        let tensors = tensors.as_rows_kind(rows_kind)?;
        let prepared = Self::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)
    }

    /// Prepares `settings` on `hw` for a caller-bound sink over `tensors`.
    pub(crate) fn prepare_sink(
        hw: &Hardware,
        tensors: MatmulTensors<Geometry>,
        settings: MatmulRoutineSettings,
    ) -> Result<MatmulSink, Decline> {
        let tensors = tensors.into_rows_kind(Self::rows_kind(settings))?;
        let problem = tensors.problem();
        let inner = match settings {
            MatmulRoutineSettings::UnitRegisters(s) => {
                let (bp, grid) = UnitRegistersMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::UnitRegisters(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::UnitWholeK(s) => {
                let (bp, grid) = UnitWholeKMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::UnitWholeK(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::PlaneShuffle(s) => {
                let (bp, grid) = PlaneShuffleMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::PlaneShuffle(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::CubeShuffle(s) => {
                let (bp, grid) = CubeShuffleMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::CubeShuffle(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::CubeStaged(s) => {
                let (bp, grid) = CubeStagedMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::CubeStaged(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::CubeStagedFiller(s) => {
                let (bp, grid) = CubeStagedFillerMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::CubeStagedFiller(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::CubeStagedTmaStored(s) => {
                let (bp, grid) = CubeStagedTmaStoredMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::CubeStagedTmaStored(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::CubeStagedWgmma(s) => {
                let (bp, grid) = CubeStagedWgmmaMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::CubeStagedWgmma(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                let (bp, grid) = HypercubeLastArrivalMatmulRoutine::prepare(hw, &problem, &s)?;
                SinkInner::HypercubeLastArrival(Box::new(MatmulSinkLaunch::new(tensors, bp, grid)?))
            }
        };
        Ok(MatmulSink { inner })
    }

    /// Rows organization required by `settings`.
    pub(crate) fn rows_kind(
        settings: MatmulRoutineSettings,
    ) -> cubek_microkernel::matmul::MatmulRowsKind {
        match settings {
            MatmulRoutineSettings::UnitRegisters(_) => UnitRegistersMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::UnitWholeK(_) => UnitWholeKMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::PlaneShuffle(_) => PlaneShuffleMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::CubeShuffle(_) => CubeShuffleMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::CubeStaged(_) => CubeStagedMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::CubeStagedFiller(_) => CubeStagedFillerMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::CubeStagedTmaStored(_) => {
                CubeStagedTmaStoredMatmulRoutine::ROWS_KIND
            }
            MatmulRoutineSettings::CubeStagedWgmma(_) => CubeStagedWgmmaMatmulRoutine::ROWS_KIND,
            MatmulRoutineSettings::HypercubeLastArrival(_) => {
                HypercubeLastArrivalMatmulRoutine::ROWS_KIND
            }
        }
    }
}
