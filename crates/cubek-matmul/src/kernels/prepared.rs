//! Non-generic prepared launch ([`MatmulPrepared`]) and internal routine-settings launcher
//! ([`MatmulSettingLauncher`]).

use crate::kernels::{
    CubeBlock, CubeShuffleMatmulRoutine, CubeShuffleMatmulRoutineBlueprint,
    CubeStagedFillerMatmulRoutine, CubeStagedFillerMatmulRoutineBlueprint,
    CubeStagedIntegerMatmulRoutine, CubeStagedIntegerMatmulRoutineBlueprint,
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineBlueprint, CubeStagedRegistersMatmulRoutine,
    CubeStagedRegistersMatmulRoutineBlueprint, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineBlueprint, CubeStagedWgmmaMatmulRoutine,
    CubeStagedWgmmaMatmulRoutineBlueprint, HypercubeLastArrivalMatmulRoutine,
    HypercubeLastArrivalMatmulRoutineBlueprint, HypercubeShuffleLastArrivalMatmulRoutine,
    HypercubeShuffleLastArrivalMatmulRoutineBlueprint, MatmulBlueprint, MatmulRoutine,
    MatmulRoutineProblem, MatmulRoutineSettings, MatmulTensors, PlaneShuffleMatmulRoutine,
    PlaneShuffleMatmulRoutineBlueprint, UnitRegistersMatmulRoutine,
    UnitRegistersMatmulRoutineBlueprint, UnitWholeKMatmulRoutine, UnitWholeKMatmulRoutineBlueprint,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::CubeStagedIntegerMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulRowsKind};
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
    CubeStagedRegisters(Box<CubeStagedRegistersMatmulRoutineBlueprint>),
    CubeStagedInteger(Box<CubeStagedIntegerMatmulRoutineBlueprint>),
    HypercubeLastArrival(Box<HypercubeLastArrivalMatmulRoutineBlueprint>),
    HypercubeShuffleLastArrival(Box<HypercubeShuffleLastArrivalMatmulRoutineBlueprint>),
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
            PreparedInner::CubeStagedRegisters(bp) => bp.partitioning.cube_block(),
            // Its space counts `K` in words.
            PreparedInner::CubeStagedInteger(bp) => {
                let block = bp.partitioning.cube_block();
                let values_per_word = CubeStagedIntegerMatmulMicrokernel::VALUES_PER_WORD;
                CubeBlock {
                    k_count: block.k_count * values_per_word,
                    ..block
                }
            }
            PreparedInner::HypercubeLastArrival(bp) => bp.partitioning.cube_block(),
            PreparedInner::HypercubeShuffleLastArrival(bp) => bp.partitioning.cube_block(),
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
            PreparedInner::CubeStagedRegisters(bp) => {
                CubeStagedRegistersMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::CubeStagedInteger(bp) => {
                CubeStagedIntegerMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::HypercubeLastArrival(bp) => {
                HypercubeLastArrivalMatmulRoutine::estimate(problem, bp, &self.grid, &mut estimate)
            }
            PreparedInner::HypercubeShuffleLastArrival(bp) => {
                HypercubeShuffleLastArrivalMatmulRoutine::estimate(
                    problem,
                    bp,
                    &self.grid,
                    &mut estimate,
                )
            }
        }
        estimate
    }

    /// Dispatches this prepared kernel onto `tensors`.
    ///
    /// # Assumptions
    ///
    /// - `tensors` describes the problem this launch was prepared on.
    ///
    /// # Guarantees
    ///
    /// - Launches the prepared kernel once without allocating temporary buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `tensors` cannot be viewed in the routine's row organization or
    /// fails descriptor binding.
    pub fn launch(self, tensors: &MatmulTensors) -> Result<(), Decline> {
        let grid = self.grid;
        match self.inner {
            PreparedInner::UnitRegisters(bp) => {
                dispatch_prepared::<UnitRegistersMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::UnitWholeK(bp) => {
                dispatch_prepared::<UnitWholeKMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::PlaneShuffle(bp) => {
                dispatch_prepared::<PlaneShuffleMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeShuffle(bp) => {
                dispatch_prepared::<CubeShuffleMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeStaged(bp) => {
                dispatch_prepared::<CubeStagedMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeStagedFiller(bp) => {
                dispatch_prepared::<CubeStagedFillerMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeStagedTmaStored(bp) => {
                dispatch_prepared::<CubeStagedTmaStoredMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeStagedWgmma(bp) => {
                dispatch_prepared::<CubeStagedWgmmaMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeStagedRegisters(bp) => {
                dispatch_prepared::<CubeStagedRegistersMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::CubeStagedInteger(bp) => {
                dispatch_prepared::<CubeStagedIntegerMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::HypercubeLastArrival(bp) => {
                dispatch_prepared::<HypercubeLastArrivalMatmulRoutine, _, _>(tensors, *bp, grid)
            }
            PreparedInner::HypercubeShuffleLastArrival(bp) => {
                dispatch_prepared::<HypercubeShuffleLastArrivalMatmulRoutine, _, _>(
                    tensors, *bp, grid,
                )
            }
        }
    }
}

/// Internal behavior struct that prepares and launches any [`MatmulRoutineSettings`] variant.
pub struct MatmulSettingLauncher;

impl MatmulSettingLauncher {
    /// Prepares `settings` on `hw` for `problem`.
    pub fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: MatmulRoutineSettings,
    ) -> Result<MatmulPrepared, Decline> {
        let (inner, grid) = match settings {
            MatmulRoutineSettings::UnitRegisters(s) => {
                prepare_box::<UnitRegistersMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::UnitRegisters,
                )?
            }
            MatmulRoutineSettings::UnitWholeK(s) => prepare_box::<UnitWholeKMatmulRoutine, _, _>(
                hw,
                problem,
                &s,
                PreparedInner::UnitWholeK,
            )?,
            MatmulRoutineSettings::PlaneShuffle(s) => {
                prepare_box::<PlaneShuffleMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::PlaneShuffle,
                )?
            }
            MatmulRoutineSettings::CubeShuffle(s) => prepare_box::<CubeShuffleMatmulRoutine, _, _>(
                hw,
                problem,
                &s,
                PreparedInner::CubeShuffle,
            )?,
            MatmulRoutineSettings::CubeStaged(s) => prepare_box::<CubeStagedMatmulRoutine, _, _>(
                hw,
                problem,
                &s,
                PreparedInner::CubeStaged,
            )?,
            MatmulRoutineSettings::CubeStagedFiller(s) => {
                prepare_box::<CubeStagedFillerMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::CubeStagedFiller,
                )?
            }
            MatmulRoutineSettings::CubeStagedTmaStored(s) => {
                prepare_box::<CubeStagedTmaStoredMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::CubeStagedTmaStored,
                )?
            }
            MatmulRoutineSettings::CubeStagedWgmma(s) => {
                prepare_box::<CubeStagedWgmmaMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::CubeStagedWgmma,
                )?
            }
            MatmulRoutineSettings::CubeStagedRegisters(s) => {
                prepare_box::<CubeStagedRegistersMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::CubeStagedRegisters,
                )?
            }
            MatmulRoutineSettings::CubeStagedInteger(s) => {
                prepare_box::<CubeStagedIntegerMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::CubeStagedInteger,
                )?
            }
            MatmulRoutineSettings::HypercubeLastArrival(s) => {
                prepare_box::<HypercubeLastArrivalMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::HypercubeLastArrival,
                )?
            }
            MatmulRoutineSettings::HypercubeShuffleLastArrival(s) => {
                prepare_box::<HypercubeShuffleLastArrivalMatmulRoutine, _, _>(
                    hw,
                    problem,
                    &s,
                    PreparedInner::HypercubeShuffleLastArrival,
                )?
            }
        };
        Ok(MatmulPrepared { inner, grid })
    }

    /// Prepares and launches `settings` on `hw` against `tensors`.
    pub fn launch(
        hw: &Hardware,
        tensors: &MatmulTensors,
        settings: MatmulRoutineSettings,
    ) -> Result<(), Decline> {
        let tensors = tensors.as_rows_kind(Self::rows_kind(settings))?;
        let prepared = Self::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)
    }

    /// Rows organization required by `settings`.
    pub fn rows_kind(settings: MatmulRoutineSettings) -> MatmulRowsKind {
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
            MatmulRoutineSettings::CubeStagedRegisters(_) => {
                CubeStagedRegistersMatmulRoutine::ROWS_KIND
            }
            MatmulRoutineSettings::CubeStagedInteger(_) => {
                CubeStagedIntegerMatmulRoutine::ROWS_KIND
            }
            MatmulRoutineSettings::HypercubeLastArrival(_) => {
                HypercubeLastArrivalMatmulRoutine::ROWS_KIND
            }
            MatmulRoutineSettings::HypercubeShuffleLastArrival(_) => {
                HypercubeShuffleLastArrivalMatmulRoutine::ROWS_KIND
            }
        }
    }
}

fn dispatch_prepared<R, Mk, SM>(
    tensors: &MatmulTensors,
    blueprint: MatmulBlueprint<Mk, SM>,
    grid: Grid,
) -> Result<(), Decline>
where
    R: MatmulRoutine<Mk, SM>,
    Mk: MatmulMicrokernel,
{
    let tensors = tensors.as_rows_kind(R::ROWS_KIND)?;
    R::dispatch_into_buffer(&tensors, blueprint, grid)
}

fn prepare_box<R, Mk, SM>(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
    settings: &R::Settings,
    wrap: impl FnOnce(Box<MatmulBlueprint<Mk, SM>>) -> PreparedInner,
) -> Result<(PreparedInner, Grid), Decline>
where
    R: MatmulRoutine<Mk, SM>,
    Mk: MatmulMicrokernel,
{
    let (bp, grid) = R::prepare(hw, problem, settings)?;
    Ok((wrap(Box::new(bp)), grid))
}
