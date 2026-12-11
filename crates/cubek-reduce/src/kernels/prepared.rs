//! The launch a [`ReduceCandidate`](crate::ReduceCandidate) prepares for a key
//! ([`ReducePrepared`]).

use crate::kernels::{
    CubeStagedReduceRoutine, HypercubeAtomicReduceRoutine, HypercubeLastArrivalReduceRoutine,
    PlaneShuffleReduceRoutine, ReduceBlueprint, UnitDirectReduceRoutine,
};
use cubecl::CubeDim;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Grid, LaunchSettings, Routine};

/// The launch a [`ReduceCandidate`](crate::ReduceCandidate) prepares for a key: its launch grid,
/// its analytical performance estimate, and what it compiles.
///
/// # Guarantees
///
/// - Two prepared launches compare equal if and only if they compile the same kernel: the same
///   routine, the same blueprint, and the same `cube_dim`.
#[derive(Debug, Clone)]
pub struct ReducePrepared {
    blueprint: ReduceRoutineBlueprint,
    launch: LaunchSettings,
    estimate: KernelEstimate,
}

impl ReducePrepared {
    /// The cubes and units the launch spawns.
    pub fn launch(&self) -> &LaunchSettings {
        &self.launch
    }

    /// Analytical performance estimate of the prepared launch.
    pub fn estimate(&self) -> &KernelEstimate {
        &self.estimate
    }
}

impl ReducePrepared {
    /// The launch of `blueprint` on `grid` with `estimate`, tagged by `routine`.
    pub(crate) fn new<M>(
        routine: fn(ReduceBlueprint<M>) -> ReduceRoutineBlueprint,
        blueprint: ReduceBlueprint<M>,
        grid: Grid,
        estimate: KernelEstimate,
    ) -> Self {
        Self {
            blueprint: routine(blueprint),
            launch: grid.launch,
            estimate,
        }
    }
}

impl PartialEq for ReducePrepared {
    fn eq(&self, other: &Self) -> bool {
        self.blueprint.same_kernel(
            &other.blueprint,
            self.launch.cube_dim,
            other.launch.cube_dim,
        )
    }
}

impl Eq for ReducePrepared {}

/// What a prepared launch compiles: a blueprint of one of the routines, tagged with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReduceRoutineBlueprint {
    UnitDirect(ReduceBlueprint<<UnitDirectReduceRoutine as Routine>::Microkernel>),
    PlaneShuffle(ReduceBlueprint<<PlaneShuffleReduceRoutine as Routine>::Microkernel>),
    CubeStaged(ReduceBlueprint<<CubeStagedReduceRoutine as Routine>::Microkernel>),
    HypercubeLastArrival(
        ReduceBlueprint<<HypercubeLastArrivalReduceRoutine as Routine>::Microkernel>,
    ),
    HypercubeAtomic(ReduceBlueprint<<HypercubeAtomicReduceRoutine as Routine>::Microkernel>),
}

impl ReduceRoutineBlueprint {
    /// Whether two tagged blueprints compile the same kernel at their respective `cube_dim`s.
    pub fn same_kernel(&self, other: &Self, cube_dim: CubeDim, other_cube_dim: CubeDim) -> bool {
        self == other && cube_dim == other_cube_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceRoutineProblem;
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;

    #[test]
    fn prepared_launches_distinguish_cube_dim() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let settings = UnitDirectReduceRoutine::settings(&hw);
        let (blueprint, grid_a) = UnitDirectReduceRoutine::prepare(&hw, &problem, &settings[0])
            .expect("setting 0 prepares");
        let mut grid_b = grid_a.clone();
        grid_b.launch.cube_dim = CubeDim::new_2d(32, 2);
        let a = ReducePrepared::new(
            ReduceRoutineBlueprint::UnitDirect,
            blueprint.clone(),
            grid_a.clone(),
            KernelEstimate::from(&grid_a),
        );
        let b = ReducePrepared::new(
            ReduceRoutineBlueprint::UnitDirect,
            blueprint,
            grid_b.clone(),
            KernelEstimate::from(&grid_b),
        );
        assert_ne!(a, b);
    }

    #[test]
    fn prepared_launches_with_same_blueprint_and_cube_dim_are_equal() {
        let hw = devices::m2_pro();
        let problem = ReduceRoutineProblem::dense(&[64, 300], 1, ReduceOperation::Sum);
        let settings = UnitDirectReduceRoutine::settings(&hw);
        let (blueprint, grid_a) = UnitDirectReduceRoutine::prepare(&hw, &problem, &settings[0])
            .expect("setting 0 prepares");
        let mut grid_b = grid_a.clone();
        grid_b.launch.cube_count = cubecl::CubeCount::Static(99, 1, 1);
        let a = ReducePrepared::new(
            ReduceRoutineBlueprint::UnitDirect,
            blueprint.clone(),
            grid_a.clone(),
            KernelEstimate::from(&grid_a),
        );
        let b = ReducePrepared::new(
            ReduceRoutineBlueprint::UnitDirect,
            blueprint,
            grid_b.clone(),
            KernelEstimate::from(&grid_b),
        );
        assert_eq!(a, b);
    }
}
