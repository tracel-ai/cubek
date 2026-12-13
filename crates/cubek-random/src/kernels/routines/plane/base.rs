use super::kernel::plane_random_kernel;
use crate::kernels::{RandomBinding, RandomRoutine, RandomRoutineProblem, RandomTensor, VALUES};
use cubecl::prelude::LaunchArg;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Levels, Partitioning};
use cubek_microkernel::random::plane::{PlaneRandomMicrokernel, PlaneRandomMicrokernelSettings};
use cubek_microkernel::random::{Distribution, SeedsLaunch};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Every plane of the launch a run of the output, its lanes interleaving their draws so the plane
/// writes consecutive lines at every draw: what a GPU's memory coalesces.
#[derive(Debug, Clone, Copy, Default)]
pub struct PlaneRandomRoutine;

/// Values a lane writes by default: enough draws to hide the generator's latency.
const DEFAULT_VALUES_PER_LANE: usize = 128;

/// How many planes a cube holds, and how many values each lane writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneRandomRoutineSettings {
    pub microkernel: PlaneRandomMicrokernelSettings,
    pub planes: usize,
    /// Values one lane writes over its plane's run, rounded up to whole draws.
    pub values_per_lane: usize,
}

impl core::fmt::Display for PlaneRandomRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} planes={} values-per-lane={}",
            self.microkernel, self.planes, self.values_per_lane
        )
    }
}

/// What a launch of [`PlaneRandomRoutine`] compiles.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneRandomRoutineBlueprint {
    pub microkernel: PlaneRandomMicrokernel,
    pub partitioning: Partitioning,
    /// The width the output binds at.
    pub width: usize,
}

impl Routine for PlaneRandomRoutine {
    type Problem = RandomRoutineProblem;
    type Microkernel = PlaneRandomMicrokernel;
    type Settings = PlaneRandomRoutineSettings;
    type Blueprint = PlaneRandomRoutineBlueprint;
    type Partitioning = Partitioning;

    /// Eight planes a cube by default, then four and sixteen, of those a cube of the device
    /// holds; the fullest cube it holds where it holds none of them, as a CPU runtime of few
    /// cores, where a plane is one unit. 128 values a lane.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        let fit = hw.full_cube_planes();
        let held: Vec<usize> = [8, 4, 16]
            .into_iter()
            .filter(|&planes| planes <= fit)
            .collect();
        let counts = if held.is_empty() { vec![fit] } else { held };
        PlaneRandomMicrokernel::settings(hw)
            .into_iter()
            .flat_map(|microkernel| {
                counts
                    .iter()
                    .map(move |&planes| PlaneRandomRoutineSettings {
                        microkernel,
                        planes,
                        values_per_lane: DEFAULT_VALUES_PER_LANE,
                    })
            })
            .collect()
    }

    /// The routine's own code reads nothing: every access is its microkernel's.
    fn vectorize(
        microkernel: &PlaneRandomMicrokernel,
        _partitioning: &Partitioning,
        vectorization: &mut Vectorization<()>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &RandomRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.served()?;
        let microkernel = PlaneRandomMicrokernel::best(hw, &(), &settings.microkernel)?;
        let mut vectorization = Vectorization::new();
        microkernel.vectorize(&(), &mut vectorization);
        let width = problem.width(hw.vector_ceiling(problem.element), vectorization);
        let lanes = hw.dispatch_plane_size() as usize;
        let lines_per_draw = problem.lines_per_draw;
        let steps = settings
            .values_per_lane
            .div_ceil(width * lines_per_draw)
            .max(1);
        let partitioning = Partitioning::new(
            problem.space(),
            Levels::leaf(&[(VALUES, width)])
                .units(&[(VALUES, lanes)])
                .walk(&[(VALUES, lines_per_draw)])
                .walk(&[(VALUES, steps)])
                .launch_planes(
                    &[VALUES],
                    PlaneOrder::new(&[(VALUES, settings.planes)], CubeOrder::RowMajor),
                )
                .build(),
        );
        let cube = CubeResources {
            plane_width: lanes as u32,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, &partitioning, cube)?;
        let blueprint = PlaneRandomRoutineBlueprint {
            microkernel,
            partitioning,
            width,
        };
        Ok((blueprint, grid))
    }

    fn estimate(
        _problem: &RandomRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        blueprint
            .microkernel
            .estimate(&(), &(), grid.planes(), estimate);
    }
}

impl RandomRoutine for PlaneRandomRoutine {
    fn bind<D: Distribution>(
        &self,
        tensor: &RandomTensor<D>,
        blueprint: &PlaneRandomRoutineBlueprint,
        grid: &Grid,
    ) -> Result<RandomBinding, Decline> {
        tensor.bind(&blueprint.partitioning, blueprint.width, grid)
    }

    fn dispatch<D: Distribution>(
        &self,
        tensor: &RandomTensor<D>,
        binding: RandomBinding,
        args: <D::Args as LaunchArg>::RuntimeArg,
        seeds: SeedsLaunch,
        blueprint: PlaneRandomRoutineBlueprint,
        grid: Grid,
    ) {
        // SAFETY: the output is bound through the launcher, which masks the writes of a run the
        // output's end cuts short, and the kernel indexes no buffer but through its tile; it
        // holds no shared memory.
        unsafe {
            plane_random_kernel::launch_unchecked::<D>(
                tensor.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                binding.output.arg(),
                binding.launcher.partitioning_arg(),
                args,
                seeds,
                blueprint.microkernel,
                tensor.problem().element,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubek_std::devices;

    /// A problem whose distribution writes no value of its element declines first, naming why.
    #[test]
    fn an_unserved_element_declines() {
        let hw = devices::m2_pro();
        let problem = RandomRoutineProblem {
            values: 64,
            element: ElemType::Float(FloatKind::E4M3),
            lines_per_draw: 1,
            unserved: Some("a uniform draw writes no e4m3"),
            alignment: ElemAlignment::dense_rows(64),
        };
        let settings = PlaneRandomRoutine::settings(&hw)[0];
        let declined = PlaneRandomRoutine::prepare(&hw, &problem, &settings);
        assert_eq!(
            declined.err(),
            Some(Decline::Unserved {
                why: "a uniform draw writes no e4m3"
            })
        );
    }
}
