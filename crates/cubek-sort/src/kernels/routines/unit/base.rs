use super::kernel::unit_sort_kernel;
use crate::kernels::{SortBinding, SortRoutine, SortRoutineProblem, SortTensors};
use cubecl::tile::launch::{Bound, Decline, Vectorization};
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Levels, Partitioning};
use cubek_microkernel::sort::BATCH;
use cubek_microkernel::sort::unit::{UnitSortMicrokernel, UnitSortMicrokernelSettings};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// Every unit of the launch a row of its own, sorted alone: it needs no plane instruction, so it
/// serves the CPU, where a unit is a core.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnitSortRoutine;

/// The routine has nothing of its own a measurement settles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitSortRoutineSettings {
    pub microkernel: UnitSortMicrokernelSettings,
}

impl core::fmt::Display for UnitSortRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.microkernel.fmt(f)
    }
}

/// What a launch of [`UnitSortRoutine`] compiles.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitSortRoutineBlueprint {
    pub microkernel: UnitSortMicrokernel,
    pub partitioning: Partitioning,
}

impl Routine for UnitSortRoutine {
    type Problem = SortRoutineProblem;
    type Microkernel = UnitSortMicrokernel;
    type Settings = UnitSortRoutineSettings;
    type Blueprint = UnitSortRoutineBlueprint;
    type Partitioning = Partitioning;

    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        UnitSortMicrokernel::settings(hw)
            .into_iter()
            .map(|microkernel| UnitSortRoutineSettings { microkernel })
            .collect()
    }

    /// The routine's own code reads nothing: every access is its microkernel's.
    fn vectorize(
        microkernel: &UnitSortMicrokernel,
        _partitioning: &Partitioning,
        vectorization: &mut Vectorization<()>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// One unit a row, the whole row its leaf, the units grouped in full cubes.
    fn prepare(
        hw: &Hardware,
        problem: &SortRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.admitted(hw)?;
        let microkernel = UnitSortMicrokernel::best(hw, &problem.item, &settings.microkernel)?;
        let plane_width = hw.dispatch_plane_size() as usize;
        let partitioning = Partitioning::new(
            problem.space(),
            Levels::leaf(&[(BATCH, 1)])
                .launch_units(
                    &[BATCH],
                    UnitCube {
                        plane_unit_count: plane_width,
                        plane_count: hw.full_cube_planes(),
                    },
                )
                .build(),
        );
        let cube = CubeResources {
            plane_width: plane_width as u32,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, &partitioning, cube)?;
        Ok((
            UnitSortRoutineBlueprint {
                microkernel,
                partitioning,
            },
            grid,
        ))
    }

    fn estimate(
        problem: &SortRoutineProblem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        blueprint
            .microkernel
            .estimate(&problem.item, &(), grid.planes(), estimate);
    }
}

impl SortRoutine for UnitSortRoutine {
    fn bind(
        &self,
        tensors: &SortTensors,
        blueprint: &UnitSortRoutineBlueprint,
        grid: &Grid,
    ) -> Result<SortBinding, Decline> {
        tensors.bind(&blueprint.partitioning, grid)
    }

    fn dispatch(
        &self,
        tensors: &SortTensors,
        binding: SortBinding,
        blueprint: UnitSortRoutineBlueprint,
        grid: Grid,
    ) {
        let item = tensors.problem().item;
        // SAFETY: every tensor is bound through the launcher, which masks the reads and writes of
        // the units past the last row, and the kernel indexes no buffer but through its tiles; it
        // holds no shared memory.
        unsafe {
            unit_sort_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                binding.input.arg(),
                binding.values.arg(),
                binding.indices.map(Bound::arg).into(),
                binding.launcher.partitioning_arg(),
                blueprint.microkernel,
                [item.element, item.index.unwrap_or(item.element)],
            );
        }
    }
}
