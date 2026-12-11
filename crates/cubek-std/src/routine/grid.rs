use crate::Hardware;
use crate::microkernel::{CubeFootprint, CubePlanes, KernelEstimate};
use crate::routine::{ADMITTED_PLAN_RUNS, Breakable, LaunchSettings};
use cubecl::CubeCount;
use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::Grid as LaunchGrid;
use cubecl::tile::{Launcher, Partitioning, Space};
use cubecl_environment::sync::{Arc, SyncOnceCell};

/// The cubes a launch spawns, the units each holds, and the shared memory each holds.
///
/// Beside a blueprint rather than inside it: it is read off the partitioning at the plane width
/// this device runs, so a blueprint replayed on another device spawns that device's grid.
#[derive(Debug, Clone)]
pub struct Grid {
    /// The cubes and their units, checked against the device as every family's launch is.
    pub launch: LaunchSettings,
    /// Bytes of shared memory one cube holds.
    pub shared_memory: usize,
    /// The launcher the first launch on this grid built, shared by its clones.
    launcher: SettledLauncher,
}

/// A grid's launcher, built by its first launch and cloned by every later one: it reads nothing
/// but the grid and the blueprint the grid was prepared beside, and building it settles the
/// partitioning over the problem's extents, which costs more host time than a small product.
#[derive(Clone, Default)]
struct SettledLauncher(Arc<SyncOnceCell<Result<Launcher, Decline>>>);

impl core::fmt::Debug for SettledLauncher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SettledLauncher")
    }
}

/// What one cube of a launch asks of the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeResources {
    /// Units in one plane: the cube's `x`.
    pub plane_width: u32,
    /// Bytes of shared memory one cube holds.
    pub shared_memory: usize,
}

impl Grid {
    /// The launcher a kernel compiled for the partitioning `settle` states runs on over the real
    /// extents of the space it states beside it, spawning this grid: the cubes a launch's own
    /// partitioning states, not ones cubek derives again. `settle` runs on the grid's first launch
    /// alone: every later one clones the launcher it built.
    ///
    /// # Assumptions
    ///
    /// - Every call on this grid and its clones states, through `settle`, the same partitioning
    ///   and the same space.
    /// - Neither `launch` nor `shared_memory` changes after the first launch on this grid or its
    ///   clones.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the device refuses the grid, which [`Grid::new`] already admitted
    /// for it.
    pub fn launcher(
        &self,
        client: &Client,
        settle: impl FnOnce() -> (Partitioning, Space),
    ) -> Result<Launcher, Decline> {
        self.launcher
            .0
            .get_or_init(|| {
                let (kernel, concrete) = settle();
                Launcher::new(
                    client,
                    kernel,
                    &concrete,
                    LaunchGrid::Stated {
                        cube_count: self.launch.cube_count.clone(),
                        cube_dim: self.launch.cube_dim,
                    },
                )
                .and_then(|launcher| launcher.holding_shared_bytes(self.shared_memory))
                .or_broken(ADMITTED_PLAN_RUNS)
            })
            .clone()
    }

    /// The grid `partitioning` distributes to on this device, each cube holding `cube`.
    ///
    /// # Errors
    ///
    /// A cube or a grid this device does not spawn, one that spawns nothing, or a cube holding
    /// more shared memory than the device gives one.
    pub fn new(
        hw: &Hardware,
        partitioning: &Partitioning,
        cube: CubeResources,
    ) -> Result<Self, Decline> {
        Self::with_cube_count(hw, partitioning, cube, partitioning.cube_count())
    }

    /// As [`new`](Self::new), spawning an explicit `cube_count` validated against `hw` instead of
    /// `partitioning.cube_count()` (for compact grids whose cubes route their own tiles).
    ///
    /// # Assumptions
    ///
    /// - The kernel launched on this grid routes its cubes within `cube_count` so every active
    ///   work item of `partitioning` is covered.
    ///
    /// # Guarantees
    ///
    /// - `launch.cube_count` and `launch.cube_dim` are validated against `hw`'s hardware limits,
    ///   and `shared_memory` does not exceed `hw.shared_memory_budget()`.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn with_cube_count(
        hw: &Hardware,
        partitioning: &Partitioning,
        cube: CubeResources,
        cube_count: CubeCount,
    ) -> Result<Self, Decline> {
        let launch = LaunchSettings {
            cube_dim: partitioning.cube_dim(cube.plane_width),
            cube_count,
            vectors: (),
        }
        .validate(hw)?;
        let available = hw.shared_memory_budget();
        if cube.shared_memory > available {
            return Err(Decline::SharedMemoryPastDevice {
                bytes: cube.shared_memory,
                most: available,
            });
        }
        Ok(Self {
            launch,
            shared_memory: cube.shared_memory,
            launcher: SettledLauncher::default(),
        })
    }

    /// Cubes the grid spawns; `None` where the count is only known at launch.
    pub fn cubes(&self) -> Option<u64> {
        match self.launch.cube_count {
            CubeCount::Static(x, y, z) => Some(u64::from(x) * u64::from(y) * u64::from(z)),
            CubeCount::Dynamic(_) => None,
        }
    }

    /// The planes of one cube.
    pub fn planes(&self) -> CubePlanes {
        CubePlanes {
            count: self.launch.cube_dim.y as usize,
            width: self.launch.cube_dim.x as usize,
        }
    }
}

impl From<&Grid> for KernelEstimate {
    /// The estimate of a kernel on `grid`, before any owner has set its part.
    fn from(grid: &Grid) -> Self {
        Self {
            cubes: grid.cubes(),
            cube: CubeFootprint {
                units: grid.launch.units_per_cube(),
                shared_memory: grid.shared_memory,
            },
            demand: None,
            staging: None,
            work: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices;
    use cubecl::tile::{Dimension, Levels};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    fn sample_partitioning() -> Partitioning {
        let space = Space::new(&[(M, 64), (N, 64)]);
        let levels = Levels::leaf(&[(M, 16), (N, 16)]).cubes(&[M, N]).build();
        Partitioning::new(space, levels)
    }

    #[test]
    fn with_cube_count_accepts_valid_override() {
        let hw = devices::rtx_pro_6000();
        let partitioning = sample_partitioning();
        let cube = CubeResources {
            plane_width: 32,
            shared_memory: 0,
        };
        let grid = Grid::with_cube_count(&hw, &partitioning, cube, CubeCount::Static(7, 2, 3))
            .expect("valid cube count should be accepted");
        assert_eq!(grid.cubes(), Some(42));
    }

    #[test]
    fn with_cube_count_declines_cube_count_past_device_limit() {
        let hw = devices::rtx_pro_6000();
        let partitioning = sample_partitioning();
        let cube = CubeResources {
            plane_width: 32,
            shared_memory: 0,
        };
        let (_, _, max_z) = hw.properties.hardware.max_cube_count;
        let decline = Grid::with_cube_count(
            &hw,
            &partitioning,
            cube,
            CubeCount::Static(1, 1, max_z.saturating_add(1)),
        )
        .expect_err("Z past max_cube_count should decline");
        assert!(!decline.is_broken(), "{decline:?}");
    }
}
