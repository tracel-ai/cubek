//! The random microkernels on their work items: units' runs side by side, or one plane's, its
//! lanes interleaved, each value drawn into a contiguous output that may end before the runs do.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::{
    Dimension, Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::random::plane::{PlaneRandomMicrokernel, PlaneRandomMicrokernelSettings};
use cubek_microkernel::random::unit::{UnitRandomMicrokernel, UnitRandomMicrokernelSettings};
use cubek_microkernel::random::{Distribution, Seeds, SeedsLaunch};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

/// The launch argument of `D`'s parameters.
type Args<D> = <D as Distribution>::Args;

/// The output's one dimension.
const VALUES: Dimension = Dimension(0);

/// Which random microkernel draws the work item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RandomMicrokernel {
    /// One unit's run, drawn line after line.
    Unit(UnitRandomMicrokernel),
    /// One plane's run, every lane drawing one line of each row of a step.
    Plane(PlaneRandomMicrokernel),
}

/// A random microkernel ready to launch on `work_item_count` work items, each a run of
/// `run_line_count` lines, `width` values a line, into an output of `output_line_count` of them.
#[derive(Debug, Clone, Copy)]
pub struct RandomLaunch {
    pub microkernel: RandomMicrokernel,
    pub work_item_count: usize,
    pub run_line_count: usize,
    /// The output's lines: the runs', or fewer where the output's end cuts the last run short.
    pub output_line_count: usize,
    pub width: usize,
    /// Units a plane holds: the lanes of a plane's run.
    pub plane_width: usize,
    /// Output lines one draw writes.
    pub lines_per_draw: usize,
}

impl RandomLaunch {
    /// `units` units' runs of `lines` lines each, `width` values a line, at `settings`, of a
    /// distribution drawing `lines_per_draw` lines at a time, into an output `cut_line_count` lines
    /// shorter, a cube a plane of units: bound unchecked where it cuts none and the units fill
    /// whole cubes.
    ///
    /// # Errors
    ///
    /// Why the device runs no unit random microkernel.
    pub fn unit(
        hw: &Hardware,
        settings: &UnitRandomMicrokernelSettings,
        [lines, width]: [usize; 2],
        lines_per_draw: usize,
        units: usize,
        cut_line_count: usize,
    ) -> Result<Self, Decline> {
        let microkernel = UnitRandomMicrokernel::best(hw, &(), settings)?;
        Ok(Self {
            microkernel: RandomMicrokernel::Unit(microkernel),
            work_item_count: units,
            run_line_count: lines,
            output_line_count: units * lines - cut_line_count,
            width,
            plane_width: hw.dispatch_plane_size() as usize,
            lines_per_draw,
        })
    }

    /// One plane's run of `steps` steps at `settings`, `width` values a line, each step a row of a
    /// line a lane for each of the `lines_per_draw` lines of a draw, into an output
    /// `cut_line_count` lines shorter.
    ///
    /// # Errors
    ///
    /// Why the device runs no plane random microkernel.
    pub fn plane(
        hw: &Hardware,
        settings: &PlaneRandomMicrokernelSettings,
        width: usize,
        lines_per_draw: usize,
        steps: usize,
        cut_line_count: usize,
    ) -> Result<Self, Decline> {
        let microkernel = PlaneRandomMicrokernel::best(hw, &(), settings)?;
        let plane_width = hw.dispatch_plane_size() as usize;
        let run_line_count = plane_width * steps * lines_per_draw;
        Ok(Self {
            microkernel: RandomMicrokernel::Plane(microkernel),
            work_item_count: 1,
            run_line_count,
            output_line_count: run_line_count - cut_line_count,
            width,
            plane_width,
            lines_per_draw,
        })
    }

    /// Draws of `D` at `args` off `seeds` into `out`, the output's values of `element` in a row.
    ///
    /// # Errors
    ///
    /// Why the tile DSL cannot bind the launch.
    pub fn launch<D: Distribution>(
        &self,
        client: &Client,
        out: TensorArg,
        element: ElemType,
        args: <D::Args as LaunchArg>::RuntimeArg,
        seeds: SeedsLaunch,
    ) -> Result<(), Decline> {
        let space = Space::new(&[(VALUES, self.output_line_count * self.width)]);
        let levels = match self.microkernel {
            RandomMicrokernel::Unit(_) => {
                Levels::leaf(&[(VALUES, self.run_line_count * self.width)]).launch_units(
                    &[VALUES],
                    UnitCube {
                        plane_unit_count: self.plane_width,
                        plane_count: 1,
                    },
                )
            }
            RandomMicrokernel::Plane(_) => Levels::leaf(&[(VALUES, self.width)])
                .units(&[(VALUES, self.plane_width)])
                .walk(&[(VALUES, self.lines_per_draw)])
                .walk(&[(
                    VALUES,
                    self.run_line_count / self.plane_width / self.lines_per_draw,
                )])
                .launch_planes(
                    &[VALUES],
                    PlaneOrder::new(&[(VALUES, 1)], CubeOrder::RowMajor),
                ),
        };
        let partitioning = Partitioning::new(space.clone(), levels.build());
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: partitioning.cube_dim(self.plane_width as u32),
        };
        let launcher = Launcher::new(client, partitioning, &space, grid)?;
        let out = TileTensorLaunch::new(out, element, self.width, TileSpec::direct(&[VALUES]));
        // SAFETY: the output is bound through the launcher at its own extent, which masks the
        // writes of a run it cuts short, the microkernels write no line past their own tiles, and
        // the kernel indexes no buffer but through its tile; it holds no shared memory.
        unsafe {
            match self.microkernel {
                RandomMicrokernel::Unit(microkernel) => unit_random_kernel::launch_unchecked::<D>(
                    client,
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    out,
                    launcher.partitioning_arg(),
                    args,
                    seeds,
                    microkernel,
                    element,
                ),
                RandomMicrokernel::Plane(microkernel) => {
                    plane_random_kernel::launch_unchecked::<D>(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        out,
                        launcher.partitioning_arg(),
                        args,
                        seeds,
                        microkernel,
                        element,
                    )
                }
            }
        }
        Ok(())
    }
}

/// The units drawing their runs.
///
/// - `out`: the output, its values in a row.
/// - `partitioning`: every unit's run.
/// - `args`: the distribution's parameters.
/// - `seeds`: the generator's four seeds.
/// - `microkernel`: what the unit runs.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from the output at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn unit_random_kernel<D: Distribution, E: Numeric>(
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    args: Args<D>,
    seeds: Seeds,
    #[comptime] microkernel: UnitRandomMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let o = out.tile_mut(&partitioning);
    for unit in &partitioning {
        let mut run = o.at(&unit);
        microkernel
            .runtime()
            .random::<D, E>(&mut run, &args, &seeds);
    }
}

/// The one plane drawing its run.
///
/// - `out`: the output, its values in a row.
/// - `partitioning`: the one plane's run, its steps, their rows and a line a lane.
/// - `args`: the distribution's parameters.
/// - `seeds`: the generator's four seeds.
/// - `microkernel`: what the plane runs.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "the element is defined from the output at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn plane_random_kernel<D: Distribution, E: Numeric>(
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    args: Args<D>,
    seeds: Seeds,
    #[comptime] microkernel: PlaneRandomMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let o = out.tile_mut(&partitioning);
    for plane in &partitioning {
        microkernel
            .runtime()
            .random::<D, E>(&plane, &o.at(&plane), &args, &seeds);
    }
}
