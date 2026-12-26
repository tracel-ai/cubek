//! Standalone launch harnesses for [`UnitMapMicrokernel`] and [`PlaneMapMicrokernel`]
//! coordinate-seeded pseudorandom generation component tests.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Grid};
use cubecl::tile::space::{CubeOrder, PlaneOrder, UnitCube};
use cubecl::tile::{
    Dimension, Launcher, Levels, Partitioning, Space, TileSpec, TileTensor, TileTensorLaunch,
};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::map::plane::{
    PlaneMapMicrokernel, PlaneMapMicrokernelSettings, PlaneMapWorkItem,
};
use cubek_microkernel::map::unit::{
    UnitMapMicrokernel, UnitMapMicrokernelSettings, UnitMapMode, UnitMapWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::operand::PrngDistribution;

/// The output's one dimension.
const VALUES: Dimension = Dimension(0);

/// Which map microkernel generates the work item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapGenerateMicrokernel {
    /// One unit's contiguous run, drawn line after line.
    Unit(UnitMapMicrokernel),
    /// One plane's run, every lane drawing one line of each row of a step.
    Plane(PlaneMapMicrokernel),
}

/// A generator microkernel ready to launch on `work_item_count` work items, each a run of
/// `run_line_count` lines, `width` values a line, into an output of `output_line_count` of them.
#[derive(Debug, Clone, Copy)]
pub struct MapGenerateLaunch {
    pub microkernel: MapGenerateMicrokernel,
    pub work_item_count: usize,
    pub run_line_count: usize,
    pub output_line_count: usize,
    pub width: usize,
    pub plane_width: usize,
    pub lines_per_draw: usize,
}

impl MapGenerateLaunch {
    /// `units` units' runs of `lines` lines each, `width` values a line, at `settings`, into an
    /// output `cut_line_count` lines shorter.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the device or microkernel declines `distribution` / `element`.
    pub fn unit(
        hw: &Hardware,
        settings: &UnitMapMicrokernelSettings,
        distribution: PrngDistribution,
        element: ElemType,
        [lines, width]: [usize; 2],
        units: usize,
        cut_line_count: usize,
    ) -> Result<Self, Decline> {
        let item = UnitMapWorkItem {
            mode: UnitMapMode::Generate(distribution),
            element,
        };
        let microkernel = UnitMapMicrokernel::best(hw, &item, settings)?;
        Ok(Self {
            microkernel: MapGenerateMicrokernel::Unit(microkernel),
            work_item_count: units,
            run_line_count: lines,
            output_line_count: units * lines - cut_line_count,
            width,
            plane_width: hw.dispatch_plane_size() as usize,
            lines_per_draw: microkernel.lines_per_draw_count(),
        })
    }

    /// One plane's run of `steps` steps at `settings`, `width` values a line, into an output
    /// `cut_line_count` lines shorter.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the device or microkernel declines `distribution` / `element`.
    pub fn plane(
        hw: &Hardware,
        settings: &PlaneMapMicrokernelSettings,
        distribution: PrngDistribution,
        element: ElemType,
        width: usize,
        steps: usize,
        cut_line_count: usize,
    ) -> Result<Self, Decline> {
        let item = PlaneMapWorkItem {
            distribution,
            element,
        };
        let microkernel = PlaneMapMicrokernel::best(hw, &item, settings)?;
        let plane_width = microkernel.dispatch_plane_size_count() as usize;
        let lines_per_draw = microkernel.lines_per_draw_count();
        let run_line_count = plane_width * steps * lines_per_draw;
        Ok(Self {
            microkernel: MapGenerateMicrokernel::Plane(microkernel),
            work_item_count: 1,
            run_line_count,
            output_line_count: run_line_count - cut_line_count,
            width,
            plane_width,
            lines_per_draw,
        })
    }

    /// Launches draws at `params` off `seeds` into `out` stored as `element`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the tile engine refuses the launch.
    pub fn launch(
        &self,
        client: &Client,
        out: TensorArg,
        element: ElemType,
        params: [f32; 2],
        seeds: [u32; 4],
    ) -> Result<(), Decline> {
        let space = Space::new(&[(VALUES, self.output_line_count * self.width)]);
        let levels = match self.microkernel {
            MapGenerateMicrokernel::Unit(_) => {
                Levels::leaf(&[(VALUES, self.run_line_count * self.width)]).launch_units(
                    &[VALUES],
                    UnitCube {
                        plane_unit_count: self.plane_width,
                        plane_count: 1,
                    },
                )
            }
            MapGenerateMicrokernel::Plane(_) => Levels::leaf(&[(VALUES, self.width)])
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
        // SAFETY: the output is bound through the launcher at its own extent, which masks any
        // writes past the output end, and neither microkernel indexes outside its tile.
        unsafe {
            match self.microkernel {
                MapGenerateMicrokernel::Unit(microkernel) => {
                    unit_map_generate_kernel::launch_unchecked(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        out,
                        launcher.partitioning_arg(),
                        params[0],
                        params[1],
                        seeds[0],
                        seeds[1],
                        seeds[2],
                        seeds[3],
                        microkernel,
                        element,
                    )
                }
                MapGenerateMicrokernel::Plane(microkernel) => {
                    plane_map_generate_kernel::launch_unchecked(
                        client,
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        out,
                        launcher.partitioning_arg(),
                        params[0],
                        params[1],
                        seeds[0],
                        seeds[1],
                        seeds[2],
                        seeds[3],
                        microkernel,
                        element,
                    )
                }
            }
        }
        Ok(())
    }
}

#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "standalone component test launch kernel for UnitMapMicrokernel::map_generate"
)]
#[cube(launch_unchecked)]
fn unit_map_generate_kernel<E: Numeric>(
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    param0: f32,
    param1: f32,
    seed0: u32,
    seed1: u32,
    seed2: u32,
    seed3: u32,
    #[comptime] microkernel: UnitMapMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let o = out.tile_mut(&partitioning);
    for unit in &partitioning {
        let mut run = o.at(&unit);
        microkernel.runtime().map_generate::<E>(
            &unit, &mut run, VALUES, param0, param1, seed0, seed1, seed2, seed3,
        );
    }
}

#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "standalone component test launch kernel for PlaneMapMicrokernel::map_generate"
)]
#[cube(launch_unchecked)]
fn plane_map_generate_kernel<E: Numeric>(
    out: &mut TileTensor<'_>,
    partitioning: Partitioning,
    param0: f32,
    param1: f32,
    seed0: u32,
    seed1: u32,
    seed2: u32,
    seed3: u32,
    #[comptime] microkernel: PlaneMapMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let o = out.tile_mut(&partitioning);
    for plane in &partitioning {
        microkernel.runtime().map_generate::<E>(
            &plane,
            &o.at(&plane),
            VALUES,
            param0,
            param1,
            seed0,
            seed1,
            seed2,
            seed3,
        );
    }
}
