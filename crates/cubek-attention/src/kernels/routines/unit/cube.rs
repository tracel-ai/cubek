//! A flat cube of independent units capped to what the device spawns.

use core::num::NonZeroUsize;
use cubecl::tile::space::UnitCube;
use cubek_std::Hardware;
use cubek_std::routine::CubeResources;

/// A cube of independent units targeting `target_units`, capped at what `hw` spawns, with its
/// zero-shared-memory [`CubeResources`].
pub fn capped_unit_cube(hw: &Hardware, target_units: NonZeroUsize) -> (UnitCube, CubeResources) {
    let limits = &hw.properties.hardware;
    let plane_width = hw
        .dispatch_plane_size()
        .min(limits.max_units_per_cube)
        .min(limits.max_cube_dim.0)
        .max(1);
    let max_planes = (limits.max_units_per_cube / plane_width)
        .min(limits.max_cube_dim.1)
        .max(1) as usize;
    let cube = UnitCube {
        plane_unit_count: plane_width as usize,
        plane_count: target_units
            .get()
            .div_ceil(plane_width as usize)
            .min(max_planes),
    };
    let resources = CubeResources {
        plane_width,
        shared_memory: 0,
    };
    (cube, resources)
}
