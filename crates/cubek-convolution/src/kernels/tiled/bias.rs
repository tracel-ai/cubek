use super::CO;
use cubecl::tile::procedural::{MemoryValues, Procedural};
use cubecl::tile::{Dimension, Partitioning, Region, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeStagedDrain;

/// The values of a [`ConvBias::PerChannel`](super::ConvBias) read by output channel, as the one
/// Tile a plane adds to the cells it wrote.
#[cube]
pub fn bias_tile<EO: Float>(
    bias: &TileTensor<'_>,
    partitioning: &Partitioning,
    #[comptime] dimensions: Vec<Dimension>,
) -> Tile {
    let values = bias.tile(partitioning).values();
    let space = comptime!(partitioning.space().subspace(&dimensions));
    Procedural::new::<EO, MemoryValues>(space, values).tile_in::<EO>(partitioning)
}

/// Waits for the whole cube, storage memory included, where there is a bias, before planes read
/// back an output the cube wrote together.
#[cube]
fn wait_for_cube(#[comptime] has_bias: bool) {
    if comptime!(has_bias) {
        sync_storage();
    }
}

/// Waits for the plane, storage memory included, where there is a bias, before it reads back the
/// output cells its units wrote. Every plane reaches it, inside the output or not.
#[cube]
pub fn wait_for_plane(#[comptime] has_bias: bool) {
    if comptime!(has_bias) {
        sync_plane_storage();
    }
}

/// Adds `bias`, where there is one, to the cells of `out` in `plane`'s window, once every one of
/// them is written: the sum is finished, partials merged, before a channel's value joins it.
///
/// # Assumptions
///
/// Every cell of `out` in `plane` is written and visible to the plane: the caller waited.
#[cube]
pub fn plane_bias_add<EO: Float>(bias: &ComptimeOption<Tile>, out: &Tile, plane: &Region) {
    #[comptime]
    match bias {
        ComptimeOption::Some(bias) => {
            out.at(plane)
                .along(CO)
                .scale_add::<EO>(EO::from_int(1), &bias.at(plane));
        }
        ComptimeOption::None => {}
    }
}

/// [`plane_bias_add`] where `inside`: a plane whose box starts past the output has nothing to add
/// to.
///
/// # Assumptions
///
/// As [`plane_bias_add`], where `inside`.
#[cube]
pub fn plane_bias_add_inside<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    plane: &Region,
    inside: bool,
) {
    #[comptime]
    match bias {
        ComptimeOption::Some(_) => plane_bias_add_where::<EO>(bias, out, plane, inside),
        ComptimeOption::None => {}
    }
}

/// [`plane_bias_add`] where `inside` holds at run time.
#[cube]
fn plane_bias_add_where<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    plane: &Region,
    inside: bool,
) {
    if inside {
        plane_bias_add::<EO>(bias, out, plane);
    }
}

/// Adds `bias` to every plane of `cube`, once the cube's output is written: the planes read back
/// cells the cube merged, unless every plane drained its own (`drain`).
#[cube]
pub fn cube_bias_add<EO: Float>(
    bias: &ComptimeOption<Tile>,
    out: &Tile,
    cube: &Region,
    #[comptime] drain: CubeStagedDrain,
) {
    if comptime!(drain != CubeStagedDrain::EachPlane) {
        wait_for_cube(comptime!(bias.is_some()));
    }
    for plane in cube.planes() {
        wait_for_plane(comptime!(bias.is_some()));
        plane_bias_add::<EO>(bias, out, &plane);
    }
}

#[cfg(test)]
mod tests;
