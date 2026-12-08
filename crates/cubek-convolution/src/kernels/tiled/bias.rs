use super::CO;
use cubecl::tile::procedural::{MemoryValues, Procedural};
use cubecl::tile::{Dimension, Partitioning, Region, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeStagedDrain;

/// The values of a [`ConvBias::PerChannel`](super::ConvBias) read by output channel, where a
/// plane adds them to the cells it wrote.
#[derive(CubeType)]
pub struct BiasTile {
    pub values: Tile,
}

#[cube]
impl BiasTile {
    pub fn new<EO: Float>(
        bias: &TileTensor<'_>,
        partitioning: &Partitioning,
        #[comptime] dimensions: Vec<Dimension>,
    ) -> Self {
        let values = bias.tile(partitioning).values();
        let space = comptime!(partitioning.space().subspace(&dimensions));
        BiasTile {
            values: Procedural::new::<EO, MemoryValues>(space, values).tile_in::<EO>(partitioning),
        }
    }
}

/// Waits for the whole cube, storage memory included, where there is a bias, before planes read
/// back an output the cube wrote together.
#[cube]
pub fn wait_for_cube(bias: &ComptimeOption<BiasTile>) {
    #[comptime]
    match bias {
        ComptimeOption::Some(_) => sync_storage(),
        ComptimeOption::None => {}
    }
}

/// Waits for the plane, storage memory included, where there is a bias, before it reads back the
/// output cells its units wrote. Every plane reaches it, inside the output or not.
#[cube]
pub fn wait_for_plane(bias: &ComptimeOption<BiasTile>) {
    #[comptime]
    match bias {
        ComptimeOption::Some(_) => sync_plane_storage(),
        ComptimeOption::None => {}
    }
}

/// Adds `bias`, where there is one, to the cells of `out` in `plane`'s window, once every one of
/// them is written: the sum is finished, partials merged, before a channel's value joins it.
///
/// # Assumptions
///
/// Every cell of `out` in `plane` is written and visible to the plane: the caller waited.
#[cube]
pub fn plane_bias_add<EO: Float>(bias: &ComptimeOption<BiasTile>, out: &Tile, plane: &Region) {
    #[comptime]
    match bias {
        ComptimeOption::Some(bias) => {
            out.at(plane)
                .along(CO)
                .scale_add::<EO>(EO::from_int(1), &bias.values.at(plane));
        }
        ComptimeOption::None => {}
    }
}

/// Adds `bias` to every plane of `cube`, once the cube's output is written: the planes read back
/// cells the cube merged, unless every plane drained its own (`drain`).
#[cube]
pub fn cube_bias_add<EO: Float>(
    bias: &ComptimeOption<BiasTile>,
    out: &Tile,
    cube: &Region,
    #[comptime] drain: CubeStagedDrain,
) {
    if comptime!(drain != CubeStagedDrain::EachPlane) {
        wait_for_cube(bias);
    }
    for plane in cube.planes() {
        wait_for_plane(bias);
        plane_bias_add::<EO>(bias, out, &plane);
    }
}
