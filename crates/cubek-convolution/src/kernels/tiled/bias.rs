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
pub fn wait_for_cube(bias: &ComptimeOption<Tile>) {
    #[comptime]
    match bias {
        ComptimeOption::Some(_) => sync_storage(),
        ComptimeOption::None => {}
    }
}

/// Waits for the plane, storage memory included, where there is a bias, before it reads back the
/// output cells its units wrote. Every plane reaches it, inside the output or not.
#[cube]
pub fn wait_for_plane(bias: &ComptimeOption<Tile>) {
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
        wait_for_cube(bias);
    }
    for plane in cube.planes() {
        wait_for_plane(bias);
        plane_bias_add::<EO>(bias, out, &plane);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tiled::B;
    use crate::kernels::tiled::component_support::{
        CHANNELS, F32, OutputShape, bias_values, biased, bound, launcher, tensor, values, written,
    };
    use core::num::NonZeroUsize;
    use cubecl::tile::launch::Decline;
    use cubecl::tile::space::{CubeOrder, PlaneOrder};
    use cubecl::tile::{Level, Levels, Space};
    use cubek_std::Hardware;
    use cubek_test_utils::{HostData, ScopeChecker, Written};

    /// Every plane of the launch adding the bias to its box of a prefilled output.
    #[cube(launch_unchecked)]
    fn plane_bias_add_kernel<EO: Float>(
        bias: ComptimeOption<&TileTensor<'static>>,
        out: &mut TileTensor<'_>,
        partitioning: Partitioning,
        #[comptime] bias_dimensions: Vec<Dimension>,
        #[define(EO)] _element: ElemType,
    ) {
        let out = out.tile_mut(&partitioning);
        let bias = bias.map(|bias| bias_tile::<EO>(bias, &partitioning, bias_dimensions));
        for plane in &partitioning {
            wait_for_plane(&bias);
            plane_bias_add::<EO>(&bias, &out, &plane);
        }
    }

    /// Every cube of the launch adding the bias to its box of a prefilled output.
    #[cube(launch_unchecked)]
    fn cube_bias_add_kernel<EO: Float>(
        bias: ComptimeOption<&TileTensor<'static>>,
        out: &mut TileTensor<'_>,
        partitioning: Partitioning,
        #[comptime] bias_dimensions: Vec<Dimension>,
        #[comptime] drain: CubeStagedDrain,
        #[define(EO)] _element: ElemType,
    ) {
        let out = out.tile_mut(&partitioning);
        let bias = bias.map(|bias| bias_tile::<EO>(bias, &partitioning, bias_dimensions));
        for cube in &partitioning {
            cube_bias_add::<EO>(&bias, &out, &cube, drain);
        }
    }

    /// Where the planes of a launch lie, and what the cube drains its output with.
    #[derive(Debug, Clone, Copy)]
    enum Scope {
        Plane,
        Cube(CubeStagedDrain),
    }

    /// A bias added to an output that held other values, over extents no plane's width divides.
    struct BiasAdd(Scope);

    impl BiasAdd {
        fn levels(&self, plane_width: usize) -> Vec<Level> {
            let units: Vec<_> = [(CHANNELS, plane_width)]
                .into_iter()
                .filter(|&(_, units)| units > 1)
                .collect();
            let leaf = Levels::leaf(&[(B, 1), (CHANNELS, 1)]).units(&units);
            match self.0 {
                Scope::Plane => leaf
                    .launch_planes(&[B, CHANNELS], PlaneOrder::new(&[], CubeOrder::RowMajor))
                    .build(),
                Scope::Cube(_) => leaf.planes(&[(B, 2)]).cubes(&[CHANNELS, B]).build(),
            }
        }
    }

    impl ScopeChecker for BiasAdd {
        type Case = ();

        fn launch(&self, client: &Client, _: &()) -> Result<Vec<Written>, Decline> {
            let plane_width = Hardware::from_client(client).dispatch_plane_size() as usize;
            let shape = OutputShape::overhanging(plane_width);
            let space = Space::new(&[(B, shape.row_count), (CHANNELS, shape.channel_count)]);
            let partitioning = Partitioning::new(space.clone(), self.levels(plane_width));
            let launcher = launcher(client, partitioning, &space, plane_width as u32)?;
            let cells = shape.row_count * shape.channel_count;
            let out = tensor(
                client,
                &[shape.row_count, shape.channel_count],
                values(cells, 11, 3.0),
            );
            let bias = tensor(
                client,
                &[shape.channel_count],
                bias_values(shape.channel_count),
            );
            let units = launcher.cube_dim().num_elems() as usize;
            let bias = Some(bound(&bias, &[CHANNELS], units));
            let out_arg = bound(&out, &[B, CHANNELS], units);
            // SAFETY: every operand is a tile bound through the launcher, which masks the
            // accesses a box reaches past its tensor; the kernel indexes no buffer but through
            // those tiles and holds no shared memory.
            unsafe {
                match self.0 {
                    Scope::Plane => plane_bias_add_kernel::launch_unchecked(
                        launcher.client(),
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        bias.into(),
                        out_arg,
                        launcher.partitioning_arg(),
                        vec![CHANNELS],
                        F32,
                    ),
                    Scope::Cube(drain) => cube_bias_add_kernel::launch_unchecked(
                        launcher.client(),
                        launcher.cube_count(),
                        launcher.cube_dim(),
                        bias.into(),
                        out_arg,
                        launcher.partitioning_arg(),
                        vec![CHANNELS],
                        drain,
                        F32,
                    ),
                }
            }
            Ok(written(out))
        }

        fn reference(&self, _: &()) -> Vec<HostData> {
            let client = cubecl::test_device().client();
            let plane_width = Hardware::from_client(&client).dispatch_plane_size() as usize;
            let shape = OutputShape::overhanging(plane_width);
            let out = values(shape.row_count * shape.channel_count, 11, 3.0);
            vec![biased(&out, shape, &bias_values(shape.channel_count))]
        }

        fn tolerance(&self, _: &()) -> f32 {
            1e-6
        }
    }

    /// Each plane adds a channel's value to every cell of its box in that channel.
    #[test]
    fn plane_bias_add_adds_each_channel_to_the_cells_of_a_plane() {
        BiasAdd(Scope::Plane).check([()]);
    }

    /// The cube's planes add the bias to an output already written, and the cube's extra wait that
    /// a merged drain asks for leaves the sum right. The output holds no partials, so what a merge
    /// does is not checked here.
    #[test]
    fn cube_bias_add_adds_each_channel_to_the_cells_of_a_cube() {
        let merged = CubeStagedDrain::Merged {
            along: B,
            planes: NonZeroUsize::new(2).expect("two planes"),
        };
        for drain in [CubeStagedDrain::EachPlane, merged] {
            BiasAdd(Scope::Cube(drain)).check([()]);
        }
    }
}
