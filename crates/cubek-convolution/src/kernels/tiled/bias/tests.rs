use super::*;
use crate::kernels::tiled::B;
use crate::kernels::tiled::component_support::{
    CHANNELS, F32, bias_of_channel_count, biased, bound, launcher, plane_width, prefilled_out,
    tensor, test_shape, written,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::Decline;
use cubecl::tile::space::{CubeOrder, PlaneOrder};
use cubecl::tile::{Level, Levels, Space};
use cubek_test_utils::{HostData, ScopeChecker, Written};

/// Every plane of the launch adding the bias to its box of a prefilled output.
///
/// # Operands
///
/// - `bias`: one value for each output channel.
/// - `out`: the prefilled output, which the planes add the bias to.
/// - `partitioning`: how the planes lay over the output.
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
        wait_for_plane(comptime!(bias.is_some()));
        plane_bias_add::<EO>(&bias, &out, &plane);
    }
}

/// Every cube of the launch adding the bias to its box of a prefilled output.
///
/// # Operands
///
/// - `bias`: one value for each output channel.
/// - `out`: the prefilled output, which the cube's planes add the bias to.
/// - `partitioning`: how the cubes and planes lay over the output.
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
enum BiasAddCase {
    Plane,
    Cube(CubeStagedDrain),
}

/// A bias added to an output that held other values, over extents no plane's width divides.
struct BiasAddScopeChecker(BiasAddCase);

impl BiasAddScopeChecker {
    fn levels_for_plane_width(&self, plane_width: usize) -> Vec<Level> {
        let units: Vec<_> = [(CHANNELS, plane_width)]
            .into_iter()
            .filter(|&(_, units)| units > 1)
            .collect();
        let leaf = Levels::leaf(&[(B, 1), (CHANNELS, 1)]).units(&units);
        match self.0 {
            BiasAddCase::Plane => leaf
                .launch_planes(&[B, CHANNELS], PlaneOrder::new(&[], CubeOrder::RowMajor))
                .build(),
            BiasAddCase::Cube(_) => leaf.planes(&[(B, 2)]).cubes(&[CHANNELS, B]).build(),
        }
    }
}

impl ScopeChecker for BiasAddScopeChecker {
    type Case = ();

    fn launch(&self, client: &Client, _: &()) -> Result<Vec<Written>, Decline> {
        let plane_width = plane_width(client);
        let shape = test_shape(client);
        let space = Space::new(&[(B, shape.row_count), (CHANNELS, shape.channel_count)]);
        let partitioning =
            Partitioning::new(space.clone(), self.levels_for_plane_width(plane_width));
        let launcher = launcher(client, partitioning, &space, plane_width as u32)?;
        let cells = shape.row_count * shape.channel_count;
        let out = tensor(
            client,
            &[shape.row_count, shape.channel_count],
            prefilled_out(cells),
        );
        let bias = tensor(
            client,
            &[shape.channel_count],
            bias_of_channel_count(shape.channel_count),
        );
        let units = launcher.cube_dim().num_elems() as usize;
        let bias = Some(bound(&bias, &[CHANNELS], units));
        let out_arg = bound(&out, &[B, CHANNELS], units);
        // SAFETY: every operand is a tile bound through the launcher, which masks the
        // accesses a box reaches past its tensor; the kernel indexes no buffer but through
        // those tiles and holds no shared memory.
        unsafe {
            match self.0 {
                BiasAddCase::Plane => plane_bias_add_kernel::launch_unchecked(
                    launcher.client(),
                    launcher.cube_count(),
                    launcher.cube_dim(),
                    bias.into(),
                    out_arg,
                    launcher.partitioning_arg(),
                    vec![CHANNELS],
                    F32,
                ),
                BiasAddCase::Cube(drain) => cube_bias_add_kernel::launch_unchecked(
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
        let shape = test_shape(&client);
        let out = prefilled_out(shape.row_count * shape.channel_count);
        vec![biased(
            &out,
            shape,
            &bias_of_channel_count(shape.channel_count),
        )]
    }

    fn tolerance(&self, _: &()) -> f32 {
        1e-6
    }
}

/// Each plane adds a channel's value to every cell of its box in that channel.
#[test]
fn plane_bias_add_adds_each_channel_to_the_cells_of_a_plane() {
    BiasAddScopeChecker(BiasAddCase::Plane).check([()]);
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
        BiasAddScopeChecker(BiasAddCase::Cube(drain)).check([()]);
    }
}
