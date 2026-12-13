use crate::kernels::tiled::{bias_tile, cube_bias_add};
use cubecl::tile::{Dimension, Partitioning, StageStorage, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeStagedMatmulResolved;

/// Every cube running the cube microkernel on its box of the output, walked as `walk` says, staging
/// a gathered input and an rhs held as `storage`, then adding the channel bias to the tiles its
/// planes wrote.
///
/// # Operands
///
/// - `input`: the gathered input, read through its projection.
/// - `rhs`: the weight, or the output gradient.
/// - `out`: the output, written by the cube's planes.
/// - `bias`: one value for each output channel, where the convolution has one.
/// - `partitioning`: how the cubes and planes lay over the output.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn cube_staged_conv_kernel<EA: Numeric, EL: Numeric, EO: Float>(
    input: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    bias: ComptimeOption<&TileTensor<'static>>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedMatmulResolved,
    #[comptime] storage: StageStorage,
    #[comptime] bias_dimensions: Vec<Dimension>,
    #[define(EA, EL, EO)] _elements: [ElemType; 3],
) {
    let input = input.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let out = out.tile_mut(&partitioning);
    let bias = bias.map(|bias| bias_tile::<EO>(bias, &partitioning, bias_dimensions));

    // No barrier between boxes: a box's ring meets the cube before its first fill, and the only
    // write before that meeting arms a barrier pair whose bytes are never freed, so no slot or
    // scratch of the box before, which take the freed stage bytes, lies in them.
    for cube in &partitioning {
        walk.runtime().matmul::<EA, Tile>(
            cube.walk(),
            &input.at(&cube),
            &rhs.at(&cube),
            &out,
            &cube,
            storage.clone(),
        );
        // Merged partials reach the output through the whole cube, so a plane reads back cells it
        // may not have written.
        cube_bias_add::<EO>(&bias, &out, &cube, walk.drain());
    }
}
