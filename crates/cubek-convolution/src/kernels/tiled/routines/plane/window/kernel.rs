use crate::kernels::tiled::{
    B, ConvEpilogue, bias_tile, plane_bias_add_inside, plane_epilogue, plane_inside,
    wait_for_plane,
};
use cubecl::tile::{Dimension, Partitioning, Region, SoftwareMatmul, Tile, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::plane::plane_window_microkernel;

/// Every plane of the launch, each of its units contracting its block of the output against the
/// gathered input and the rhs, read straight from global memory. The block is written as a memory
/// window, whose leaf walks every contracted dimension itself: a register accumulator cannot step a
/// gathered operand. A plane whose box starts past the output on any bounded dimension contracts
/// nothing. A bias is added to a plane's box once its units are done.
///
/// # Operands
///
/// - `input`: the gathered input, read through its projection.
/// - `rhs`: the weight, or the output gradient.
/// - `out`: the output, written by the units' blocks.
/// - `bias`: one value for each output channel, where the convolution has one.
/// - `partitioning`: how the planes and units lay over the output.
/// - `extents`: the extent of each `bounded` dimension.
/// - `out_lines`, `epilogue_input`, `epilogue_bias`, `gate`: the output, the input, the bias and
///   the gate as lines of `M` channels, read by the `epilogue` where there is one, over `rows`
///   output rows a batch and `channels` channels.
#[allow(
    clippy::extra_unused_type_parameters,
    clippy::too_many_arguments,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
pub fn plane_window_conv_kernel<EA: Numeric, EL: Numeric, EO: Float, M: Size>(
    input: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    bias: ComptimeOption<&TileTensor<'static>>,
    out_lines: &mut Tensor<Vector<EO, M>>,
    epilogue_input: &Tensor<Vector<EL, M>>,
    epilogue_bias: ComptimeOption<&Tensor<Vector<EO, M>>>,
    gate: ComptimeOption<&Tensor<Vector<EO, M>>>,
    scale: f32,
    rows: usize,
    channels: usize,
    partitioning: Partitioning,
    #[comptime] block: SoftwareMatmul,
    #[comptime] bounded: Vec<Dimension>,
    #[comptime] bias_dimensions: Vec<Dimension>,
    #[comptime] epilogue: Option<ConvEpilogue>,
    #[comptime] unit_rows: usize,
    #[comptime] epilogue_lines: usize,
    extents: Sequence<usize>,
    #[define(EA, EL, EO)] _elements: [ElemType; 3],
) {
    let input = input.tile(&partitioning);
    let rhs = rhs.tile(&partitioning);
    let out = out.tile_mut(&partitioning);
    let bias = bias.map(|bias| bias_tile::<EO>(bias, &partitioning, bias_dimensions));

    for plane in &partitioning {
        plane_bounded_window_microkernel::<EO>(
            &plane,
            &input,
            &rhs,
            &out,
            &bias,
            block,
            bounded.clone(),
            &extents,
        );
        if comptime!(epilogue.is_some()) {
            if plane_inside(&plane, bounded.clone(), &extents) {
                plane_epilogue::<EL, EO, M>(
                    &plane,
                    out_lines,
                    epilogue_input,
                    &epilogue_bias,
                    &gate,
                    scale,
                    plane.origin(B) * rows,
                    rows,
                    channels,
                    comptime!(epilogue.unwrap_or_default()),
                    unit_rows,
                    epilogue_lines,
                );
            }
        }
    }
}

/// One plane of the launch: each of its units contracts its block of the output, unless the plane's
/// box starts past the output on a `bounded` dimension (its `extents`), where it owns nothing; then
/// the bias joins the cells the plane wrote.
#[allow(
    clippy::needless_range_loop,
    reason = "the index also reads the extents, a runtime sequence"
)]
#[cube]
pub fn plane_bounded_window_microkernel<EO: Float>(
    plane: &Region,
    input: &Tile,
    rhs: &Tile,
    out: &Tile,
    bias: &ComptimeOption<Tile>,
    #[comptime] block: SoftwareMatmul,
    #[comptime] bounded: Vec<Dimension>,
    extents: &Sequence<usize>,
) {
    let mut inside = true;
    #[unroll]
    for i in 0..bounded.len() {
        let dimension = comptime!(bounded[i]);
        inside = inside && plane.origin(dimension) < *extents.index(i);
    }
    if inside {
        plane_window_microkernel(
            plane.clone(),
            input,
            ComptimeOption::new_None(),
            ComptimeOption::new_None(),
            rhs,
            out,
            block,
        );
    }
    wait_for_plane(comptime!(bias.is_some()));
    plane_bias_add_inside::<EO>(bias, out, plane, inside);
}

#[cfg(test)]
mod tests;
