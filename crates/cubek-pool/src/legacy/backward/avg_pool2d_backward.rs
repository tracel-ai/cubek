use core::result::Result::Ok;

use super::super::{decompose_linear, shape_divmod};
use crate::definition::{AvgPoolOptions, PoolError};
use crate::legacy::accumulator_dtype;
use crate::legacy::forward::{Position, view4d};
use cubecl::{
    CubeDim, calculate_cube_count_elemwise,
    num_traits::Zero,
    prelude::{TensorBinding, *},
    std::{FastDivmod, tensor::ViewMut},
    tensor_vector_size_parallel,
};

/// The gradient sum, the tap and its divisor.
const LIVE_VECTORS: usize = 3;
#[derive(CubeLaunch, CubeType)]
pub(crate) struct PoolBackwardArgs {
    pub stride_0: i32,
    pub stride_1: i32,
    pub dilation_0: i32,
    pub dilation_1: i32,
    pub padding_0: i32,
    pub padding_1: i32,
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn avg_pool2d_backward_kernel<E: Numeric, EA: Numeric, N: Size>(
    grad: &Tensor<Vector<E, N>>,
    mut output: ViewMut<'_, Vector<E, N>, Position>,
    out_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    args: &PoolBackwardArgs,
    #[comptime] kernel_size_0: i32,
    #[comptime] kernel_size_1: i32,
    #[comptime] count_include_pad: bool,
    #[define(E)] _dtype: ElemType,
    #[define(EA)] _acc_dtype: ElemType,
) {
    if ABSOLUTE_POS >= working_units {
        terminate!();
    }

    let vector_size = grad.vector_size();

    let (batch, ih, iw, channel) =
        decompose_linear(ABSOLUTE_POS * output.vector_size(), &out_shape);

    let mut grad_acc = Vector::<EA, N>::zero();

    let (oh_start, oh_end, ow_start, ow_end) = loop_ranges(
        ih as i32,
        iw as i32,
        grad.shape(1) as u32,
        grad.shape(2) as u32,
        args,
        kernel_size_0,
        kernel_size_1,
    );

    let padding_0 = args.padding_0 as u32;
    let padding_1 = args.padding_1 as u32;
    let stride_0 = args.stride_0 as u32;
    let stride_1 = args.stride_1 as u32;
    let dilation_0 = args.dilation_0 as u32;
    let dilation_1 = args.dilation_1 as u32;
    let kernel_size_0 = comptime![kernel_size_0 as u32];
    let kernel_size_1 = comptime![kernel_size_1 as u32];
    let extent_0 = (kernel_size_0 - 1) * dilation_0 + 1;
    let extent_1 = (kernel_size_1 - 1) * dilation_1 + 1;

    let (_, out_h, out_w, _) = output.shape();
    let index_base = batch * grad.stride(0) + channel * grad.stride(3);
    let border_bottom = out_h as u32 + padding_0;
    let border_right = out_w as u32 + padding_1;
    let begin_h = ih as u32 + padding_0;
    let begin_w = iw as u32 + padding_1;

    for oh in oh_start..oh_end {
        let ih_start = oh * stride_0;
        let ih_end = clamp_max(ih_start + extent_0, border_bottom);

        if begin_h >= ih_start
            && begin_h < ih_end
            && (begin_h - ih_start).is_multiple_of(dilation_0)
        {
            for ow in ow_start..ow_end {
                let index =
                    index_base + oh as usize * grad.stride(1) + ow as usize * grad.stride(2);

                let iw_start = ow * stride_1;
                let iw_end = clamp_max(iw_start + extent_1, border_right);

                if begin_w >= iw_start
                    && begin_w < iw_end
                    && (begin_w - iw_start).is_multiple_of(dilation_1)
                {
                    if count_include_pad {
                        // Ceil-mode extensions lie outside the padded input.
                        let padded_h = clamp_max(
                            kernel_size_0,
                            (border_bottom + padding_0 - ih_start).div_ceil(dilation_0),
                        );
                        let padded_w = clamp_max(
                            kernel_size_1,
                            (border_right + padding_1 - iw_start).div_ceil(dilation_1),
                        );
                        grad_acc += Vector::<EA, N>::cast_from(grad[index / vector_size])
                            / Vector::cast_from(padded_h * padded_w);
                    } else {
                        let ih_diff = (ih_end - ih_start).div_ceil(dilation_0)
                            - padding_0.saturating_sub(ih_start).div_ceil(dilation_0);
                        let iw_diff = (iw_end - iw_start).div_ceil(dilation_1)
                            - padding_1.saturating_sub(iw_start).div_ceil(dilation_1);
                        let count = Vector::cast_from(ih_diff * iw_diff);
                        grad_acc += Vector::<EA, N>::cast_from(grad[index / vector_size]) / count;
                    }
                }
            }
        }
    }

    output.write((batch, ih, iw, channel), Vector::cast_from(grad_acc));
}

#[cube]
fn loop_ranges(
    ih: i32,
    iw: i32,
    grad_h: u32,
    grad_w: u32,
    args: &PoolBackwardArgs,
    #[comptime] kernel_size_0: i32,
    #[comptime] kernel_size_1: i32,
) -> (u32, u32, u32, u32) {
    let kms_0 = args.dilation_0 * (kernel_size_0 - 1) + 1 - args.stride_0;
    let kms_1 = args.dilation_1 * (kernel_size_1 - 1) + 1 - args.stride_1;

    let oh_start = clamp_min((ih + args.padding_0 - kms_0) / args.stride_0, 0) as u32;
    let ow_start = clamp_min((iw + args.padding_1 - kms_1) / args.stride_1, 0) as u32;
    let oh_end = clamp_max(((ih + args.padding_0) / args.stride_0) as u32 + 1, grad_h);
    let ow_end = clamp_max(((iw + args.padding_1) / args.stride_1) as u32 + 1, grad_w);

    (oh_start, oh_end, ow_start, ow_end)
}

pub(crate) fn avg_pool2d_backward_launch(
    client: &Client,
    input: TensorBinding,
    out_grad: TensorBinding,
    output: TensorBinding,
    options: AvgPoolOptions<2>,
    dtype: ElemType,
) -> Result<(), PoolError> {
    super::super::validate_dilation(&options.dilation)?;

    let acc_dtype = accumulator_dtype(dtype);
    let vector_size = tensor_vector_size_parallel(
        client
            .properties()
            .vector_sizes_in_registers(acc_dtype.size(), LIVE_VECTORS),
        &input.shape,
        &input.strides,
        input.shape.len() - 1,
    );

    let working_units = output.shape.iter().product::<usize>() / vector_size as usize;
    let cube_dim = CubeDim::new(client, working_units);
    let cube_count = calculate_cube_count_elemwise(client, working_units, cube_dim);

    let address_type = input
        .required_address_type(dtype.size())
        .max(output.required_address_type(dtype.size()));

    unsafe {
        avg_pool2d_backward_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            vector_size,
            out_grad.into_tensor_arg(),
            view4d(output.clone(), vector_size),
            shape_divmod(&output),
            working_units,
            PoolBackwardArgsLaunch::new(
                options.window.stride[0] as i32,
                options.window.stride[1] as i32,
                options.dilation[0] as i32,
                options.dilation[1] as i32,
                options.window.padding[0] as i32,
                options.window.padding[1] as i32,
            ),
            options.window.kernel_size[0] as i32,
            options.window.kernel_size[1] as i32,
            options.count_include_pad,
            dtype,
            acc_dtype,
        )
    };

    Ok(())
}
