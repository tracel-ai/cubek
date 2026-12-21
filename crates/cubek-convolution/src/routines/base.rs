use crate::components::{ConvolutionOperation, global::args::RuntimeArgs};
use cubecl::{
    prelude::*,
    std::tensor::{into_contiguous_pitched, is_contiguous_pitched},
};
use cubek_matmul::{
    definition::AvailableVectorSizes,
    multi_level::{BatchMatmulRoutine as MatmulRoutine, args::MatmulArgs, definition::Blueprint},
};
use cubek_std::InputBinding;
use std::fmt::Display;

use super::copy::{CopyLayout, Refusal};

/// Specifications for a convolution routine.
///
/// A `Routine` is the convolution-side counterpart of `cubek_matmul::routine::Routine`:
/// it pairs a per-operation matmul routine with the metadata needed to wire the
/// kernel up (input args, optional layout fixups, vector-size filtering).
///
/// `Blueprint` and `Strategy` are surfaced as direct associated types so callers
/// don't have to reach through `MatmulRoutine` to bound them.
pub trait Routine {
    type Blueprint: Blueprint;
    type Strategy: Default + Display + Clone;

    type MatmulRoutine: MatmulRoutine<RuntimeArgs, Blueprint = Self::Blueprint, Strategy = Self::Strategy>;
    type Args: MatmulArgs<Config = RuntimeArgs>;

    /// Whether `handle` has to be copied into a pitched contiguous layout before the kernel reads
    /// it: by default, when its innermost axis is strided.
    fn needs_copy(
        handle: &TensorBinding,
        _dtype: ElemType,
        _operation: ConvolutionOperation,
    ) -> bool {
        !has_valid_layout(handle)
    }

    fn correct_layout(
        client: &Client,
        handle: TensorBinding,
        dtype: ElemType,
        operation: ConvolutionOperation,
    ) -> Result<TensorBinding, LaunchError> {
        Ok(match Self::needs_copy(&handle, dtype, operation) {
            true => into_contiguous_pitched(client, handle, dtype).binding(),
            false => handle,
        })
    }

    fn filter_vector_sizes(vector_sizes: AvailableVectorSizes) -> AvailableVectorSizes {
        vector_sizes
    }

    /// `operand` as a copy of it would lie in `layout`, or as it is where it is not copied.
    fn copied_as(
        mut operand: InputBinding,
        dtype: ElemType,
        operation: ConvolutionOperation,
        layout: CopyLayout,
    ) -> InputBinding {
        let copied = Self::needs_copy(operand.data(), dtype, operation);
        let strides = layout.strides(&operand.data().shape, dtype.size());
        match copied {
            true => operand.data_mut().strides = strides,
            false => {}
        }
        operand
    }

    /// Declines with the first decline of `select` unless it serves the operands under some layout
    /// their copies may take ([`CopyLayout::ALL`]), the copy not being made. Always `Ok` where no
    /// operand is copied.
    fn refused_before_copy(
        operands: [(&InputBinding, ElemType); 2],
        operation: ConvolutionOperation,
        select: impl Fn([InputBinding; 2]) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        let copied = operands
            .iter()
            .any(|(operand, dtype)| Self::needs_copy(operand.data(), *dtype, operation));
        let mut first = None;
        for layout in CopyLayout::ALL.into_iter().filter(|_| copied) {
            let laid = operands
                .map(|(operand, dtype)| Self::copied_as(operand.clone(), dtype, operation, layout));
            match select(laid) {
                Ok(()) => return Ok(()),
                Err(declined) => {
                    first.get_or_insert(declined);
                }
            }
        }
        first.map_or(Ok(()), Err)
    }
}

fn has_valid_layout(binding: &TensorBinding) -> bool {
    let rank = binding.shape.len();
    let dim_c = rank - 1;
    binding.strides[dim_c] == 1
}

const TMA_STRIDE_ALIGN: usize = 16;

pub(crate) fn has_valid_layout_tma(
    binding: &TensorBinding,
    dtype: ElemType,
    operation: ConvolutionOperation,
) -> bool {
    let stride_align = TMA_STRIDE_ALIGN / dtype.size();
    let rank = binding.shape.len();
    let dim_c = rank - 1;

    let aligned = binding.strides[..dim_c]
        .iter()
        .all(|stride| stride % stride_align == 0);

    let valid_layout = binding.strides[dim_c] == 1;

    let is_valid_wgrad = if operation == ConvolutionOperation::BackwardWeight {
        is_contiguous_pitched(&binding.shape, &binding.strides)
    } else {
        true
    };

    valid_layout && aligned && is_valid_wgrad
}
