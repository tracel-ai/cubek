use crate::{
    components::{ConvolutionOperation, global::args::RuntimeArgs},
    kernels::tiled::ConvDecline,
};
use cubecl::{prelude::*, tile::launch::Decline};
use cubek_matmul::{
    definition::AvailableVectorSizes,
    multi_level::{
        BatchMatmulRoutine as MatmulRoutine,
        args::MatmulArgs,
        components::global::read::{async_barrier::AsyncCopy, sync::Synchronous},
        definition::Blueprint,
    },
};
use cubek_microkernel::matmul::MatmulOperand;
use std::fmt::Display;

/// Specifications for a convolution routine.
///
/// A `Routine` is the convolution-side counterpart of `cubek_matmul::routine::Routine`:
/// it pairs a per-operation matmul routine with the metadata needed to wire the
/// kernel up (input args, layout checks, vector-size filtering).
///
/// `Blueprint` and `Strategy` are surfaced as direct associated types so callers
/// don't have to reach through `MatmulRoutine` to bound them.
pub trait Routine {
    type Blueprint: Blueprint;
    type Strategy: Default + Display + Clone;

    type MatmulRoutine: MatmulRoutine<RuntimeArgs, Blueprint = Self::Blueprint, Strategy = Self::Strategy>;
    type Args: MatmulArgs<Config = RuntimeArgs>;

    /// Whether this routine reads `operand` as laid out in `binding`, a `dtype` operand of
    /// `operation`. A routine never copies an operand: it reads it through its strides or declines.
    ///
    /// # Errors
    ///
    /// A [`Decline`] naming the layout the routine cannot read. The default reads every layout.
    fn check_layout(
        _operand: MatmulOperand,
        _binding: &TensorBinding,
        _dtype: ElemType,
        _operation: ConvolutionOperation,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn filter_vector_sizes(vector_sizes: AvailableVectorSizes) -> AvailableVectorSizes {
        vector_sizes
    }
}

/// A sync strategy that says whether it reads a strided channel axis.
pub trait ChannelStrideReader {
    /// # Errors
    ///
    /// [`ConvDecline::ChannelStrided`] when the strategy cannot read a channel axis of `binding`.
    fn check_channel_stride(binding: &TensorBinding) -> Result<(), Decline>;
}

impl ChannelStrideReader for Synchronous {
    fn check_channel_stride(_binding: &TensorBinding) -> Result<(), Decline> {
        Ok(())
    }
}

impl ChannelStrideReader for AsyncCopy {
    fn check_channel_stride(binding: &TensorBinding) -> Result<(), Decline> {
        match binding.strides.last() {
            Some(1) | None => Ok(()),
            Some(_) => Err(ConvDecline::ChannelStrided.into()),
        }
    }
}
