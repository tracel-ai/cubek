use crate::components::{ConvSetupError, ConvolutionOperation, global::args::RuntimeArgs};
use cubecl::prelude::*;
use cubek_matmul::{
    definition::AvailableVectorSizes,
    multi_level::{BatchMatmulRoutine as MatmulRoutine, args::MatmulArgs, definition::Blueprint},
};
use std::fmt::Display;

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

    /// Declines an operand whose strides this routine cannot read. Operands are never copied.
    fn check_layout(
        _binding: &TensorBinding,
        _dtype: ElemType,
        _operation: ConvolutionOperation,
    ) -> Result<(), ConvSetupError> {
        Ok(())
    }

    fn filter_vector_sizes(vector_sizes: AvailableVectorSizes) -> AvailableVectorSizes {
        vector_sizes
    }
}
