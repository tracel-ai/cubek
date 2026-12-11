//! Framework dequantization role trait for packed operands that no tiled kernel reads directly.

use crate::kernels::tensor::PlainTensor;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::MatmulOperand;

/// Declined when a packed input requires external framework dequantization and none was supplied.
pub const NO_FRAMEWORK_DEQUANTIZE: Decline = Decline::Unserved {
    why: "no framework dequantizer was supplied for this packed input",
};

/// External framework dequantization hook passed at call time to matmul operations that may fall
/// back to decoding unsupported quantized schemes before contracting.
pub trait TensorDequantizer {
    /// Materializes `operand` into a plain float tensor of `out_elem`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `operand` cannot be dequantized by the framework.
    fn dequantize(
        &self,
        operand: MatmulOperand,
        out_elem: ElemType,
    ) -> Result<PlainTensor, Decline>;
}

/// Default [`TensorDequantizer`] that declines every framework dequantization request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoDequantizer;

impl TensorDequantizer for NoDequantizer {
    fn dequantize(&self, _: MatmulOperand, _: ElemType) -> Result<PlainTensor, Decline> {
        Err(NO_FRAMEWORK_DEQUANTIZE)
    }
}
