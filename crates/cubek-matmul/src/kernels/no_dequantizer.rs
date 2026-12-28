//! Default crate-private [`TensorDequantizer`] declining framework dequantization.

use crate::kernels::tensor::PlainTensor;
use crate::kernels::{NO_FRAMEWORK_DEQUANTIZE, TensorDequantizer};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::MatmulOperand;

/// Default crate-private [`TensorDequantizer`] that declines every framework dequantization
/// request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoTensorDequantizer;

impl TensorDequantizer for NoTensorDequantizer {
    fn dequantize(&self, _: MatmulOperand, _: ElemType) -> Result<PlainTensor, Decline> {
        Err(NO_FRAMEWORK_DEQUANTIZE)
    }
}
