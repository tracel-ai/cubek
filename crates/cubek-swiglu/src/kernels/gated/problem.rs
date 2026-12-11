//! The problem a gated product solves ([`GatedProductProblem`]).

use crate::kernels::GatedSink;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_matmul::kernels::MatmulRoutineProblem;
use cubek_std::routine::EstimatedProblem;

/// `out[m, j] = silu((lhs · w)[m, 0, j]) · (lhs · w)[m, 1, j]`, over a weight `w` whose columns
/// hold a gate and an up in pairs: the product's problem, stated in its roles, how the half
/// it writes lies, and whether the sink records `amax`.
#[derive(Debug, Clone, PartialEq)]
pub struct GatedProductProblem {
    /// The product of the activation and the weight, its `n` one role's columns.
    pub product: MatmulRoutineProblem,
    /// The alignment of the half's buffer in elements, over its rows and its columns.
    pub half_alignment: ElemAlignment,
    /// Bytes the half's view starts past its buffer's own start.
    pub half_start_bytes: u64,
    /// What the destination computes while writing `half`.
    pub sink: GatedSink,
}

impl GatedProductProblem {
    /// The operations gating one element of the half costs: the negation, the exponential, the
    /// sum, the division and the product.
    const GATING_OPERATIONS: usize = 5;
    /// Operations per element for fused SwiGLU + NVFP4 quantization.
    const NVFP4_GATING_OPERATIONS: usize = 8;
}

impl EstimatedProblem for GatedProductProblem {
    /// The product of every role, each multiply-add two operations, the weight read whole and
    /// the activation once; and the half written once (or packed NVFP4 words and block scales for
    /// NVFP4 sinks). The gate|up product is neither written nor read back.
    fn demand(&self) -> Work {
        let product = &self.product;
        let roles = product.roles.count();
        let one_role = product.demand();
        let weight_role = product.inputs.rhs.bytes(product.k * product.n);
        let elements = product.stated_rows * product.n;
        if self.sink.is_nvfp4() {
            let out_bytes = elements / 2 + elements / 16;
            let plain_out_bytes = elements * product.elements.out.size();
            Work {
                compute_ops: roles * one_role.compute_ops
                    + Self::NVFP4_GATING_OPERATIONS * elements,
                bytes: one_role.bytes - plain_out_bytes + out_bytes + (roles - 1) * weight_role,
            }
        } else {
            Work {
                compute_ops: roles * one_role.compute_ops + Self::GATING_OPERATIONS * elements,
                bytes: one_role.bytes + (roles - 1) * weight_role,
            }
        }
    }
}
