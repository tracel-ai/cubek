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
}

impl EstimatedProblem for GatedProductProblem {
    /// The product of every role, each multiply-add two operations, the weight read whole and
    /// the activation once; and the half written once, gated at five operations an element. The
    /// gate|up product is neither written nor read back.
    fn demand(&self) -> Work {
        let product = &self.product;
        let roles = product.roles.count();
        let one_role = product.demand();
        let weight_role = product.inputs.rhs.bytes(product.k * product.n);
        Work {
            compute_ops: roles * one_role.compute_ops
                + Self::GATING_OPERATIONS * product.stated_rows * product.n,
            bytes: one_role.bytes + (roles - 1) * weight_role,
        }
    }
}
