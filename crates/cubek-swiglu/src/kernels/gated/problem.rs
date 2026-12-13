//! The problem a gated product solves ([`GatedProductProblem`]).

use crate::kernels::GatedSink;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_matmul::kernels::MatmulRoutineProblem;
use cubek_microkernel::swiglu::cube::Nvfp4Packing;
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

/// The order a quantized output's words and block scales lie in, as far as it tells two gated
/// products apart: the strides that place them stay with the call's buffers
/// ([`Nvfp4LayoutSpec`](crate::kernels::Nvfp4LayoutSpec)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatedQuantizedLayout {
    /// Row-major.
    Rows,
    /// Row-by-row tile order of `tile_k` columns by `tile_rows` rows.
    TileOrder { tile_k: usize, tile_rows: usize },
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
        let weight_role =
            product.batches_held.rhs * product.inputs.rhs.bytes(product.k * product.n);
        let elements = product.batches_held.out * product.stated_rows * product.n;
        let extra_weight = (roles - 1) * weight_role;
        match self.sink.is_nvfp4() {
            true => nvfp4_demand(
                one_role,
                roles,
                elements,
                extra_weight,
                product.elements.out.size(),
            ),
            false => Work {
                compute_ops: roles * one_role.compute_ops + Self::GATING_OPERATIONS * elements,
                bytes: one_role.bytes.saturating_add(extra_weight),
            },
        }
    }
}

fn nvfp4_demand(
    one_role: Work,
    roles: usize,
    elements: usize,
    extra_weight: usize,
    out_elem_bytes: usize,
) -> Work {
    let out_bytes = Nvfp4Packing::nvfp4().stored_bytes_of_value_count(elements);
    let plain_out_bytes = elements * out_elem_bytes;
    Work {
        compute_ops: roles * one_role.compute_ops
            + GatedProductProblem::NVFP4_GATING_OPERATIONS * elements,
        bytes: one_role
            .bytes
            .saturating_sub(plain_out_bytes)
            .saturating_add(out_bytes)
            .saturating_add(extra_weight),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::layout::ColumnRoles;

    fn sample_problem(sink: GatedSink) -> GatedProductProblem {
        let f16 = ElemType::Float(FloatKind::F16);
        let base = MatmulRoutineProblem::dense(16, 128, 64, f16).in_roles(ColumnRoles::Pairs);
        GatedProductProblem {
            product: base,
            half_alignment: ElemAlignment::dense_rows(64),
            half_start_bytes: 0,
            sink,
        }
    }

    #[test]
    fn nvfp4_demand_reduces_output_bytes_and_adds_quantization_ops() {
        let float_work = sample_problem(GatedSink::Swiglu).demand();
        let nvfp4_work = sample_problem(GatedSink::SwigluNvfp4Rows).demand();
        assert!(nvfp4_work.bytes < float_work.bytes);
        assert!(nvfp4_work.compute_ops > float_work.compute_ops);
    }

    #[test]
    fn nvfp4_demand_does_not_underflow_on_zero_output_batches() {
        let mut zero_batches = sample_problem(GatedSink::SwigluNvfp4Rows);
        zero_batches.product.batches_held.out = 0;
        let work = zero_batches.demand();
        assert!(work.bytes > 0);
    }
}
