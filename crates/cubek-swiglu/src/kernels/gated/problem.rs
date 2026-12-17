//! The problem a gated product solves ([`GatedProductProblem`]).

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Space;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_matmul::kernels::MatmulRoutineProblem;
use cubek_microkernel::row_store::Nvfp4Packing;
use cubek_std::algebra::{Algebra, Semiring};
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{K, M, N, S};
use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};
use cubek_std::routine::EstimatedProblem;

/// `out[m, j] = silu((lhs · w)[m, 0, j]) · (lhs · w)[m, 1, j]`, over a weight `w` whose columns
/// hold a gate and an up in pairs: the product's problem, stated in its roles, and what its
/// epilogue makes of each gate and up.
#[derive(Debug, Clone, PartialEq)]
pub struct GatedProductProblem {
    /// The product of the activation and the weight, its `n` one role's columns.
    pub product: MatmulRoutineProblem,
    /// What the destination computes from each gate and up, and the output it writes.
    pub epilogue: GatedEpilogue,
}

/// What a gated product computes from each gate and up of its product, on three independent
/// axes: the gate's activation, whether it records the output's largest magnitude, and the
/// output it writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedEpilogue {
    pub activation: GateActivation,
    /// Whether it also records the largest magnitude it writes.
    pub amax: bool,
    pub output: GatedOutputFormat,
}

/// The activation the gate goes through before it scales the up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateActivation {
    /// `silu(gate) = gate / (1 + exp(-gate))`.
    Silu,
}

/// How a gated product's output is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedOutputFormat {
    /// A float half, in the product's element.
    Float {
        /// The alignment of the half's buffer in elements, over its rows and its columns.
        alignment: ElemAlignment,
        /// Bytes the half's view starts past its buffer's own start.
        start_bytes: u64,
    },
    /// Quantized in registers under `scheme`, its words and block scales laid in `layout`'s
    /// order.
    Quantized {
        scheme: QuantScheme,
        layout: GatedQuantizedLayout,
    },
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

impl GatedOutputFormat {
    /// The scheme and the layout's order of a quantized output, `None` for a float one.
    pub(crate) fn as_quantized(&self) -> Option<(&QuantScheme, GatedQuantizedLayout)> {
        match self {
            Self::Float { .. } => None,
            Self::Quantized { scheme, layout } => Some((scheme, *layout)),
        }
    }
}

impl GatedProductProblem {
    /// The operations gating one element of the half costs: the negation, the exponential, the
    /// sum, the division and the product.
    const GATING_OPERATIONS: usize = 5;
    /// Operations per element for fused SwiGLU + NVFP4 quantization.
    const NVFP4_GATING_OPERATIONS: usize = 8;

    /// Builds the elementary [`ProblemComposition`] representing this gated product:
    /// `Contract → Map(GatedSilu)` followed by an optional `Map(QuantizeTo)` or `Reduce(MaxAbs)`.
    pub fn composition(&self) -> ProblemComposition {
        let product = &self.product;
        let f32_elem = ElemType::Float(FloatKind::F32);
        let lhs_elem = product.elements.lhs;
        let rhs_elem = product.elements.rhs;
        let out_elem = product.elements.out;
        let space = Space::new(&[
            (M, product.stated_rows),
            (S, product.roles.count()),
            (N, product.n),
            (K, product.k),
        ]);
        let mut operands = vec![
            tensor_spec(0, &[M, K], lhs_elem, ColumnRoles::Single),
            tensor_spec(1, &[K, S, N], rhs_elem, product.roles),
            tensor_spec(2, &[M, S, N], out_elem, product.roles),
            tensor_spec(3, &[M, N], out_elem, ColumnRoles::Single),
        ];
        let mut nodes = vec![
            ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::AddMul,
                    dims: vec![K],
                    accum_elem: f32_elem,
                },
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs: vec![TensorId::new(2)],
                subspace_dims: vec![M, S, N, K],
            },
            ProblemNode {
                id: NodeId::new(1),
                problem: ElementaryProblem::Map(MapOp::GatedSilu { role_dim: S }),
                inputs: vec![TensorId::new(2)],
                outputs: vec![TensorId::new(3)],
                subspace_dims: vec![M, S, N],
            },
        ];
        let mut outputs = vec![TensorId::new(3)];
        let mut next_tensor = 4u16;
        let mut next_node = 2u16;

        if let GatedOutputFormat::Quantized { scheme, .. } = self.epilogue.output {
            let storage_elem = match scheme.store {
                QuantStore::Native => out_elem,
                QuantStore::PackedU32(_) | QuantStore::PackedNative(_) => {
                    ElemType::UInt(UIntKind::U32)
                }
            };
            let quant_id = TensorId::new(next_tensor);
            next_tensor += 1;
            operands.push(OperandSpec {
                id: quant_id,
                scheme,
                storage_elem,
                dims: vec![M, N],
                codebook: None,
                projection: ProjectionKind::Direct,
                roles: ColumnRoles::Single,
                is_scalar: false,
            });
            nodes.push(ProblemNode {
                id: NodeId::new(next_node),
                problem: ElementaryProblem::Map(MapOp::QuantizeTo {
                    target_scheme: scheme,
                }),
                inputs: vec![TensorId::new(3)],
                outputs: vec![quant_id],
                subspace_dims: vec![M, N],
            });
            next_node += 1;
            outputs[0] = quant_id;
        }

        if self.epilogue.amax {
            let amax_id = TensorId::new(next_tensor);
            operands.push(OperandSpec {
                id: amax_id,
                scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
                storage_elem: f32_elem,
                dims: Vec::new(),
                codebook: None,
                projection: ProjectionKind::Direct,
                roles: ColumnRoles::Single,
                is_scalar: true,
            });
            nodes.push(ProblemNode {
                id: NodeId::new(next_node),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::MaxAbs,
                    dims: vec![M, N],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(3)],
                outputs: vec![amax_id],
                subspace_dims: vec![M, N],
            });
            outputs.push(amax_id);
        }

        ProblemComposition {
            space,
            operands,
            nodes,
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs,
            dynamic_dims: vec![M],
        }
    }
}

fn tensor_spec(
    id: u16,
    dims: &[cubecl::tile::Dimension],
    elem: ElemType,
    roles: ColumnRoles,
) -> OperandSpec {
    let value = match elem {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        ElemType::Float(FloatKind::E4M3) => QuantValue::E4M3,
        ElemType::Float(FloatKind::E5M2) => QuantValue::E5M2,
        ElemType::Float(FloatKind::E2M1) => QuantValue::E2M1,
        _ => QuantValue::F32,
    };
    OperandSpec {
        id: TensorId::new(id),
        scheme: QuantScheme::new(value, QuantStore::Native),
        storage_elem: elem,
        dims: dims.to_vec(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles,
        is_scalar: false,
    }
}

impl EstimatedProblem for GatedProductProblem {
    /// The product of every role, each multiply-add two operations, the weight read whole and
    /// the activation once; and the output written once: the half, or, quantized under NVFP4,
    /// its packed words and block scales. The gate|up product is neither written nor read back.
    ///
    /// # Guarantees
    ///
    /// - Under a scheme no setting serves, the output's write and its quantization are not
    ///   counted, as nothing here packs that scheme: the work is then a lower bound, the product,
    ///   the weight and the gating alone.
    fn demand(&self) -> Work {
        let product = &self.product;
        let roles = product.roles.count();
        let one_role = product.demand();
        let weight_role =
            product.batches_held.rhs * product.inputs.rhs.bytes(product.k * product.n);
        let elements = product.batches_held.out * product.stated_rows * product.n;
        let extra_weight = (roles - 1) * weight_role;
        match self.epilogue.output {
            GatedOutputFormat::Float { .. } => Work {
                compute_ops: roles * one_role.compute_ops + Self::GATING_OPERATIONS * elements,
                bytes: one_role.bytes.saturating_add(extra_weight),
            },
            GatedOutputFormat::Quantized { scheme, .. } => quantized_demand(
                Nvfp4Packing::try_from_scheme(&scheme),
                one_role,
                roles,
                elements,
                extra_weight,
                product.elements.out.size(),
            ),
        }
    }
}

/// The demand of a quantized output, its values and block scales stored as `packing` packs
/// them; without a packing, neither their bytes nor their quantization.
fn quantized_demand(
    packing: Option<Nvfp4Packing>,
    one_role: Work,
    roles: usize,
    elements: usize,
    extra_weight: usize,
    out_elem_bytes: usize,
) -> Work {
    let (operations, out_bytes) = match packing {
        Some(packing) => (
            GatedProductProblem::NVFP4_GATING_OPERATIONS,
            packing.stored_bytes_of_value_count(elements),
        ),
        None => (GatedProductProblem::GATING_OPERATIONS, 0),
    };
    let plain_out_bytes = elements * out_elem_bytes;
    Work {
        compute_ops: roles * one_role.compute_ops + operations * elements,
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
    use cubek_std::layout::{ColumnRoles, tile_order};

    /// The output's elements: 16 rows of 64 columns a role.
    const ELEMENTS: usize = 16 * 64;

    fn sample_problem(output: GatedOutputFormat) -> GatedProductProblem {
        let f16 = ElemType::Float(FloatKind::F16);
        let base = MatmulRoutineProblem::dense(16, 128, 64, f16).in_roles(ColumnRoles::Pairs);
        GatedProductProblem {
            product: base,
            epilogue: GatedEpilogue {
                activation: GateActivation::Silu,
                amax: false,
                output,
            },
        }
    }

    fn float_output() -> GatedOutputFormat {
        GatedOutputFormat::Float {
            alignment: ElemAlignment::dense_rows(64),
            start_bytes: 0,
        }
    }

    fn quantized_output(scheme: QuantScheme) -> GatedOutputFormat {
        GatedOutputFormat::Quantized {
            scheme,
            layout: GatedQuantizedLayout::Rows,
        }
    }

    #[test]
    fn nvfp4_demand_reduces_output_bytes_and_adds_quantization_ops() {
        let float_work = sample_problem(float_output()).demand();
        let nvfp4_work = sample_problem(quantized_output(QuantScheme::nvfp4())).demand();
        assert!(nvfp4_work.bytes < float_work.bytes);
        assert!(nvfp4_work.compute_ops > float_work.compute_ops);
    }

    #[test]
    fn nvfp4_demand_does_not_underflow_on_zero_output_batches() {
        let mut zero_batches = sample_problem(quantized_output(QuantScheme::nvfp4()));
        zero_batches.product.batches_held.out = 0;
        let work = zero_batches.demand();
        assert!(work.bytes > 0);
    }

    /// Against the half's, an NVFP4 output writes half a byte a value and a byte a block of
    /// sixteen in place of the half's two bytes a value, and quantizes each value in three more
    /// operations.
    #[test]
    fn the_nvfp4_demand_writes_half_a_byte_a_value_and_a_byte_a_block() {
        let float_work = sample_problem(float_output()).demand();
        let nvfp4_work = sample_problem(quantized_output(QuantScheme::nvfp4())).demand();
        assert_eq!(
            nvfp4_work,
            Work {
                compute_ops: float_work.compute_ops + 3 * ELEMENTS,
                bytes: float_work.bytes - 2 * ELEMENTS + ELEMENTS / 2 + ELEMENTS / 16,
            }
        );
    }

    /// Under a scheme no setting serves, the demand counts the product, the weight and the
    /// gating, and neither the output's write nor its quantization.
    #[test]
    fn an_unserved_scheme_counts_neither_its_write_nor_its_quantization() {
        let float_work = sample_problem(float_output()).demand();
        let unserved = sample_problem(quantized_output(tile_order::nvfp4_row_scheme())).demand();
        assert_eq!(
            unserved,
            Work {
                compute_ops: float_work.compute_ops,
                bytes: float_work.bytes - 2 * ELEMENTS,
            }
        );
    }

    #[test]
    fn gated_composition_compiles_for_float_amax_and_nvfp4() {
        use cubek_compose::{ExecutionPlan, Pattern};
        use cubek_std::devices;

        let hw = devices::rtx_pro_6000();

        let float_plan =
            ExecutionPlan::compile(&hw, sample_problem(float_output()).composition(), &[])
                .expect("float gated product compiles");
        assert_eq!(float_plan.stages().len(), 1);
        assert_eq!(float_plan.stages()[0].problem.pattern, Pattern::Contraction);

        let mut amax_problem = sample_problem(float_output());
        amax_problem.epilogue.amax = true;
        let amax_plan = ExecutionPlan::compile(&hw, amax_problem.composition(), &[])
            .expect("float + amax gated product compiles");
        assert_eq!(amax_plan.stages().len(), 2);
        assert_eq!(amax_plan.stages()[0].problem.pattern, Pattern::Contraction);
        assert_eq!(amax_plan.stages()[1].problem.pattern, Pattern::RowReduction);

        let nvfp4_plan = ExecutionPlan::compile(
            &hw,
            sample_problem(quantized_output(QuantScheme::nvfp4())).composition(),
            &[],
        )
        .expect("nvfp4 gated product compiles");
        assert_eq!(nvfp4_plan.stages().len(), 1);
        assert_eq!(nvfp4_plan.stages()[0].problem.pattern, Pattern::Contraction);
    }
}
