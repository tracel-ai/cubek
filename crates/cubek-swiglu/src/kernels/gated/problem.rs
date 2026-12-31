//! The problem a gated product solves ([`GatedProductProblem`]).

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::QuantScheme;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Semiring};
use cubecl::tune::Work;
use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_matmul::kernels::{MatmulReading, MatmulRoutineProblem};
use cubek_microkernel::matmul::{MatmulLayout, MatmulOperand};
use cubek_microkernel::row_store::Nvfp4Packing;
use cubek_std::algebra::Algebra;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::{K, M, N, S, batch_dimension};
use cubek_std::operand::{OperandBindingSpec, StoredTileSpec, TensorId};
use cubek_std::routine::EstimatedProblem;
use cubek_std::tensor::Placement;

/// Maximum batch dimension count encoded in [`GatedProductProblem::describe`] without heap
/// allocation.
const MAX_BATCH_DIMS: usize = 16;

/// Maximum stack-allocated dimension count encoded in [`GatedProductProblem::describe`] without
/// heap allocation (`MAX_BATCH_DIMS` batch dims + `M`, `S`, `N`, `K`).
const MAX_STACK_DIM_COUNT: usize = MAX_BATCH_DIMS + 4;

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

impl Composable for GatedProductProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let product = &self.product;
        if product.batches.len() > MAX_BATCH_DIMS {
            recorder.decline(Decline::Unserved {
                why: "gated product supports at most 16 batch dimensions",
            });
            return;
        }
        let batch_count = product.batches.len();
        let paired = product.roles == ColumnRoles::Pairs;

        let mut batch_dims = [M; MAX_BATCH_DIMS];
        for (i, &extent) in product.batches.iter().enumerate() {
            batch_dims[i] = batch_dimension(i);
            recorder.dim(batch_dims[i], extent);
        }
        recorder.dim(M, product.stated_rows);
        if paired {
            recorder.dim(S, product.roles.count());
        }
        recorder.dims(&[(N, product.n), (K, product.k)]);

        let batches = &batch_dims[..batch_count];
        let mut lhs_batch_buf = [M; MAX_BATCH_DIMS];
        let mut rhs_batch_buf = [M; MAX_BATCH_DIMS];
        let (Some(lhs_batch_count), Some(rhs_batch_count)) = (
            MatmulRoutineProblem::select_batch_dims(
                &product.batches,
                product.batches_held.lhs,
                &mut lhs_batch_buf,
            ),
            MatmulRoutineProblem::select_batch_dims(
                &product.batches,
                product.batches_held.rhs,
                &mut rhs_batch_buf,
            ),
        ) else {
            recorder.decline(Decline::Unserved {
                why: "gated product operand batch count does not factor over output batches",
            });
            return;
        };
        let (lhs_dims, lhs_len) = stack_dims(&lhs_batch_buf[..lhs_batch_count], &[M, K]);
        let rhs_tail: &[Dimension] = match paired {
            true => &[K, S, N],
            false => &[K, N],
        };
        let (rhs_dims, rhs_len) = stack_dims(&rhs_batch_buf[..rhs_batch_count], rhs_tail);

        let lhs = recorder.input(&lhs_dims[..lhs_len]);
        let rhs = recorder.input(&rhs_dims[..rhs_len]);
        recorder.set_roles(rhs, product.roles);
        let proj = recorder.contract(lhs, rhs, Semiring::SumProd, &[K]);
        recorder.set_roles(proj, product.roles);
        let gate = recorder.restrict(proj, S, 0);
        let up = recorder.restrict(proj, S, 1);
        let silu_gate = match self.epilogue.activation {
            GateActivation::Silu => recorder.map(MapOp::Silu, &[gate]),
        };
        let gated = recorder.map(MapOp::Mul, &[silu_gate, up]);

        let Some(lhs_spec) = input_binding_spec(lhs, MatmulOperand::Lhs, product) else {
            recorder.decline(Decline::Unserved {
                why: "stored tile dimensions exceed u32 range",
            });
            return;
        };
        let Some(rhs_spec) = input_binding_spec(rhs, MatmulOperand::Rhs, product) else {
            recorder.decline(Decline::Unserved {
                why: "stored tile dimensions exceed u32 range",
            });
            return;
        };
        recorder.bind(lhs_spec);
        recorder.bind(rhs_spec);
        recorder.bind(
            OperandBindingSpec::plain(proj, product.elements.out)
                .with_inner_dim(N)
                .with_placement(Placement {
                    elem_alignment: product.elem_alignments.out,
                    start_bytes: product.start_bytes.out,
                })
                .with_buffer_alignment(product.buffer_alignments.out)
                .with_accumulator_elem(product.sum()),
        );
        if !bind_epilogue_output(recorder, gated, self.epilogue.output, product) {
            return;
        }
        if self.epilogue.amax {
            append_amax_output(recorder, gated, batches);
        }
        recorder.dynamic(&[M]);
    }
}

impl GatedProductProblem {
    /// The operations gating one element of the half costs: the negation, the exponential, the
    /// sum, the division and the product.
    const GATING_OPERATIONS: usize = 5;
    /// Operations per element for fused SwiGLU + NVFP4 quantization.
    const NVFP4_GATING_OPERATIONS: usize = 8;
}

fn stack_dims(
    batches: &[Dimension],
    tail: &[Dimension],
) -> ([Dimension; MAX_STACK_DIM_COUNT], usize) {
    let mut dims = [M; MAX_STACK_DIM_COUNT];
    let prefix = batches.len();
    dims[..prefix].copy_from_slice(batches);
    dims[prefix..prefix + tail.len()].copy_from_slice(tail);
    (dims, prefix + tail.len())
}

fn bind_epilogue_output(
    recorder: &mut CompositionRecorder,
    gated: TensorId,
    output: GatedOutputFormat,
    product: &MatmulRoutineProblem,
) -> bool {
    match output {
        GatedOutputFormat::Float {
            alignment,
            start_bytes,
        } => {
            recorder.output(gated);
            recorder.bind(
                OperandBindingSpec::plain(gated, product.elements.out)
                    .with_inner_dim(N)
                    .with_placement(Placement {
                        elem_alignment: alignment,
                        start_bytes,
                    })
                    .with_accumulator_elem(product.sum()),
            );
            true
        }
        GatedOutputFormat::Quantized { scheme, layout } => {
            let q = recorder.map(
                MapOp::QuantizeTo {
                    target_scheme: scheme,
                },
                &[gated],
            );
            recorder.output(q);
            let mut q_spec = OperandBindingSpec::stored(q, ElemType::UInt(UIntKind::U32), scheme)
                .with_accumulator_elem(product.sum());
            if let GatedQuantizedLayout::TileOrder { tile_k, tile_rows } = layout {
                let (Ok(tile_row_count), Ok(tile_col_count)) =
                    (u32::try_from(tile_rows), u32::try_from(tile_k))
                else {
                    recorder.decline(Decline::Unserved {
                        why: "stored tile dimensions exceed u32 range",
                    });
                    return false;
                };
                q_spec = q_spec.with_stored_tile(StoredTileSpec {
                    tile_row_count,
                    tile_col_count,
                });
            }
            recorder.bind(q_spec);
            true
        }
    }
}

fn input_binding_spec(
    id: TensorId,
    which: MatmulOperand,
    product: &MatmulRoutineProblem,
) -> Option<OperandBindingSpec> {
    let input = product.inputs.get(which);
    let mut spec = match input.packing() {
        Some(packing) => {
            let mut stored = OperandBindingSpec::stored(id, input.element, packing.scheme)
                .with_inner_dim(packing.operand.lined())
                .with_outer_scale_spread(input.outer_spread);
            if let Some(order) = packing.operand.tile_order() {
                stored = stored.with_tile_order(order);
            }
            stored
        }
        None => {
            let mut plain = OperandBindingSpec::plain(id, product.elements.get(which));
            if let Some(inner) = inner_dim_for_layout(which, product.layouts.get(which)) {
                plain = plain.with_inner_dim(inner);
            }
            plain
        }
    }
    .with_placement(Placement {
        elem_alignment: product.elem_alignments.get(which),
        start_bytes: product.start_bytes.get(which),
    })
    .with_buffer_alignment(product.buffer_alignments.get(which));
    if let Some(tile) = product.stored_tiles.get(which) {
        let (Ok(rows), Ok(cols)) = (u32::try_from(tile.rows), u32::try_from(tile.columns)) else {
            return None;
        };
        spec = spec.with_stored_tile(StoredTileSpec {
            tile_row_count: rows,
            tile_col_count: cols,
        });
    }
    if product.reading == MatmulReading::RoundedTf32 {
        spec = spec.with_rounded_tf32(true);
    }
    Some(spec)
}

fn inner_dim_for_layout(which: MatmulOperand, layout: MatmulLayout) -> Option<Dimension> {
    let [first, second] = which.dimensions();
    match layout {
        MatmulLayout::Row => Some(second),
        MatmulLayout::Col => Some(first),
        MatmulLayout::Strided => None,
    }
}

/// Appends the full-tensor absolute-maximum reduction of `gated` as a composition output.
fn append_amax_output(recorder: &mut CompositionRecorder, gated: TensorId, batches: &[Dimension]) {
    let (reduce_dims, len) = stack_dims(batches, &[M, N]);
    let amax = recorder.reduce(gated, Algebra::FiniteMaxAbs, &reduce_dims[..len]);
    recorder.output(amax);
    recorder.bind_plain(amax, ElemType::Float(FloatKind::F32));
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
        use cubek_compose::ExecutionPlan;
        use cubek_std::devices;

        let hw = devices::rtx_pro_6000();

        let float_plan = ExecutionPlan::plan_composable(&hw, &sample_problem(float_output()))
            .expect("float gated product compiles");
        assert_eq!(float_plan.stages().len(), 1);
        assert!(float_plan.stages()[0].problem.has_contraction());

        let mut amax_problem = sample_problem(float_output());
        amax_problem.epilogue.amax = true;
        let amax_plan = ExecutionPlan::plan_composable(&hw, &amax_problem)
            .expect("float + amax gated product compiles");
        assert_eq!(amax_plan.stages().len(), 1);
        assert!(amax_plan.stages()[0].problem.has_contraction());
        assert!(amax_plan.stages()[0].problem.has_reduction());

        let nvfp4_plan = ExecutionPlan::plan_composable(
            &hw,
            &sample_problem(quantized_output(QuantScheme::nvfp4())),
        )
        .expect("nvfp4 gated product compiles");
        assert_eq!(nvfp4_plan.stages().len(), 1);
        assert!(nvfp4_plan.stages()[0].problem.has_contraction());
    }

    #[test]
    fn partial_multi_dim_batch_broadcast_preserves_distinct_lhs_dims() {
        use cubek_compose::ExecutionPlan;
        use cubek_microkernel::matmul::MatmulOperands;
        use cubek_std::devices;

        let hw = devices::rtx_pro_6000();
        let mut p4 = sample_problem(float_output());
        p4.product.batches = vec![2, 4];
        p4.product.batches_held = MatmulOperands {
            lhs: 4,
            rhs: 8,
            out: 8,
        };
        let mut p2 = p4.clone();
        p2.product.batches_held.lhs = 2;

        assert_eq!(
            p4.product.operand_bytes().lhs,
            2 * p2.product.operand_bytes().lhs
        );
        let plan4 = ExecutionPlan::plan_composable(&hw, &p4).expect("held=4 compiles");
        let plan2 = ExecutionPlan::plan_composable(&hw, &p2).expect("held=2 compiles");
        assert_ne!(
            plan4.stages()[0].problem,
            plan2.stages()[0].problem,
            "held.lhs=4 vs held.lhs=2 must produce distinct composition graphs"
        );

        let mut bad = p4.clone();
        bad.product.batches_held.lhs = 3;
        assert!(
            ExecutionPlan::plan_composable(&hw, &bad).is_err(),
            "unfactorable held batch count must decline cleanly"
        );
    }
}
