//! Elementary multi-stage [`ProblemComposition`] builder for [`AttentionBackwardProblem`].

use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Dimension;
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_microkernel::attention::{B, D, DV, G, KV, Q, S};
use cubek_std::algebra::{Algebra, Semiring};
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

use crate::kernels::AttentionBackwardProblem;

fn operand(id: u16, dims: &[Dimension], elem: ElemType) -> OperandSpec {
    let value = match elem {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        ElemType::Float(FloatKind::F32) => QuantValue::F32,
        _ => QuantValue::F32,
    };
    OperandSpec {
        id: TensorId::new(id),
        scheme: QuantScheme::new(value, QuantStore::Native),
        storage_elem: elem,
        dims: dims.to_vec(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    }
}

impl AttentionBackwardProblem {
    /// Expresses the attention backward pass as a pure, mechanism-free multi-stage
    /// [`ProblemComposition`] computing `delta`, `query_gradient`, `key_gradient`, and
    /// `value_gradient` over `[B, KV, G, Q, S, D, DV]`.
    pub fn to_composition(&self) -> ProblemComposition {
        let e = self.element;
        let sum = Self::SUM;
        let operands = vec![
            operand(0, &[B, KV, G, Q, D], e),    // query
            operand(1, &[B, KV, S, D], e),       // key
            operand(2, &[B, KV, S, DV], e),      // value
            operand(3, &[B, KV, G, Q, DV], e),   // out
            operand(4, &[B, KV, G, Q, DV], e),   // out_gradient
            operand(5, &[B, KV, G, Q, DV], sum), // out * out_gradient
            operand(6, &[B, KV, G, Q], sum),     // delta
            operand(7, &[B, KV, G, Q, S], sum),  // scores
            operand(8, &[B, KV, G, Q, S], sum),  // probs
            operand(9, &[B, KV, S, DV], e),      // value_gradient
            operand(10, &[B, KV, G, Q, S], sum), // d_probs
            operand(11, &[B, KV, G, Q, S], sum), // d_probs - delta
            operand(12, &[B, KV, G, Q, S], sum), // d_scores
            operand(13, &[B, KV, G, Q, D], e),   // query_gradient
            operand(14, &[B, KV, S, D], e),      // key_gradient
        ];
        let mut nodes = vec![
            ProblemNode {
                id: NodeId::new(0),
                problem: ElementaryProblem::Map(MapOp::Mul),
                inputs: vec![TensorId::new(3), TensorId::new(4)],
                outputs: vec![TensorId::new(5)],
                subspace_dims: vec![B, KV, G, Q, DV],
            },
            ProblemNode {
                id: NodeId::new(1),
                problem: ElementaryProblem::Reduce {
                    algebra: Algebra::Add,
                    dims: vec![DV],
                    runtime_k_input: None,
                },
                inputs: vec![TensorId::new(5)],
                outputs: vec![TensorId::new(6)],
                subspace_dims: vec![B, KV, G, Q, DV],
            },
            ProblemNode {
                id: NodeId::new(2),
                problem: ElementaryProblem::Contract {
                    semiring: Semiring::AddMul,
                    dims: vec![D],
                    accum_elem: sum,
                },
                inputs: vec![TensorId::new(0), TensorId::new(1)],
                outputs: vec![TensorId::new(7)],
                subspace_dims: vec![B, KV, G, Q, S, D],
            },
        ];
        nodes.push(ProblemNode {
            id: NodeId::new(3),
            problem: ElementaryProblem::Reduce {
                algebra: Algebra::OnlineSoftmax,
                dims: vec![S],
                runtime_k_input: None,
            },
            inputs: vec![TensorId::new(7)],
            outputs: vec![TensorId::new(8)],
            subspace_dims: vec![B, KV, G, Q, S],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(4),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![G, Q],
                accum_elem: sum,
            },
            inputs: vec![TensorId::new(8), TensorId::new(4)],
            outputs: vec![TensorId::new(9)],
            subspace_dims: vec![B, KV, G, Q, S, DV],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(5),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![DV],
                accum_elem: sum,
            },
            inputs: vec![TensorId::new(4), TensorId::new(2)],
            outputs: vec![TensorId::new(10)],
            subspace_dims: vec![B, KV, G, Q, S, DV],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(6),
            problem: ElementaryProblem::Map(MapOp::Sub),
            inputs: vec![TensorId::new(10), TensorId::new(6)],
            outputs: vec![TensorId::new(11)],
            subspace_dims: vec![B, KV, G, Q, S],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(7),
            problem: ElementaryProblem::Map(MapOp::Mul),
            inputs: vec![TensorId::new(8), TensorId::new(11)],
            outputs: vec![TensorId::new(12)],
            subspace_dims: vec![B, KV, G, Q, S],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(8),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![S],
                accum_elem: sum,
            },
            inputs: vec![TensorId::new(12), TensorId::new(1)],
            outputs: vec![TensorId::new(13)],
            subspace_dims: vec![B, KV, G, Q, S, D],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(9),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![G, Q],
                accum_elem: sum,
            },
            inputs: vec![TensorId::new(12), TensorId::new(0)],
            outputs: vec![TensorId::new(14)],
            subspace_dims: vec![B, KV, G, Q, S, D],
        });

        ProblemComposition {
            space: self.space(),
            operands,
            nodes,
            inputs: vec![
                TensorId::new(0),
                TensorId::new(1),
                TensorId::new(2),
                TensorId::new(3),
                TensorId::new(4),
            ],
            outputs: vec![
                TensorId::new(13),
                TensorId::new(14),
                TensorId::new(9),
                TensorId::new(6),
            ],
            dynamic_dims: vec![B, Q, S],
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::layout::ElemAlignment;
    use cubek_compose::ExecutionPlan;
    use cubek_microkernel::attention::AttentionVisibility;
    use cubek_microkernel::attention_backward::AttentionBackwardOperands;
    use cubek_std::devices;

    use crate::kernels::AttentionBackwardProblem;

    #[test]
    fn backward_problem_compiles_to_multi_stage_plan() {
        let hw = devices::h100();
        let problem = AttentionBackwardProblem {
            batch: 2,
            num_kv_heads: 4,
            group: 2,
            seq_q: 32,
            seq_kv: 64,
            head_dim: 64,
            val_dim: 64,
            visibility: AttentionVisibility::Attended,
            element: ElemType::Float(FloatKind::F16),
            elem_alignments: AttentionBackwardOperands::from_fn(|_| ElemAlignment::dense_rows(8)),
            start_bytes: AttentionBackwardOperands::from_fn(|_| 0),
        };
        let plan = ExecutionPlan::compile(&hw, problem.to_composition(), &[])
            .expect("backward composition compiles");
        assert!(plan.stages().len() >= 2);
    }
}
