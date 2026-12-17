//! Elementary [`ProblemComposition`] builder for [`AttentionRoutineProblem`].

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::Dimension;
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_microkernel::attention::{B, D, DV, G, KV, Q, S};
use cubek_std::algebra::{Algebra, Semiring};
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{CodebookSpec, NodeId, OperandSpec, ProjectionKind, TensorId};

use crate::kernels::{AttentionCacheLayout, AttentionRoutineProblem, KeyFixup};

fn scheme_for(elem: ElemType) -> QuantScheme {
    let value = match elem {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        ElemType::Float(FloatKind::F32) => QuantValue::F32,
        ElemType::Float(FloatKind::E4M3) => QuantValue::E4M3,
        ElemType::Float(FloatKind::E5M2) => QuantValue::E5M2,
        _ => QuantValue::F32,
    };
    QuantScheme::new(value, QuantStore::Native)
}

fn plain_operand(id: u16, dims: &[Dimension], elem: ElemType) -> OperandSpec {
    OperandSpec {
        id: TensorId::new(id),
        scheme: scheme_for(elem),
        storage_elem: elem,
        dims: dims.to_vec(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    }
}

impl AttentionRoutineProblem {
    /// Expresses this attention problem as a pure, mechanism-free [`ProblemComposition`] over its
    /// 7-axis space `[B, KV, G, Q, S, D, DV]`: `Contract(Q, K) -> [AttentionMask] ->
    /// Reduce(OnlineSoftmax) -> Contract(P, V)`.
    pub fn to_composition(&self) -> ProblemComposition {
        let sum = Self::SUM;
        let query = plain_operand(0, &[B, KV, G, Q, D], self.elements.query);
        let mut key = plain_operand(1, &[B, KV, S, D], self.elements.key);
        let mut value = plain_operand(2, &[B, KV, S, DV], self.elements.value);
        let scores = plain_operand(3, &[B, KV, G, Q, S], sum);
        let probs = plain_operand(4, &[B, KV, G, Q, S], sum);
        let out = plain_operand(5, &[B, KV, G, Q, DV], self.elements.out);

        let mut operands = vec![query, key.clone(), value.clone(), scores, probs, out];
        let mut inputs = vec![TensorId::new(0), TensorId::new(1), TensorId::new(2)];
        let mut next_id = 6u16;

        match self.cache {
            AttentionCacheLayout::Sequences => {}
            AttentionCacheLayout::Pages { page_size } => {
                let table_id = TensorId::new(next_id);
                next_id += 1;
                operands.push(OperandSpec {
                    id: table_id,
                    scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
                    storage_elem: ElemType::UInt(UIntKind::U32),
                    dims: vec![B],
                    codebook: None,
                    projection: ProjectionKind::Direct,
                    roles: ColumnRoles::Single,
                    is_scalar: false,
                });
                let projection = ProjectionKind::Paged {
                    page_table_input: table_id,
                    page_size_count: page_size.min(u32::MAX as usize) as u32,
                };
                key.projection = projection.clone();
                value.projection = projection;
                operands[1] = key;
                operands[2] = value;
                inputs.push(table_id);
            }
            AttentionCacheLayout::Packed(layout) => {
                let key_bits = layout.bits.key_bits.min(u8::MAX as u32) as u8;
                let value_bits = layout.bits.value_bits.min(u8::MAX as u32) as u8;
                let has_qjl = layout.fixup == KeyFixup::Qjl;
                key.codebook = Some(CodebookSpec {
                    value_bits: key_bits,
                    codebook_entry_count: 1u32 << layout.bits.key_bits,
                    has_qjl_residual: has_qjl,
                    qjl_coord_dim: has_qjl.then_some(D),
                });
                value.codebook = Some(CodebookSpec {
                    value_bits,
                    codebook_entry_count: 1u32 << layout.bits.value_bits,
                    has_qjl_residual: false,
                    qjl_coord_dim: None,
                });
                operands[1] = key;
                operands[2] = value;
            }
        }

        let mut nodes = vec![ProblemNode {
            id: NodeId::new(0),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![D],
                accum_elem: sum,
            },
            inputs: vec![TensorId::new(0), TensorId::new(1)],
            outputs: vec![TensorId::new(3)],
            subspace_dims: vec![B, KV, G, Q, S, D],
        }];

        let mut softmax_in = TensorId::new(3);
        let mut next_node = 1u16;
        if self.visibility.is_causal() || self.visibility.window().is_some() {
            let window_input = self.visibility.window().map(|_| {
                let id = TensorId::new(next_id);
                next_id += 1;
                operands.push(OperandSpec {
                    id,
                    scheme: QuantScheme::new(QuantValue::F32, QuantStore::Native),
                    storage_elem: ElemType::UInt(UIntKind::U32),
                    dims: Vec::new(),
                    codebook: None,
                    projection: ProjectionKind::Direct,
                    roles: ColumnRoles::Single,
                    is_scalar: true,
                });
                inputs.push(id);
                id
            });
            let masked_id = TensorId::new(next_id);
            operands.push(plain_operand(next_id, &[B, KV, G, Q, S], sum));
            nodes.push(ProblemNode {
                id: NodeId::new(next_node),
                problem: ElementaryProblem::Map(MapOp::AttentionMask {
                    causal: self.visibility.is_causal(),
                    window_input,
                    alibi: false,
                }),
                inputs: vec![softmax_in],
                outputs: vec![masked_id],
                subspace_dims: vec![B, KV, G, Q, S],
            });
            next_node += 1;
            softmax_in = masked_id;
        }

        nodes.push(ProblemNode {
            id: NodeId::new(next_node),
            problem: ElementaryProblem::Reduce {
                algebra: Algebra::OnlineSoftmax,
                dims: vec![S],
                runtime_k_input: None,
            },
            inputs: vec![softmax_in],
            outputs: vec![TensorId::new(4)],
            subspace_dims: vec![B, KV, G, Q, S],
        });
        nodes.push(ProblemNode {
            id: NodeId::new(next_node + 1),
            problem: ElementaryProblem::Contract {
                semiring: Semiring::AddMul,
                dims: vec![S],
                accum_elem: sum,
            },
            inputs: vec![TensorId::new(4), TensorId::new(2)],
            outputs: vec![TensorId::new(5)],
            subspace_dims: vec![B, KV, G, Q, S, DV],
        });

        ProblemComposition {
            space: self.space(),
            operands,
            nodes,
            inputs,
            outputs: vec![TensorId::new(5)],
            dynamic_dims: vec![B, Q, S],
        }
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_compose::{ExecutionPlan, Pattern};
    use cubek_microkernel::attention::{AttentionVisibility, QueryPlacement};
    use cubek_std::devices;

    use crate::kernels::{
        AttentionCacheLayout, AttentionRoutineProblem, KeyFixup, KvBitWidths, PackedLayout,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);

    #[test]
    fn dense_causal_paged_and_packed_compile_to_attention_diamond() {
        let hw = devices::h100();
        let base = AttentionRoutineProblem::dense((1, 4, 2), (16, 128), (64, 64), F16);
        let variants = [
            base.clone(),
            AttentionRoutineProblem {
                visibility: AttentionVisibility::Windowed {
                    window: NonZeroUsize::new(64).unwrap(),
                    queries: QueryPlacement::Last,
                },
                ..base.clone()
            },
            AttentionRoutineProblem {
                cache: AttentionCacheLayout::Pages { page_size: 64 },
                ..base.clone()
            },
            AttentionRoutineProblem {
                cache: AttentionCacheLayout::Packed(PackedLayout {
                    bits: KvBitWidths {
                        key_bits: 4,
                        value_bits: 4,
                    },
                    fixup: KeyFixup::Qjl,
                }),
                ..base.clone()
            },
            AttentionRoutineProblem {
                elements: cubek_microkernel::attention::AttentionOperands {
                    query: F16,
                    key: E4M3,
                    value: E4M3,
                    out: F16,
                },
                ..base
            },
        ];
        for problem in variants {
            let plan = ExecutionPlan::compile(&hw, problem.to_composition(), &[])
                .expect("attention problem composition compiles");
            assert_eq!(plan.stages().len(), 1);
            assert_eq!(plan.stages()[0].problem.pattern, Pattern::AttentionDiamond);
        }
    }
}
