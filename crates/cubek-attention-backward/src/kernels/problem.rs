//! The problem a routine computes.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_compose::Composable;
use cubek_compose::problem::{MapOp, ProblemComposition};
use cubek_microkernel::attention::{AttentionVisibility, B, D, DV, G, KV, Q, S};
use cubek_microkernel::attention_backward::{
    AttentionBackwardOperand, AttentionBackwardOperands, AttentionBackwardWorkItem,
};
use cubek_std::algebra::Algebra;
use cubek_std::microkernel::StagedOperand;
use cubek_std::operand::OperandBindingSpec;

const UNEXPECTED_COMPOSITION_SHAPE: &str =
    "attention backward composition did not match expected operand arity";

/// What a backward pass declines before preparing anything: query heads that do not split
/// evenly over the key heads.
pub const ATTENTION_BACKWARD_GROUP_UNEVEN: Decline = Decline::Unserved {
    why: "attention's backward pass reads a whole group of query heads per key head",
};

/// The gradients of `out[b, h, q] = softmax(query[b, h, q] · key[b, h / group]ᵀ · scale) ·
/// value[b, h / group]` against its three inputs, as the host describes it: the queries are the
/// last `seq_q` positions of the `seq_kv` keys, all of which are attended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionBackwardProblem {
    pub batch: usize,
    pub num_kv_heads: usize,
    /// Query heads per key head.
    pub group: usize,
    pub seq_q: usize,
    pub seq_kv: usize,
    pub head_dim: usize,
    pub val_dim: usize,
    /// Which keys a query sees.
    pub visibility: AttentionVisibility,
    /// The element the inputs and the gradients are stored in.
    pub element: ElemType,
    /// The alignment of each operand's buffer in elements.
    pub elem_alignments: AttentionBackwardOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: AttentionBackwardOperands<u64>,
}

impl Composable for AttentionBackwardProblem {
    fn to_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::new(self.space());
        let query = pc.input(&[B, KV, G, Q, D]);
        let key = pc.input(&[B, KV, S, D]);
        let value = pc.input(&[B, KV, S, DV]);
        let out = pc.input(&[B, KV, G, Q, DV]);
        let out_gradient = pc.input(&[B, KV, G, Q, DV]);

        let out_mul = pc.map(MapOp::Mul, &[out, out_gradient]);
        let delta = pc.reduce(out_mul, Monoid::Sum, &[DV]);
        let scores = pc.contract(query, key, Semiring::SumProd, &[D]);
        let probs = pc.reduce(scores, Algebra::OnlineSoftmax, &[S]);
        let value_gradient = pc.contract(probs, out_gradient, Semiring::SumProd, &[G, Q]);
        let d_probs = pc.contract(out_gradient, value, Semiring::SumProd, &[DV]);
        let diff = pc.map(MapOp::Sub, &[d_probs, delta]);
        let d_scores = pc.map(MapOp::Mul, &[probs, diff]);
        let query_gradient = pc.contract(d_scores, key, Semiring::SumProd, &[S]);
        let key_gradient = pc.contract(d_scores, query, Semiring::SumProd, &[G, Q]);

        pc.output(query_gradient)
            .output(key_gradient)
            .output(value_gradient)
            .output(delta)
            .dynamic(&[B, Q, S]);
        pc
    }

    fn to_bindings(
        &self,
        composition: &ProblemComposition,
    ) -> Result<Vec<OperandBindingSpec>, Decline> {
        let [_, _, _, _, _] = *composition.inputs() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_COMPOSITION_SHAPE,
                cause: None,
            });
        };
        let [_, _, _, _] = *composition.outputs() else {
            return Err(Decline::Broken {
                condition: UNEXPECTED_COMPOSITION_SHAPE,
                cause: None,
            });
        };
        Ok(Vec::new())
    }
}

impl AttentionBackwardProblem {
    /// The element everything is summed in, and the logsumexp and the dot products stored in.
    pub(crate) const SUM: ElemType = ElemType::Float(FloatKind::F32);

    /// The query heads each key head serves: `heads` split evenly over `kv_heads`.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_GROUP_UNEVEN`], where they do not split evenly.
    pub(crate) fn group_of(heads: usize, kv_heads: usize) -> Result<usize, Decline> {
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(ATTENTION_BACKWARD_GROUP_UNEVEN);
        }
        Ok(heads / kv_heads)
    }

    /// What every microkernel of this problem is handed.
    pub(crate) fn work_item(&self) -> AttentionBackwardWorkItem {
        AttentionBackwardWorkItem {
            element: self.element,
            sum: Self::SUM,
            group: self.group,
            head_dim: self.head_dim,
            val_dim: self.val_dim,
        }
    }

    /// Every dimension of the problem at its extent: what a routine partitions.
    pub(crate) fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch),
            (KV, self.num_kv_heads),
            (G, self.group),
            (Q, self.seq_q),
            (S, self.seq_kv),
            (D, self.head_dim),
            (DV, self.val_dim),
        ])
    }

    /// One stage of the operands a walk holds `extent` of along `walked`, a row of each spanning
    /// `D` and `DV`: the keys and values the query walk stages, or the queries and output
    /// gradient the key walk does.
    pub(crate) fn stage(&self, walked: Dimension, extent: usize) -> [StagedOperand; 2] {
        let operand = |row: Dimension, width: usize| {
            StagedOperand::new(
                self.element,
                Space::new(&[(walked, extent), (row, width)]),
                row,
            )
        };
        [operand(D, self.head_dim), operand(DV, self.val_dim)]
    }

    /// The element `operand` is stored in: the logsumexp and the dot products at the sum's, the
    /// rest at the problem's.
    pub(crate) fn elements(&self) -> AttentionBackwardOperands<ElemType> {
        AttentionBackwardOperands::from_fn(|operand| match operand {
            AttentionBackwardOperand::Logsumexp | AttentionBackwardOperand::Delta => Self::SUM,
            _ => self.element,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_compose::ExecutionPlan;
    use cubek_std::devices;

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
        let plan =
            ExecutionPlan::plan_composable(&hw, &problem).expect("backward composition compiles");
        assert!(plan.stages().len() >= 2);
    }
}
