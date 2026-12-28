//! The problem a routine computes.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_compose::problem::MapOp;
use cubek_compose::{Composable, CompositionRecorder};
use cubek_microkernel::dual_contract::{B, D, DV, G, KV, Q, S};
use cubek_microkernel::dual_contract_grad::{
    DualContractGradOperand, DualContractGradOperands, DualContractGradWorkItem,
};
use cubek_std::algebra::Algebra;
use cubek_std::band::BandVisibility as AttentionVisibility;
use cubek_std::microkernel::StagedOperand;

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
    pub elem_alignments: DualContractGradOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: DualContractGradOperands<u64>,
}

impl Composable for AttentionBackwardProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[
            (B, self.batch),
            (KV, self.num_kv_heads),
            (G, self.group),
            (Q, self.seq_q),
            (S, self.seq_kv),
            (D, self.head_dim),
            (DV, self.val_dim),
        ]);
        let query = recorder.input(&[B, KV, G, Q, D]);
        let key = recorder.input(&[B, KV, S, D]);
        let value = recorder.input(&[B, KV, S, DV]);
        let out = recorder.input(&[B, KV, G, Q, DV]);
        let out_gradient = recorder.input(&[B, KV, G, Q, DV]);

        let out_mul = recorder.map(MapOp::Mul, &[out, out_gradient]);
        let delta = recorder.reduce(out_mul, Monoid::Sum, &[DV]);
        let scores = recorder.contract(query, key, Semiring::SumProd, &[D]);
        let probs = recorder.reduce(scores, Algebra::OnlineSoftmax, &[S]);
        let value_gradient = recorder.contract(probs, out_gradient, Semiring::SumProd, &[G, Q]);
        let d_probs = recorder.contract(out_gradient, value, Semiring::SumProd, &[DV]);
        let diff = recorder.map(MapOp::Sub, &[d_probs, delta]);
        let d_scores = recorder.map(MapOp::Mul, &[probs, diff]);
        let query_gradient = recorder.contract(d_scores, key, Semiring::SumProd, &[S]);
        let key_gradient = recorder.contract(d_scores, query, Semiring::SumProd, &[G, Q]);

        recorder
            .output(query_gradient)
            .output(key_gradient)
            .output(value_gradient)
            .output(delta)
            .dynamic(&[B, Q, S]);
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
    pub(crate) fn work_item(&self) -> DualContractGradWorkItem {
        DualContractGradWorkItem {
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
    pub(crate) fn elements(&self) -> DualContractGradOperands<ElemType> {
        DualContractGradOperands::from_fn(|operand| match operand {
            DualContractGradOperand::Logsumexp | DualContractGradOperand::RowDot => Self::SUM,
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
            visibility: AttentionVisibility::All,
            element: ElemType::Float(FloatKind::F16),
            elem_alignments: DualContractGradOperands::from_fn(|_| ElemAlignment::dense_rows(8)),
            start_bytes: DualContractGradOperands::from_fn(|_| 0),
        };
        let plan =
            ExecutionPlan::plan_composable(&hw, &problem).expect("backward composition compiles");
        assert!(plan.stages().len() >= 2);
    }
}
