//! Declarative [`ProblemComposition`] builder for FlashAttention (`MHA`, `GQA`, `MQA`, causal,
//! sliding-window, softcap, and optional `logsumexp` training output).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_compose::ProblemComposition;
use cubek_std::expr::ReductionAlgebra;

use crate::scoring::{AttentionScoring, softmax_prob_expr};

/// Batch dimension `B`.
pub const B: Dimension = Dimension(0);
/// Key/value head dimension `H_kv`.
pub const H_KV: Dimension = Dimension(1);
/// Query heads per KV head (`G = H_q / H_kv`, `1` for MHA).
pub const G: Dimension = Dimension(2);
/// Query sequence length `Q`.
pub const Q: Dimension = Dimension(3);
/// Key/value sequence length `KV`.
pub const KV: Dimension = Dimension(4);
/// Query/key head dimension `D`.
pub const D: Dimension = Dimension(5);
/// Value head dimension `DV`.
pub const DV: Dimension = Dimension(6);

/// Mathematical specification of scaled dot-product attention:
/// `out[B, H_kv, G, Q, DV] = softmax(Q @ K^T * scale + mask) @ V`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionProblem {
    pub batch: usize,
    pub kv_heads: usize,
    pub group_size: usize,
    pub q_len: usize,
    pub kv_len: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub elem: ElemType,
    pub scoring: AttentionScoring,
    /// When true, also writes `logsumexp[B, H_kv, G, Q]` in `f32` for backward passes.
    pub emit_logsumexp: bool,
}

impl AttentionProblem {
    /// Build the declarative FlashAttention [`ProblemComposition`]:
    /// 1. `raw = Contract(SumProd, [D], Q, K)`
    /// 2. `scores = Map(scoring.score_expr(Q, KV), raw)`
    /// 3. `lse = Reduce(OnlineSoftmax, [KV], scores)`
    /// 4. `probs = Map(softmax_prob_expr(), [scores, lse])`
    /// 5. `out = Contract(SumProd, [KV], probs, V)`
    pub fn composition(&self) -> ProblemComposition {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let mut g = ProblemComposition::builder(Space::new(&[
            (B, self.batch),
            (H_KV, self.kv_heads),
            (G, self.group_size),
            (Q, self.q_len),
            (KV, self.kv_len),
            (D, self.head_dim),
            (DV, self.value_dim),
        ]));
        let q = g.input(&[B, H_KV, G, Q, D], self.elem);
        let k = g.input(&[B, H_KV, KV, D], self.elem);
        let v = g.input(&[B, H_KV, KV, DV], self.elem);

        let raw_scores = g.contract(Semiring::SumProd, &[D], q, k, &[B, H_KV, G, Q, KV], f32_ty);
        let scores = g.map(
            &[raw_scores],
            self.scoring.score_expr(Q, KV),
            &[B, H_KV, G, Q, KV],
            f32_ty,
        );
        let lse = g.reduce(ReductionAlgebra::OnlineSoftmax, &[KV], scores, f32_ty);
        if self.emit_logsumexp {
            g.output(lse);
        }
        let probs = g.map(&[scores, lse], softmax_prob_expr(), &[B, H_KV, G, Q, KV], f32_ty);
        let out = g.contract(Semiring::SumProd, &[KV], probs, v, &[B, H_KV, G, Q, DV], self.elem);
        g.output(out);
        g.build().expect("valid attention composition")
    }
}
