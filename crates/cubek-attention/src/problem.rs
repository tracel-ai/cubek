//! Declarative pure-math [`ProblemComposition`] builder for FlashAttention (`MHA`, `GQA`, `MQA`,
//! causal, sliding-window, softcap, and optional `logsumexp` training output).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_compose::{ProblemComposition, ProblemFormats};
use cubek_std::expr::ReductionAlgebra;

use crate::scoring::AttentionScoring;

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
    /// Binding-time storage formats matching [`Self::composition`].
    pub fn formats(&self) -> ProblemFormats {
        let outputs = if self.emit_logsumexp {
            vec![ElemType::Float(FloatKind::F32), self.elem]
        } else {
            vec![self.elem]
        };
        ProblemFormats::new(vec![self.elem, self.elem, self.elem], outputs)
    }

    /// Build the pure-math FlashAttention [`ProblemComposition`]:
    /// 1. `raw = Q @ K^T` over `D`
    /// 2. `scores = scale + softcap + mask(raw)`
    /// 3. `lse = OnlineSoftmax(KV, scores)` (optional training output)
    /// 4. `probs = select(scores > -inf, exp(scores - lse), 0)`
    /// 5. `out = probs @ V` over `KV`
    pub fn composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::builder(Space::new(&[
            (B, self.batch),
            (H_KV, self.kv_heads),
            (G, self.group_size),
            (Q, self.q_len),
            (KV, self.kv_len),
            (D, self.head_dim),
            (DV, self.value_dim),
        ]));
        let q = pc.input(&[B, H_KV, G, Q, D]);
        let k = pc.input(&[B, H_KV, KV, D]);
        let v = pc.input(&[B, H_KV, KV, DV]);

        let raw_scores = pc.contract(Semiring::SumProd, &[D], q, k);
        let scores = pc.map(&[raw_scores], |e, [s]| self.scoring.apply(e, s, Q, KV));
        let lse = pc.reduce(ReductionAlgebra::OnlineSoftmax, &[KV], scores);
        if self.emit_logsumexp {
            pc.output(lse);
        }
        let probs = pc.map(&[scores, lse], |e, [s, lse]| {
            let neg_inf = e.constant(f32::NEG_INFINITY);
            let active = e.gt(s, neg_inf);
            let diff = e.sub(s, lse);
            let prob = e.exp(diff);
            let zero = e.constant(0.0);
            e.select(active, prob, zero)
        });
        let out = pc.contract(Semiring::SumProd, &[KV], probs, v);
        pc.output(out);
        pc.build().expect("valid attention composition")
    }
}
