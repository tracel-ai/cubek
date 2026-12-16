//! Declarative pure-math [`ProblemComposition`] builder for FlashAttention backward (`dQ`, `dK`,
//! `dV`).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_attention::AttentionScoring;
use cubek_compose::{ProblemComposition, ProblemFormats};

/// Batch dimension `B`.
pub const B: Dimension = Dimension(0);
/// Head dimension `H`.
pub const H: Dimension = Dimension(1);
/// Query sequence length `Q`.
pub const Q: Dimension = Dimension(2);
/// Key/value sequence length `KV`.
pub const KV: Dimension = Dimension(3);
/// Query/key head dimension `D`.
pub const D: Dimension = Dimension(4);
/// Value head dimension `DV`.
pub const DV: Dimension = Dimension(5);

/// Mathematical specification of FlashAttention backward pass computing `(dQ, dK, dV)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionBackwardProblem {
    pub batch: usize,
    pub heads: usize,
    pub q_len: usize,
    pub kv_len: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub elem: ElemType,
    pub scoring: AttentionScoring,
}

impl AttentionBackwardProblem {
    /// Binding-time storage formats matching [`Self::composition`].
    pub fn formats(&self) -> ProblemFormats {
        let f32_ty = ElemType::Float(FloatKind::F32);
        ProblemFormats::new(
            vec![self.elem, self.elem, self.elem, self.elem, self.elem, f32_ty],
            vec![self.elem, self.elem, self.elem],
        )
    }

    /// Build the pure-math FlashAttention backward [`ProblemComposition`]:
    /// - `delta = sum_dv(dO * O)`
    /// - `P = exp(score(Q @ K^T) - lse)` (0 on masked entries)
    /// - `dV = P^T @ dO`
    /// - `dS = scale * P * (dO @ V^T - delta)`
    /// - `dQ = dS @ K`, `dK = dS^T @ Q`
    pub fn composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::builder(Space::new(&[
            (B, self.batch),
            (H, self.heads),
            (Q, self.q_len),
            (KV, self.kv_len),
            (D, self.head_dim),
            (DV, self.value_dim),
        ]));
        let q = pc.input(&[B, H, Q, D]);
        let k = pc.input(&[B, H, KV, D]);
        let v = pc.input(&[B, H, KV, DV]);
        let out = pc.input(&[B, H, Q, DV]);
        let d_out = pc.input(&[B, H, Q, DV]);
        let lse = pc.input(&[B, H, Q]);

        let do_o = pc.map(&[d_out, out], |e, [do_v, o]| e.mul(do_v, o));
        let delta = pc.reduce(Monoid::Sum, &[DV], do_o);

        let raw_scores = pc.contract(Semiring::SumProd, &[D], q, k);
        let scores = pc.map(&[raw_scores], |e, [s]| self.scoring.apply(e, s, Q, KV));
        let probs = pc.map(&[scores, lse], |e, [s, lse]| {
            let neg_inf = e.constant(f32::NEG_INFINITY);
            let visible = e.gt(s, neg_inf);
            let diff = e.sub(s, lse);
            let prob = e.exp(diff);
            let zero = e.constant(0.0);
            e.select(visible, prob, zero)
        });

        let d_p = pc.contract(Semiring::SumProd, &[DV], d_out, v);
        let d_s = pc.map(&[probs, d_p, delta], |e, [p, dp, delta]| {
            let diff = e.sub(dp, delta);
            let pd = e.mul(p, diff);
            let sc = e.constant(self.scoring.scale);
            e.mul(pd, sc)
        });
        let d_q = pc.contract(Semiring::SumProd, &[KV], d_s, k);
        let d_k = pc.contract(Semiring::SumProd, &[Q], d_s, q);
        let d_v = pc.contract(Semiring::SumProd, &[Q], probs, d_out);

        pc.outputs(&[d_q, d_k, d_v]);
        pc.build().expect("valid attention backward composition")
    }
}
