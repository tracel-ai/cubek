//! Declarative [`ProblemComposition`] builder for FlashAttention backward (`dQ`, `dK`, `dV`).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_attention::AttentionScoring;
use cubek_compose::ProblemComposition;
use cubek_std::expr::ExprTree;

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
    /// Build the declarative FlashAttention backward [`ProblemComposition`]:
    /// - `delta = sum_dv(dO * O)`
    /// - `P = exp(score(Q @ K^T) - lse)` (0 on masked entries)
    /// - `dV = P^T @ dO`
    /// - `dS = scale * P * (dO @ V^T - delta)`
    /// - `dQ = dS @ K`, `dK = dS^T @ Q`
    pub fn composition(&self) -> ProblemComposition {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let mut g = ProblemComposition::builder(Space::new(&[
            (B, self.batch),
            (H, self.heads),
            (Q, self.q_len),
            (KV, self.kv_len),
            (D, self.head_dim),
            (DV, self.value_dim),
        ]));
        let q = g.input(&[B, H, Q, D], self.elem);
        let k = g.input(&[B, H, KV, D], self.elem);
        let v = g.input(&[B, H, KV, DV], self.elem);
        let out = g.input(&[B, H, Q, DV], self.elem);
        let d_out = g.input(&[B, H, Q, DV], self.elem);
        let lse = g.input(&[B, H, Q], f32_ty);

        let do_o = g.map(&[d_out, out], ExprTree::mul(), &[B, H, Q, DV], f32_ty);
        let delta = g.reduce(Monoid::Sum, &[DV], do_o, f32_ty);

        let raw_scores = g.contract(Semiring::SumProd, &[D], q, k, &[B, H, Q, KV], f32_ty);
        let scores = g.map(
            &[raw_scores],
            self.scoring.score_expr(Q, KV),
            &[B, H, Q, KV],
            f32_ty,
        );
        let probs = g.map(&[scores, lse], softmax_prob_expr(), &[B, H, Q, KV], f32_ty);

        let d_p = g.contract(Semiring::SumProd, &[DV], d_out, v, &[B, H, Q, KV], f32_ty);
        let d_s = g.map(
            &[probs, d_p, delta],
            score_grad_expr(self.scoring.scale),
            &[B, H, Q, KV],
            f32_ty,
        );
        let d_q = g.contract(Semiring::SumProd, &[KV], d_s, k, &[B, H, Q, D], self.elem);
        let d_k = g.contract(Semiring::SumProd, &[Q], d_s, q, &[B, H, KV, D], self.elem);
        let d_v = g.contract(Semiring::SumProd, &[Q], probs, d_out, &[B, H, KV, DV], self.elem);

        g.outputs(&[d_q, d_k, d_v]);
        g.build().expect("valid attention backward composition")
    }
}

fn softmax_prob_expr() -> ExprTree {
    let mut e = ExprTree::builder();
    let s = e.input(0);
    let lse = e.input(1);
    let neg_inf = e.constant(f32::NEG_INFINITY);
    let zero = e.constant(0.0);
    let visible = e.gt(s, neg_inf);
    let diff = e.sub(s, lse);
    let prob = e.exp(diff);
    let out = e.select(visible, prob, zero);
    e.finish(out)
}

fn score_grad_expr(scale: f32) -> ExprTree {
    let mut e = ExprTree::builder();
    let p = e.input(0);
    let dp = e.input(1);
    let delta = e.input(2);
    let sc = e.constant(scale);
    let diff = e.sub(dp, delta);
    let pd = e.mul(p, diff);
    let out = e.mul(pd, sc);
    e.finish(out)
}
