//! Attention scoring options ([`AttentionScoring`], [`AttentionMask`]) lowered into
//! [`ExprTree`]s via [`ExprBuilder`] over the shared attention [`Space`](cubecl::tile::Space).

use cubecl::tile::Dimension;
use cubek_std::expr::{ExprBuilder, ExprId, ExprTree};

/// Visibility mask applied to query-key attention scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttentionMask {
    /// Every key position is visible to every query position.
    #[default]
    Full,
    /// Lower-triangular causal mask (`kv <= q + offset`, where `offset = kv_len - q_len`).
    Causal { offset: i32 },
    /// Causal sliding-window mask (`q + offset - window < kv <= q + offset`).
    SlidingWindow { window: u32, offset: i32 },
}

/// Score scaling, optional logit softcap, and visibility mask for attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionScoring {
    /// Multiplicative score scale (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// Visibility mask over `(q_coord, kv_coord)`.
    pub mask: AttentionMask,
    /// Optional logit softcap (`cap * tanh(score / cap)`).
    pub softcap: Option<f32>,
}

impl AttentionScoring {
    /// Standard scaled dot-product attention (`scale = 1 / sqrt(head_dim)`), unmasked.
    pub fn scaled(head_dim: usize) -> Self {
        Self {
            scale: 1.0 / (head_dim as f32).sqrt(),
            mask: AttentionMask::Full,
            softcap: None,
        }
    }

    /// Standard causal attention with `offset = kv_len - q_len` (0 for prefill, `past` for decode).
    pub fn causal(head_dim: usize, offset: i32) -> Self {
        Self {
            scale: 1.0 / (head_dim as f32).sqrt(),
            mask: AttentionMask::Causal { offset },
            softcap: None,
        }
    }

    /// Attach a logit softcap (`cap * tanh(s / cap)`).
    pub fn with_softcap(mut self, cap: f32) -> Self {
        self.softcap = Some(cap);
        self
    }

    /// Append scaling, optional softcap, and visibility masking onto `raw_score` inside `e`.
    pub fn apply(
        &self,
        e: &mut ExprBuilder,
        raw_score: ExprId,
        q_dim: Dimension,
        kv_dim: Dimension,
    ) -> ExprId {
        let scale = e.constant(self.scale);
        let mut cur = e.mul(raw_score, scale);

        if let Some(cap) = self.softcap {
            let inv_cap = e.constant(1.0 / cap);
            let scaled = e.mul(cur, inv_cap);
            let t = e.tanh(scaled);
            let cap_c = e.constant(cap);
            cur = e.mul(t, cap_c);
        }

        match self.mask {
            AttentionMask::Full => cur,
            AttentionMask::Causal { offset } => {
                let q = e.coord(q_dim);
                let kv = e.coord(kv_dim);
                let off = e.constant(offset as f32);
                let limit = e.add(q, off);
                let visible = e.le(kv, limit);
                let neg_inf = e.constant(f32::NEG_INFINITY);
                e.select(visible, cur, neg_inf)
            }
            AttentionMask::SlidingWindow { window, offset } => {
                let q = e.coord(q_dim);
                let kv = e.coord(kv_dim);
                let off = e.constant(offset as f32);
                let win = e.constant(window as f32);
                let hi = e.add(q, off);
                let lo = e.sub(hi, win);
                let le_hi = e.le(kv, hi);
                let gt_lo = e.gt(kv, lo);
                let visible = e.mul(le_hi, gt_lo);
                let neg_inf = e.constant(f32::NEG_INFINITY);
                e.select(visible, cur, neg_inf)
            }
        }
    }

    /// Build a standalone [`ExprTree`] transforming raw dot-product scores `input[0]` into masked,
    /// scaled logits over `(q_dim, kv_dim)`.
    pub fn score_expr(&self, q_dim: Dimension, kv_dim: Dimension) -> ExprTree {
        let mut e = ExprTree::builder();
        let raw = e.input(0);
        let root = self.apply(&mut e, raw, q_dim, kv_dim);
        e.finish(root)
    }
}
