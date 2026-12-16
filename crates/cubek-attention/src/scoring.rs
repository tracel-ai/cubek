//! Attention scoring options ([`AttentionScoring`], [`AttentionMask`]) lowered into
//! [`ExprTree`]s over the shared attention [`Space`](cubecl::tile::Space).

use cubecl::tile::Dimension;
use cubek_std::expr::{BinaryOp, ExprId, ExprInput, ExprNode, ExprTree, UnaryOp};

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

    /// Build the [`ExprTree`] transforming raw dot-product scores `input[0]` into masked, scaled
    /// logits over `(q_dim, kv_dim)`.
    pub fn score_expr(&self, q_dim: Dimension, kv_dim: Dimension) -> ExprTree {
        let mut nodes = vec![
            ExprNode::Input(ExprInput(0)),
            ExprNode::ConstantBits(self.scale.to_bits()),
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs: ExprId(0),
                rhs: ExprId(1),
            },
        ];
        let mut cur = ExprId(2);

        if let Some(cap) = self.softcap {
            let cap_id = push(&mut nodes, ExprNode::ConstantBits(cap.to_bits()));
            let inv_cap = push(&mut nodes, ExprNode::ConstantBits((1.0 / cap).to_bits()));
            let div = push(
                &mut nodes,
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: cur,
                    rhs: inv_cap,
                },
            );
            let t = push(
                &mut nodes,
                ExprNode::Unary {
                    op: UnaryOp::Tanh,
                    operand: div,
                },
            );
            cur = push(
                &mut nodes,
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs: t,
                    rhs: cap_id,
                },
            );
        }

        match self.mask {
            AttentionMask::Full => {}
            AttentionMask::Causal { offset } => {
                let q = push(&mut nodes, ExprNode::Coord(q_dim));
                let kv = push(&mut nodes, ExprNode::Coord(kv_dim));
                let off = push(&mut nodes, ExprNode::ConstantBits((offset as f32).to_bits()));
                let limit = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Add,
                        lhs: q,
                        rhs: off,
                    },
                );
                let visible = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Le,
                        lhs: kv,
                        rhs: limit,
                    },
                );
                let neg_inf = push(
                    &mut nodes,
                    ExprNode::ConstantBits(f32::NEG_INFINITY.to_bits()),
                );
                cur = push(
                    &mut nodes,
                    ExprNode::Select {
                        cond: visible,
                        then_val: cur,
                        else_val: neg_inf,
                    },
                );
            }
            AttentionMask::SlidingWindow { window, offset } => {
                let q = push(&mut nodes, ExprNode::Coord(q_dim));
                let kv = push(&mut nodes, ExprNode::Coord(kv_dim));
                let off = push(&mut nodes, ExprNode::ConstantBits((offset as f32).to_bits()));
                let win = push(&mut nodes, ExprNode::ConstantBits((window as f32).to_bits()));
                let hi = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Add,
                        lhs: q,
                        rhs: off,
                    },
                );
                let lo = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Sub,
                        lhs: hi,
                        rhs: win,
                    },
                );
                let le_hi = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Le,
                        lhs: kv,
                        rhs: hi,
                    },
                );
                let gt_lo = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Gt,
                        lhs: kv,
                        rhs: lo,
                    },
                );
                let visible = push(
                    &mut nodes,
                    ExprNode::Binary {
                        op: BinaryOp::Mul,
                        lhs: le_hi,
                        rhs: gt_lo,
                    },
                );
                let neg_inf = push(
                    &mut nodes,
                    ExprNode::ConstantBits(f32::NEG_INFINITY.to_bits()),
                );
                cur = push(
                    &mut nodes,
                    ExprNode::Select {
                        cond: visible,
                        then_val: cur,
                        else_val: neg_inf,
                    },
                );
            }
        }

        ExprTree { nodes, root: cur }
    }
}

/// Build the softmax probability map `exp(scores - lse)` (0 where `scores == -inf`).
pub(crate) fn softmax_prob_expr() -> ExprTree {
    // input[0] = scores, input[1] = lse
    let nodes = vec![
        ExprNode::Input(ExprInput(0)),                         // 0: s
        ExprNode::Input(ExprInput(1)),                         // 1: lse
        ExprNode::ConstantBits(f32::NEG_INFINITY.to_bits()),   // 2: -inf
        ExprNode::Binary {
            op: BinaryOp::Gt,
            lhs: ExprId(0),
            rhs: ExprId(2),
        },                                                     // 3: s > -inf
        ExprNode::Binary {
            op: BinaryOp::Sub,
            lhs: ExprId(0),
            rhs: ExprId(1),
        },                                                     // 4: s - lse
        ExprNode::Unary {
            op: UnaryOp::Exp,
            operand: ExprId(4),
        },                                                     // 5: exp(s - lse)
        ExprNode::ConstantBits(0.0f32.to_bits()),              // 6: 0.0
        ExprNode::Select {
            cond: ExprId(3),
            then_val: ExprId(5),
            else_val: ExprId(6),
        },                                                     // 7: prob
    ];
    ExprTree {
        nodes,
        root: ExprId(7),
    }
}

fn push(nodes: &mut Vec<ExprNode>, node: ExprNode) -> ExprId {
    let id = ExprId(nodes.len() as u16);
    nodes.push(node);
    id
}
