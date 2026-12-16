//! Declarative [`ProblemComposition`] builder for FlashAttention backward (`dQ`, `dK`, `dV`).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_attention::AttentionScoring;
use cubek_compose::{ProblemComposition, ValueSpec};
use cubek_std::expr::{BinaryOp, ExprId, ExprInput, ExprNode, ExprTree, ReductionAlgebra, UnaryOp};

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
        let space = Space::new(&[
            (B, self.batch),
            (H, self.heads),
            (Q, self.q_len),
            (KV, self.kv_len),
            (D, self.head_dim),
            (DV, self.value_dim),
        ]);
        let mut comp = ProblemComposition::new(space);
        let q = comp.add_input(ValueSpec::input(vec![B, H, Q, D], self.elem));
        let k = comp.add_input(ValueSpec::input(vec![B, H, KV, D], self.elem));
        let v = comp.add_input(ValueSpec::input(vec![B, H, KV, DV], self.elem));
        let out = comp.add_input(ValueSpec::input(vec![B, H, Q, DV], self.elem));
        let d_out = comp.add_input(ValueSpec::input(vec![B, H, Q, DV], self.elem));
        let lse = comp.add_input(ValueSpec::input(vec![B, H, Q], f32_ty));

        let do_o = comp.map(
            vec![d_out, out],
            ExprTree::mul(),
            ValueSpec::intermediate(vec![B, H, Q, DV], f32_ty),
        );
        let delta = comp.reduce(ReductionAlgebra::Scalar(Monoid::Sum), vec![DV], do_o, f32_ty);

        let raw_scores = comp.contract(Semiring::SumProd, vec![D], q, k, f32_ty);
        let scores = comp.map(
            vec![raw_scores],
            self.scoring.score_expr(Q, KV),
            ValueSpec::intermediate(vec![B, H, Q, KV], f32_ty),
        );
        let probs = comp.map(
            vec![scores, lse],
            softmax_prob_expr(),
            ValueSpec::intermediate(vec![B, H, Q, KV], f32_ty),
        );

        let d_p = comp.contract(Semiring::SumProd, vec![DV], d_out, v, f32_ty);
        let d_s = comp.map(
            vec![probs, d_p, delta],
            score_grad_expr(self.scoring.scale),
            ValueSpec::intermediate(vec![B, H, Q, KV], f32_ty),
        );
        let d_q = comp.contract(Semiring::SumProd, vec![KV], d_s, k, self.elem);
        let d_k = comp.contract(Semiring::SumProd, vec![Q], d_s, q, self.elem);
        let d_v = comp.contract(Semiring::SumProd, vec![Q], probs, d_out, self.elem);

        comp.mark_output(d_q);
        comp.mark_output(d_k);
        comp.mark_output(d_v);
        comp
    }
}

/// `exp(s - lse)` guarded against masked `-inf` entries.
fn softmax_prob_expr() -> ExprTree {
    ExprTree {
        nodes: vec![
            ExprNode::Input(ExprInput(0)),
            ExprNode::Input(ExprInput(1)),
            ExprNode::ConstantBits(f32::NEG_INFINITY.to_bits()),
            ExprNode::Binary {
                op: BinaryOp::Gt,
                lhs: ExprId(0),
                rhs: ExprId(2),
            },
            ExprNode::Binary {
                op: BinaryOp::Sub,
                lhs: ExprId(0),
                rhs: ExprId(1),
            },
            ExprNode::Unary {
                op: UnaryOp::Exp,
                operand: ExprId(4),
            },
            ExprNode::ConstantBits(0.0f32.to_bits()),
            ExprNode::Select {
                cond: ExprId(3),
                then_val: ExprId(5),
                else_val: ExprId(6),
            },
        ],
        root: ExprId(7),
    }
}

/// `scale * P * (dP - delta)` over `inputs = [P, dP, delta]`.
fn score_grad_expr(scale: f32) -> ExprTree {
    ExprTree {
        nodes: vec![
            ExprNode::Input(ExprInput(0)),                 // 0: P
            ExprNode::Input(ExprInput(1)),                 // 1: dP
            ExprNode::Input(ExprInput(2)),                 // 2: delta
            ExprNode::ConstantBits(scale.to_bits()),       // 3: scale
            ExprNode::Binary {
                op: BinaryOp::Sub,
                lhs: ExprId(1),
                rhs: ExprId(2),
            },                                             // 4: dP - delta
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs: ExprId(0),
                rhs: ExprId(4),
            },                                             // 5: P * (dP - delta)
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs: ExprId(5),
                rhs: ExprId(3),
            },                                             // 6: scale * P * (dP - delta)
        ],
        root: ExprId(6),
    }
}
