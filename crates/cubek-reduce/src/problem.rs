//! Declarative [`ProblemComposition`] builder for tensor reductions along one or more axes.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_compose::{ProblemComposition, ValueSpec};
use cubek_std::expr::{BinaryOp, ExprId, ExprInput, ExprNode, ExprTree, ReductionAlgebra, UnaryOp};

/// Supported reduction operations expressed over [`ProblemComposition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Prod,
    Mean,
    Max,
    Min,
    MaxAbs,
    SumOfSquares,
    ArgMax,
    ArgMin,
    WelfordVariance,
    LogSumExp,
    Any,
    All,
    TopK { k: u32 },
}

/// Mathematical specification of a reduction along `axis` of a tensor with `shape`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceProblem {
    pub shape: Vec<usize>,
    pub axis: usize,
    pub op: ReduceOp,
    pub in_elem: ElemType,
    pub out_elem: ElemType,
}

impl ReduceProblem {
    /// Build the declarative [`ProblemComposition`] for this reduction.
    ///
    /// Note: when all dimensions are reduced (rank-1 full reduction), the output is a 0-D scalar
    /// value in `Space` (mapped to a 1-element `[1]` buffer at launch time via a size-1 batch dim
    /// when needed).
    pub fn composition(&self) -> ProblemComposition {
        let dims: Vec<Dimension> = (0..self.shape.len())
            .map(|i| Dimension(i as u8))
            .collect();
        let pairs: Vec<(Dimension, usize)> =
            dims.iter().copied().zip(self.shape.iter().copied()).collect();
        let space = Space::new(&pairs);
        let mut comp = ProblemComposition::new(space);

        let x = comp.add_input(ValueSpec::input(dims.clone(), self.in_elem));
        let red_dim = dims[self.axis];
        let out_dims: Vec<Dimension> = dims
            .iter()
            .copied()
            .filter(|&d| d != red_dim)
            .collect();
        let f32_ty = ElemType::Float(FloatKind::F32);

        let out = match self.op {
            ReduceOp::Sum => {
                comp.reduce(ReductionAlgebra::Scalar(Monoid::Sum), vec![red_dim], x, self.out_elem)
            }
            ReduceOp::Prod => {
                comp.reduce(ReductionAlgebra::Scalar(Monoid::Prod), vec![red_dim], x, self.out_elem)
            }
            ReduceOp::Max => {
                comp.reduce(ReductionAlgebra::Scalar(Monoid::Max), vec![red_dim], x, self.out_elem)
            }
            ReduceOp::Min => {
                comp.reduce(ReductionAlgebra::Scalar(Monoid::Min), vec![red_dim], x, self.out_elem)
            }
            ReduceOp::MaxAbs => {
                comp.reduce(ReductionAlgebra::MaxAbs, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::SumOfSquares => {
                comp.reduce(ReductionAlgebra::SumOfSquares, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::ArgMax => {
                comp.reduce(ReductionAlgebra::ArgMax, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::ArgMin => {
                comp.reduce(ReductionAlgebra::ArgMin, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::WelfordVariance => {
                comp.reduce(ReductionAlgebra::Welford, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::LogSumExp => {
                comp.reduce(ReductionAlgebra::OnlineSoftmax, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::TopK { k } => {
                comp.reduce(ReductionAlgebra::TopK { k }, vec![red_dim], x, self.out_elem)
            }
            ReduceOp::Mean => {
                let sum = comp.reduce(ReductionAlgebra::Scalar(Monoid::Sum), vec![red_dim], x, f32_ty);
                let inv_n = 1.0f32 / (self.shape[self.axis].max(1) as f32);
                comp.map(
                    vec![sum],
                    scale_expr(inv_n),
                    ValueSpec::intermediate(out_dims, self.out_elem),
                )
            }
            ReduceOp::Any => {
                let flag = comp.map(
                    vec![x],
                    nonzero_flag_expr(),
                    ValueSpec::intermediate(dims, f32_ty),
                );
                comp.reduce(ReductionAlgebra::Scalar(Monoid::Max), vec![red_dim], flag, self.out_elem)
            }
            ReduceOp::All => {
                let flag = comp.map(
                    vec![x],
                    nonzero_flag_expr(),
                    ValueSpec::intermediate(dims, f32_ty),
                );
                comp.reduce(ReductionAlgebra::Scalar(Monoid::Min), vec![red_dim], flag, self.out_elem)
            }
        };

        comp.mark_output(out);
        comp
    }
}

fn scale_expr(factor: f32) -> ExprTree {
    ExprTree {
        nodes: vec![
            ExprNode::Input(ExprInput(0)),
            ExprNode::ConstantBits(factor.to_bits()),
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs: ExprId(0),
                rhs: ExprId(1),
            },
        ],
        root: ExprId(2),
    }
}

fn nonzero_flag_expr() -> ExprTree {
    ExprTree {
        nodes: vec![
            ExprNode::Input(ExprInput(0)),
            ExprNode::Unary {
                op: UnaryOp::Abs,
                operand: ExprId(0),
            },
            ExprNode::ConstantBits(0.0f32.to_bits()),
            ExprNode::Binary {
                op: BinaryOp::Gt,
                lhs: ExprId(1),
                rhs: ExprId(2),
            },
            ExprNode::ConstantBits(1.0f32.to_bits()),
            ExprNode::Select {
                cond: ExprId(3),
                then_val: ExprId(4),
                else_val: ExprId(2),
            },
        ],
        root: ExprId(5),
    }
}
