//! Declarative [`ProblemComposition`] builder for tensor reductions along one axis.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_compose::ProblemComposition;
use cubek_std::expr::{ExprTree, ReductionAlgebra};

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
    pub fn composition(&self) -> ProblemComposition {
        let dims: Vec<Dimension> = (0..self.shape.len()).map(|i| Dimension(i as u8)).collect();
        let pairs: Vec<(Dimension, usize)> =
            dims.iter().copied().zip(self.shape.iter().copied()).collect();
        let mut g = ProblemComposition::builder(Space::new(&pairs));

        let x = g.input(&dims, self.in_elem);
        let red_dim = dims[self.axis];
        let out_dims: Vec<Dimension> = dims.iter().copied().filter(|&d| d != red_dim).collect();
        let f32_ty = ElemType::Float(FloatKind::F32);

        let out = match self.op {
            ReduceOp::Sum => g.reduce(Monoid::Sum, &[red_dim], x, self.out_elem),
            ReduceOp::Prod => g.reduce(Monoid::Prod, &[red_dim], x, self.out_elem),
            ReduceOp::Max => g.reduce(Monoid::Max, &[red_dim], x, self.out_elem),
            ReduceOp::Min => g.reduce(Monoid::Min, &[red_dim], x, self.out_elem),
            ReduceOp::MaxAbs => g.reduce(ReductionAlgebra::MaxAbs, &[red_dim], x, self.out_elem),
            ReduceOp::SumOfSquares => {
                g.reduce(ReductionAlgebra::SumOfSquares, &[red_dim], x, self.out_elem)
            }
            ReduceOp::ArgMax => g.reduce(ReductionAlgebra::ArgMax, &[red_dim], x, self.out_elem),
            ReduceOp::ArgMin => g.reduce(ReductionAlgebra::ArgMin, &[red_dim], x, self.out_elem),
            ReduceOp::WelfordVariance => {
                g.reduce(ReductionAlgebra::Welford, &[red_dim], x, self.out_elem)
            }
            ReduceOp::LogSumExp => {
                g.reduce(ReductionAlgebra::OnlineSoftmax, &[red_dim], x, self.out_elem)
            }
            ReduceOp::TopK { k } => {
                g.reduce(ReductionAlgebra::TopK { k }, &[red_dim], x, self.out_elem)
            }
            ReduceOp::Mean => {
                let sum = g.reduce(Monoid::Sum, &[red_dim], x, f32_ty);
                let inv_n = 1.0f32 / (self.shape[self.axis].max(1) as f32);
                g.map(&[sum], scale_expr(inv_n), &out_dims, self.out_elem)
            }
            ReduceOp::Any => {
                let flag = g.map(&[x], nonzero_flag_expr(), &dims, f32_ty);
                g.reduce(Monoid::Max, &[red_dim], flag, self.out_elem)
            }
            ReduceOp::All => {
                let flag = g.map(&[x], nonzero_flag_expr(), &dims, f32_ty);
                g.reduce(Monoid::Min, &[red_dim], flag, self.out_elem)
            }
        };

        g.output(out);
        g.build().expect("valid reduce composition")
    }
}

fn scale_expr(factor: f32) -> ExprTree {
    let mut e = ExprTree::builder();
    let x = e.input(0);
    let c = e.constant(factor);
    let out = e.mul(x, c);
    e.finish(out)
}

fn nonzero_flag_expr() -> ExprTree {
    let mut e = ExprTree::builder();
    let x = e.input(0);
    let abs_x = e.abs(x);
    let zero = e.constant(0.0);
    let one = e.constant(1.0);
    let gt = e.gt(abs_x, zero);
    let out = e.select(gt, one, zero);
    e.finish(out)
}
