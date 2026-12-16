//! Declarative [`ProblemComposition`] builder for tensor reductions along one axis.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_compose::{ProblemComposition, ProblemFormats};
use cubek_std::expr::ReductionAlgebra;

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
    /// Build the pure-math [`ProblemComposition`] for this reduction.
    pub fn composition(&self) -> ProblemComposition {
        let dims: Vec<Dimension> = (0..self.shape.len()).map(|i| Dimension(i as u8)).collect();
        let pairs: Vec<(Dimension, usize)> =
            dims.iter().copied().zip(self.shape.iter().copied()).collect();
        let mut pc = ProblemComposition::builder(Space::new(&pairs));

        let x = pc.input(&dims);
        let red_dim = dims[self.axis];

        let out = match self.op {
            ReduceOp::Sum => pc.reduce(Monoid::Sum, &[red_dim], x),
            ReduceOp::Prod => pc.reduce(Monoid::Prod, &[red_dim], x),
            ReduceOp::Max => pc.reduce(Monoid::Max, &[red_dim], x),
            ReduceOp::Min => pc.reduce(Monoid::Min, &[red_dim], x),
            ReduceOp::MaxAbs => pc.reduce(ReductionAlgebra::MaxAbs, &[red_dim], x),
            ReduceOp::SumOfSquares => pc.reduce(ReductionAlgebra::SumOfSquares, &[red_dim], x),
            ReduceOp::ArgMax => pc.reduce(ReductionAlgebra::ArgMax, &[red_dim], x),
            ReduceOp::ArgMin => pc.reduce(ReductionAlgebra::ArgMin, &[red_dim], x),
            ReduceOp::WelfordVariance => pc.reduce(ReductionAlgebra::Welford, &[red_dim], x),
            ReduceOp::LogSumExp => pc.reduce(ReductionAlgebra::OnlineSoftmax, &[red_dim], x),
            ReduceOp::TopK { k } => pc.reduce(ReductionAlgebra::TopK { k }, &[red_dim], x),
            ReduceOp::Mean => {
                let sum = pc.reduce(Monoid::Sum, &[red_dim], x);
                let inv_n = 1.0f32 / (self.shape[self.axis].max(1) as f32);
                pc.map(&[sum], |e, [s]| {
                    let factor = e.constant(inv_n);
                    e.mul(s, factor)
                })
            }
            ReduceOp::Any => {
                let flag = pc.map(&[x], |e, [v]| {
                    let abs_v = e.abs(v);
                    let zero = e.constant(0.0);
                    let one = e.constant(1.0);
                    let gt = e.gt(abs_v, zero);
                    e.select(gt, one, zero)
                });
                pc.reduce(Monoid::Max, &[red_dim], flag)
            }
            ReduceOp::All => {
                let flag = pc.map(&[x], |e, [v]| {
                    let abs_v = e.abs(v);
                    let zero = e.constant(0.0);
                    let one = e.constant(1.0);
                    let gt = e.gt(abs_v, zero);
                    e.select(gt, one, zero)
                });
                pc.reduce(Monoid::Min, &[red_dim], flag)
            }
        };

        pc.output(out);
        pc.build().expect("valid reduce composition")
    }

    /// Binding-time element formats corresponding to [`Self::composition`].
    pub fn formats(&self) -> ProblemFormats {
        ProblemFormats::new(vec![self.in_elem], vec![self.out_elem])
    }
}
