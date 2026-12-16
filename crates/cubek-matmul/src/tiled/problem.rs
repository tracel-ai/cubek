//! Declarative [`ProblemComposition`] builder for 2-D and N-D batched matrix multiplication
//! (`out = lhs @ rhs [+ bias]`).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_compose::ProblemComposition;
use cubek_std::expr::ExprTree;

/// Row dimension `M` (for 2-D matrices; shifted by batch rank for batched matmuls).
pub const M: Dimension = Dimension(0);
/// Inner contracted dimension `K`.
pub const K: Dimension = Dimension(1);
/// Column dimension `N`.
pub const N: Dimension = Dimension(2);

/// Mathematical specification of a 2-D or N-D batched matrix multiplication (`lhs @ rhs [+ bias]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulProblem {
    pub batch: Vec<usize>,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub lhs_elem: ElemType,
    pub rhs_elem: ElemType,
    pub out_elem: ElemType,
    pub has_bias: bool,
}

impl MatmulProblem {
    /// Create a 2-D matrix multiplication problem `[m, k] @ [k, n] -> [m, n]`.
    pub fn matrix(m: usize, k: usize, n: usize, elem: ElemType) -> Self {
        Self {
            batch: Vec::new(),
            m,
            k,
            n,
            lhs_elem: elem,
            rhs_elem: elem,
            out_elem: elem,
            has_bias: false,
        }
    }

    /// Create a batched matrix multiplication problem `[batch.., m, k] @ [batch.., k, n] -> [batch.., m, n]`.
    pub fn batched(batch: Vec<usize>, m: usize, k: usize, n: usize, elem: ElemType) -> Self {
        Self {
            batch,
            m,
            k,
            n,
            lhs_elem: elem,
            rhs_elem: elem,
            out_elem: elem,
            has_bias: false,
        }
    }

    /// Attach a fused `[n]` bias addition epilogue (`out = lhs @ rhs + bias`).
    pub fn with_bias(self, has_bias: bool) -> Self {
        Self { has_bias, ..self }
    }

    /// Build the declarative [`ProblemComposition`] over one shared [`Space`].
    pub fn composition(&self) -> ProblemComposition {
        let b_rank = self.batch.len();
        let batch_dims: Vec<Dimension> = (0..b_rank).map(|i| Dimension(i as u8)).collect();
        let dim_m = Dimension(b_rank as u8);
        let dim_k = Dimension((b_rank + 1) as u8);
        let dim_n = Dimension((b_rank + 2) as u8);

        let mut space_pairs: Vec<(Dimension, usize)> = batch_dims
            .iter()
            .copied()
            .zip(self.batch.iter().copied())
            .collect();
        space_pairs.push((dim_m, self.m));
        space_pairs.push((dim_k, self.k));
        space_pairs.push((dim_n, self.n));

        let mut g = ProblemComposition::builder(Space::new(&space_pairs));

        let mut lhs_dims = batch_dims.clone();
        lhs_dims.extend_from_slice(&[dim_m, dim_k]);
        let mut rhs_dims = batch_dims.clone();
        rhs_dims.extend_from_slice(&[dim_k, dim_n]);
        let mut out_dims = batch_dims;
        out_dims.extend_from_slice(&[dim_m, dim_n]);

        let lhs = g.input(&lhs_dims, self.lhs_elem);
        let rhs = g.input(&rhs_dims, self.rhs_elem);
        let prod = g.contract(Semiring::SumProd, &[dim_k], lhs, rhs, &out_dims, self.out_elem);

        if self.has_bias {
            let bias = g.input(&[dim_n], self.out_elem);
            let biased = g.map(&[prod, bias], ExprTree::add(), &out_dims, self.out_elem);
            g.output(biased);
        } else {
            g.output(prod);
        }

        g.build().expect("valid matmul composition")
    }
}
