//! Declarative [`ProblemComposition`] builder for 2-D and N-D batched matrix multiplication
//! (`out = lhs @ rhs [+ bias]`).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_compose::{ProblemComposition, ProblemFormats};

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

    /// Build the pure-math [`ProblemComposition`] over one shared [`Space`].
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

        let mut pc = ProblemComposition::builder(Space::new(&space_pairs));

        let mut lhs_dims = batch_dims.clone();
        lhs_dims.extend_from_slice(&[dim_m, dim_k]);
        let mut rhs_dims = batch_dims;
        rhs_dims.extend_from_slice(&[dim_k, dim_n]);

        let lhs = pc.input(&lhs_dims);
        let rhs = pc.input(&rhs_dims);
        let prod = pc.contract(Semiring::SumProd, &[dim_k], lhs, rhs);

        if self.has_bias {
            let bias = pc.input(&[dim_n]);
            let biased = pc.map(&[prod, bias], |e, [p, b]| e.add(p, b));
            pc.output(biased);
        } else {
            pc.output(prod);
        }

        pc.build().expect("valid matmul composition")
    }

    /// Binding-time element formats corresponding to [`Self::composition`].
    pub fn formats(&self) -> ProblemFormats {
        let mut inputs = vec![self.lhs_elem, self.rhs_elem];
        if self.has_bias {
            inputs.push(self.out_elem);
        }
        ProblemFormats::new(inputs, vec![self.out_elem])
    }
}
