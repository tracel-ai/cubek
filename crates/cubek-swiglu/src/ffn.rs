//! Declarative pure-math [`ProblemComposition`] builders for fused SwiGLU FFN graphs:
//! - paired gate/up projection + SwiGLU (`x @ W_gate_up -> silu(gate) ⊙ up`), with optional `amax`
//! - separate gate & up projections + SwiGLU
//! - full 3-projection SwiGLU FFN (`(silu(x @ W_gate) * (x @ W_up)) @ W_down`)

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_compose::ProblemComposition;
use cubek_std::expr::ReductionAlgebra;

/// Token/row dimension `M`.
pub const M: Dimension = Dimension(0);
/// Input hidden dimension `K`.
pub const K: Dimension = Dimension(1);
/// Paired role dimension `S` (`0` = gate, `1` = up).
pub const S: Dimension = Dimension(2);
/// Intermediate SwiGLU width `N` (half of paired gate/up columns).
pub const N: Dimension = Dimension(3);
/// Down-projection output width `O` (for full 3-projection FFN).
pub const O: Dimension = Dimension(4);

/// Mathematical specification of a fused SwiGLU FFN graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluFfnProblem {
    /// Number of input rows (`M`).
    pub rows: usize,
    /// Input feature width (`K`).
    pub k: usize,
    /// Gated hidden width (`N`, half of paired `[gate | up]` columns).
    pub hidden: usize,
    /// Optional down-projection output width (`O`) for full 3-projection FFN.
    pub out_dim: Option<usize>,
    /// Element type of inputs and outputs.
    pub elem: ElemType,
}

impl SwigluFfnProblem {
    /// Paired gate/up projection fused with SwiGLU:
    /// `gate_up[M, S, N] = x[M, K] @ w_gate_up[K, S, N]`,
    /// `out[M, N] = silu(gate_up[M, 0, N]) * gate_up[M, 1, N]`.
    pub fn paired_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::builder(Space::new(&[
            (M, self.rows),
            (K, self.k),
            (S, 2),
            (N, self.hidden),
        ]));
        let x = pc.input(&[M, K]);
        let w = pc.input(&[K, S, N]);
        let gate_up = pc.contract(Semiring::SumProd, &[K], x, w);
        let out = pc.map(&[gate_up], |e, [_]| {
            let gate = e.restrict(0, S, 0);
            let up = e.restrict(0, S, 1);
            let s = e.silu(gate);
            e.mul(s, up)
        });
        pc.output(out);
        pc.build().expect("valid paired SwiGLU FFN composition")
    }

    /// [`paired_composition`](Self::paired_composition) with an additional per-row `amax`
    /// (`Reduce(MaxAbs)` along `N`) output for dynamic quantization calibration.
    pub fn paired_with_row_amax_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::builder(Space::new(&[
            (M, self.rows),
            (K, self.k),
            (S, 2),
            (N, self.hidden),
        ]));
        let x = pc.input(&[M, K]);
        let w = pc.input(&[K, S, N]);
        let gate_up = pc.contract(Semiring::SumProd, &[K], x, w);
        let gated = pc.map(&[gate_up], |e, [_]| {
            let gate = e.restrict(0, S, 0);
            let up = e.restrict(0, S, 1);
            let s = e.silu(gate);
            e.mul(s, up)
        });
        let row_amax = pc.reduce(ReductionAlgebra::MaxAbs, &[N], gated);
        pc.outputs(&[gated, row_amax]);
        pc.build().expect("valid paired SwiGLU + amax composition")
    }

    /// Separate gate and up projections fused with SwiGLU:
    /// `gate = x @ w_gate`, `up = x @ w_up`, `out = silu(gate) * up`.
    pub fn split_weights_composition(&self) -> ProblemComposition {
        let mut pc =
            ProblemComposition::builder(Space::new(&[(M, self.rows), (K, self.k), (N, self.hidden)]));
        let x = pc.input(&[M, K]);
        let w_gate = pc.input(&[K, N]);
        let w_up = pc.input(&[K, N]);
        let gate = pc.contract(Semiring::SumProd, &[K], x, w_gate);
        let up = pc.contract(Semiring::SumProd, &[K], x, w_up);
        let out = pc.map(&[gate, up], |e, [g, u]| {
            let s = e.silu(g);
            e.mul(s, u)
        });
        pc.output(out);
        pc.build().expect("valid split-weights SwiGLU FFN composition")
    }

    /// Full 3-projection SwiGLU FFN:
    /// `out = (silu(x @ w_gate) * (x @ w_up)) @ w_down`.
    pub fn full_ffn_composition(&self) -> ProblemComposition {
        let out_dim = self.out_dim.unwrap_or(self.k);
        let mut pc = ProblemComposition::builder(Space::new(&[
            (M, self.rows),
            (K, self.k),
            (N, self.hidden),
            (O, out_dim),
        ]));
        let x = pc.input(&[M, K]);
        let w_gate = pc.input(&[K, N]);
        let w_up = pc.input(&[K, N]);
        let w_down = pc.input(&[N, O]);
        let gate = pc.contract(Semiring::SumProd, &[K], x, w_gate);
        let up = pc.contract(Semiring::SumProd, &[K], x, w_up);
        let hidden = pc.map(&[gate, up], |e, [g, u]| {
            let s = e.silu(g);
            e.mul(s, u)
        });
        let out = pc.contract(Semiring::SumProd, &[N], hidden, w_down);
        pc.output(out);
        pc.build().expect("valid full SwiGLU FFN composition")
    }
}
