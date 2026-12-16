//! Declarative [`ProblemComposition`] builders for fused SwiGLU FFN graphs:
//! - paired gate/up projection + SwiGLU (`x @ W_gate_up -> silu(gate) ⊙ up`), with optional `amax`
//! - separate gate & up projections + SwiGLU
//! - full 3-projection SwiGLU FFN (`(silu(x @ W_gate) * (x @ W_up)) @ W_down`)

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Semiring, Space};
use cubek_compose::ProblemComposition;
use cubek_std::expr::ReductionAlgebra;

use crate::problem::{swiglu_expr, swiglu_paired_expr};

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
        let mut g = ProblemComposition::builder(Space::new(&[
            (M, self.rows),
            (K, self.k),
            (S, 2),
            (N, self.hidden),
        ]));
        let x = g.input(&[M, K], self.elem);
        let w = g.input(&[K, S, N], self.elem);
        let gate_up = g.contract(Semiring::SumProd, &[K], x, w, &[M, S, N], self.elem);
        let out = g.map(&[gate_up], swiglu_paired_expr(S), &[M, N], self.elem);
        g.output(out);
        g.build().expect("valid paired SwiGLU FFN composition")
    }

    /// [`paired_composition`](Self::paired_composition) with an additional per-row `amax`
    /// (`Reduce(MaxAbs)` along `N`) output for dynamic quantization calibration.
    pub fn paired_with_row_amax_composition(&self) -> ProblemComposition {
        let mut g = ProblemComposition::builder(Space::new(&[
            (M, self.rows),
            (K, self.k),
            (S, 2),
            (N, self.hidden),
        ]));
        let x = g.input(&[M, K], self.elem);
        let w = g.input(&[K, S, N], self.elem);
        let gate_up = g.contract(Semiring::SumProd, &[K], x, w, &[M, S, N], self.elem);
        let gated = g.map(&[gate_up], swiglu_paired_expr(S), &[M, N], self.elem);
        let row_amax = g.reduce(
            ReductionAlgebra::MaxAbs,
            &[N],
            gated,
            ElemType::Float(FloatKind::F32),
        );
        g.outputs(&[gated, row_amax]);
        g.build().expect("valid paired SwiGLU + amax composition")
    }

    /// Separate gate and up projections fused with SwiGLU:
    /// `gate = x @ w_gate`, `up = x @ w_up`, `out = silu(gate) * up`.
    pub fn split_weights_composition(&self) -> ProblemComposition {
        let mut g =
            ProblemComposition::builder(Space::new(&[(M, self.rows), (K, self.k), (N, self.hidden)]));
        let x = g.input(&[M, K], self.elem);
        let w_gate = g.input(&[K, N], self.elem);
        let w_up = g.input(&[K, N], self.elem);
        let gate = g.contract(Semiring::SumProd, &[K], x, w_gate, &[M, N], self.elem);
        let up = g.contract(Semiring::SumProd, &[K], x, w_up, &[M, N], self.elem);
        let out = g.map(&[gate, up], swiglu_expr(), &[M, N], self.elem);
        g.output(out);
        g.build().expect("valid split-weights SwiGLU FFN composition")
    }

    /// Full 3-projection SwiGLU FFN:
    /// `out = (silu(x @ w_gate) * (x @ w_up)) @ w_down`.
    pub fn full_ffn_composition(&self) -> ProblemComposition {
        let out_dim = self.out_dim.unwrap_or(self.k);
        let mut g = ProblemComposition::builder(Space::new(&[
            (M, self.rows),
            (K, self.k),
            (N, self.hidden),
            (O, out_dim),
        ]));
        let x = g.input(&[M, K], self.elem);
        let w_gate = g.input(&[K, N], self.elem);
        let w_up = g.input(&[K, N], self.elem);
        let w_down = g.input(&[N, O], self.elem);
        let gate = g.contract(Semiring::SumProd, &[K], x, w_gate, &[M, N], self.elem);
        let up = g.contract(Semiring::SumProd, &[K], x, w_up, &[M, N], self.elem);
        let hidden = g.map(&[gate, up], swiglu_expr(), &[M, N], self.elem);
        let out = g.contract(Semiring::SumProd, &[N], hidden, w_down, &[M, O], self.elem);
        g.output(out);
        g.build().expect("valid full SwiGLU FFN composition")
    }
}
