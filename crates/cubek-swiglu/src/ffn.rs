//! Declarative [`ProblemComposition`] builders for fused SwiGLU FFN graphs:
//! - paired gate/up projection + SwiGLU (`x @ W_gate_up -> silu(gate) ⊙ up`), with optional `amax`
//! - separate gate & up projections + SwiGLU (shared-input pairing via `cubek-compose` rewrite)
//! - full 3-projection SwiGLU FFN (`x @ W_gate`, `x @ W_up -> silu * mul -> @ W_down`)

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Monoid, Semiring, Space};
use cubek_compose::{ProblemComposition, ValueSpec};
use cubek_std::expr::{ExprTree, ReductionAlgebra};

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
        let space = Space::new(&[(M, self.rows), (K, self.k), (S, 2), (N, self.hidden)]);
        let mut comp = ProblemComposition::new(space);
        let x = comp.add_input(ValueSpec::input(vec![M, K], self.elem));
        let mut w_spec = ValueSpec::input(vec![K, S, N], self.elem);
        w_spec.role_dimension = Some(S);
        let w = comp.add_input(w_spec);

        let gate_up = comp.contract(Semiring::SumProd, vec![K], x, w, self.elem);
        let out = comp.map(
            vec![gate_up],
            ExprTree::swiglu_paired(S),
            ValueSpec::intermediate(vec![M, N], self.elem),
        );
        comp.mark_output(out);
        comp
    }

    /// [`paired_composition`](Self::paired_composition) with an additional per-row `amax`
    /// (`Reduce(MaxAbs)` along `N`) output for dynamic quantization calibration.
    pub fn paired_with_row_amax_composition(&self) -> ProblemComposition {
        let mut comp = self.paired_composition();
        let gated_out = comp.outputs()[0];
        let row_amax = comp.reduce(
            ReductionAlgebra::MaxAbs,
            vec![N],
            gated_out,
            ElemType::Float(cubecl::ir::FloatKind::F32),
        );
        comp.mark_output(row_amax);
        comp
    }

    /// Separate gate and up projections fused with SwiGLU:
    /// `gate = x @ w_gate`, `up = x @ w_up`, `out = silu(gate) * up`.
    /// `cubek-compose`'s shared-input rewrite pairs `w_gate` and `w_up` automatically.
    pub fn split_weights_composition(&self) -> ProblemComposition {
        let space = Space::new(&[(M, self.rows), (K, self.k), (N, self.hidden)]);
        let mut comp = ProblemComposition::new(space);
        let x = comp.add_input(ValueSpec::input(vec![M, K], self.elem));
        let w_gate = comp.add_input(ValueSpec::input(vec![K, N], self.elem));
        let w_up = comp.add_input(ValueSpec::input(vec![K, N], self.elem));

        let gate = comp.contract(Semiring::SumProd, vec![K], x, w_gate, self.elem);
        let up = comp.contract(Semiring::SumProd, vec![K], x, w_up, self.elem);
        let out = comp.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![M, N], self.elem),
        );
        comp.mark_output(out);
        comp
    }

    /// Full 3-projection SwiGLU FFN:
    /// `out = (silu(x @ w_gate) * (x @ w_up)) @ w_down`.
    ///
    /// Both 1-launch fused and 2-launch `Workspace`-cut plans are enumerated automatically by
    /// `cubek-compose`.
    pub fn full_ffn_composition(&self) -> ProblemComposition {
        let out_dim = self.out_dim.unwrap_or(self.k);
        let space = Space::new(&[
            (M, self.rows),
            (K, self.k),
            (N, self.hidden),
            (O, out_dim),
        ]);
        let mut comp = ProblemComposition::new(space);
        let x = comp.add_input(ValueSpec::input(vec![M, K], self.elem));
        let w_gate = comp.add_input(ValueSpec::input(vec![K, N], self.elem));
        let w_up = comp.add_input(ValueSpec::input(vec![K, N], self.elem));
        let w_down = comp.add_input(ValueSpec::input(vec![N, O], self.elem));

        let gate = comp.contract(Semiring::SumProd, vec![K], x, w_gate, self.elem);
        let up = comp.contract(Semiring::SumProd, vec![K], x, w_up, self.elem);
        let hidden = comp.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![M, N], self.elem),
        );
        let out = comp.contract(Semiring::SumProd, vec![N], hidden, w_down, self.elem);
        comp.mark_output(out);
        comp
    }

    /// Helper: global `amax` reduction over `[M, N]` into scalar `[1]` (unused helper kept private
    /// unless caller asks for global reduction).
    #[allow(dead_code)]
    fn _scalar_max_monoid() -> Monoid {
        Monoid::Max
    }
}
