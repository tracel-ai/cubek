//! Declarative pure-math [`ProblemComposition`] builders for standalone SwiGLU (`silu(gate) ⊙ up`).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ComposedSink, DomainError, ProblemComposition, ProblemFormats, ValueId};
use cubek_std::expr::ExprTree;

/// Row dimension of a standalone SwiGLU tensor `[R, H, D]` -> `[R, D]`.
pub const R: Dimension = Dimension(0);
/// Paired half role dimension (`0` = gate, `1` = up).
pub const H: Dimension = Dimension(1);
/// Inner hidden width dimension (`d`, half of a fused `2·d` row).
pub const D: Dimension = Dimension(2);

/// Pointwise expression `silu(input[0]) * input[1]`.
pub fn swiglu_expr() -> ExprTree {
    let mut e = ExprTree::builder();
    let gate = e.input(0);
    let up = e.input(1);
    let s = e.silu(gate);
    let out = e.mul(s, up);
    e.finish(out)
}

/// Pointwise expression `silu(restrict(input[0], role, 0)) * restrict(input[0], role, 1)`.
pub fn swiglu_paired_expr(role: Dimension) -> ExprTree {
    let mut e = ExprTree::builder();
    let gate = e.restrict(0, role, 0);
    let up = e.restrict(0, role, 1);
    let s = e.silu(gate);
    let out = e.mul(s, up);
    e.finish(out)
}

/// Mathematical specification of a standalone SwiGLU gate (`silu(gate) ⊙ up`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwigluProblem {
    /// Total number of rows (product of leading batch dimensions).
    pub rows: usize,
    /// Output width `d` (each paired input row has width `2 * d`).
    pub dim: usize,
    /// Input and output floating-point element type.
    pub elem: ElemType,
}

impl SwigluProblem {
    /// Binding-time storage formats matching [`Self::paired_composition`].
    pub fn paired_formats(&self) -> ProblemFormats {
        ProblemFormats::uniform(1, 1, self.elem)
    }

    /// Build a 1-node `Pointwise Map` [`ProblemComposition`] over a paired `[R, H, D]` tensor
    /// (`H = 0` gate, `H = 1` up) writing `[R, D]`.
    pub fn paired_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::builder(Space::new(&[(R, self.rows), (H, 2), (D, self.dim)]));
        let both = pc.input(&[R, H, D]);
        let out = pc.map(&[both], |e, [_]| {
            let gate = e.restrict(0, H, 0);
            let up = e.restrict(0, H, 1);
            let s = e.silu(gate);
            e.mul(s, up)
        });
        pc.output(out);
        pc.build().expect("valid paired SwiGLU composition")
    }

    /// Build a 1-node `Pointwise Map` [`ProblemComposition`] over separate `gate[R, D]` and
    /// `up[R, D]` tensors writing `[R, D]`.
    pub fn split_composition(&self) -> ProblemComposition {
        let mut pc = ProblemComposition::builder(Space::new(&[(R, self.rows), (D, self.dim)]));
        let gate = pc.input(&[R, D]);
        let up = pc.input(&[R, D]);
        let out = pc.map(&[gate, up], |e, [g, u]| {
            let s = e.silu(g);
            e.mul(s, u)
        });
        pc.output(out);
        pc.build().expect("valid split SwiGLU composition")
    }

    /// Wrap [`paired_composition`](Self::paired_composition) as a [`ComposedSink`] ready to be
    /// spliced onto any producer writing paired `[R, H, D]` rows.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if the underlying composition is invalid.
    pub fn as_paired_sink(&self) -> Result<ComposedSink, DomainError> {
        ComposedSink::new(self.paired_composition(), ValueId(0))
    }
}
