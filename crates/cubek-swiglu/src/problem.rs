//! Declarative [`ProblemComposition`] builders for standalone SwiGLU (`silu(gate) ⊙ up`).

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Space};
use cubek_compose::{ComposedSink, DomainError, ProblemComposition, ValueId, ValueSpec};
use cubek_std::expr::ExprTree;

/// Row dimension of a standalone SwiGLU tensor `[R, H, D]` -> `[R, D]`.
pub const R: Dimension = Dimension(0);
/// Paired half role dimension (`0` = gate, `1` = up).
pub const H: Dimension = Dimension(1);
/// Inner hidden width dimension (`d`, half of a fused `2·d` row).
pub const D: Dimension = Dimension(2);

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
    /// Build a 1-node `Pointwise Map` [`ProblemComposition`] over a paired `[R, H, D]` tensor
    /// (`H = 0` gate, `H = 1` up) writing `[R, D]`.
    pub fn paired_composition(&self) -> ProblemComposition {
        let space = Space::new(&[(R, self.rows), (H, 2), (D, self.dim)]);
        let mut comp = ProblemComposition::new(space);
        let mut input_spec = ValueSpec::input(vec![R, H, D], self.elem);
        input_spec.role_dimension = Some(H);
        let both = comp.add_input(input_spec);
        let out = comp.map(
            vec![both],
            ExprTree::swiglu_paired(H),
            ValueSpec::intermediate(vec![R, D], self.elem),
        );
        comp.mark_output(out);
        comp
    }

    /// Build a 1-node `Pointwise Map` [`ProblemComposition`] over separate `gate[R, D]` and
    /// `up[R, D]` tensors writing `[R, D]`.
    pub fn split_composition(&self) -> ProblemComposition {
        let space = Space::new(&[(R, self.rows), (D, self.dim)]);
        let mut comp = ProblemComposition::new(space);
        let gate = comp.add_input(ValueSpec::input(vec![R, D], self.elem));
        let up = comp.add_input(ValueSpec::input(vec![R, D], self.elem));
        let out = comp.map(
            vec![gate, up],
            ExprTree::swiglu(),
            ValueSpec::intermediate(vec![R, D], self.elem),
        );
        comp.mark_output(out);
        comp
    }

    /// Wrap [`paired_composition`](Self::paired_composition) as a [`ComposedSink`] ready to be
    /// spliced onto any producer writing paired `[R, H, D]` rows.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if the underlying composition is invalid (e.g. zero extent).
    pub fn as_paired_sink(&self) -> Result<ComposedSink, DomainError> {
        ComposedSink::new(self.paired_composition(), ValueId(0))
    }
}
