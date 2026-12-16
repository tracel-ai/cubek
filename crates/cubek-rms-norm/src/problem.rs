//! Declarative [`ProblemComposition`] builders for RMSNorm and fused Add+RMSNorm.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_compose::{ProblemComposition, ValueSpec};
use cubek_std::expr::{ExprTree, ReductionAlgebra};

/// Row dimension `R` (flattened product of leading batch/token dimensions).
pub const R: Dimension = Dimension(0);
/// Normalized hidden width dimension `D`.
pub const D: Dimension = Dimension(1);

/// Whether the scale weight `γ` is shared across all rows (`[D]`) or distinct per row (`[R, D]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightRows {
    /// One shared weight row `[D]` broadcast across all `R` rows.
    Shared,
    /// One weight row per input row `[R, D]`.
    PerRow,
}

/// Mathematical specification of RMSNorm (`out = x / sqrt(mean(x²) + eps) · weight`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsNormProblem {
    /// Number of rows `R`.
    pub rows: usize,
    /// Width `D` reduced per row.
    pub dim: usize,
    /// Variance stabilization constant `ε`.
    pub eps: f32,
    /// Input/output floating-point element type.
    pub elem: ElemType,
    /// Weight broadcasting mode.
    pub weight: WeightRows,
}

impl RmsNormProblem {
    /// Declarative RMSNorm composition:
    /// `sq = Map(square, x)` -> `sum_sq = Reduce(Sum, [D], sq)` -> `out = Map(rms_norm_scale, [x, sum_sq, w])`.
    ///
    /// `cubek-compose::rewrite` folds `Map(square) -> Reduce(Sum)` into `Reduce(SumOfSquares)`,
    /// leaving only `sum_sq[R]` as a fused intermediate.
    pub fn composition(&self) -> ProblemComposition {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(R, self.rows), (D, self.dim)]);
        let mut comp = ProblemComposition::new(space);
        let x = comp.add_input(ValueSpec::input(vec![R, D], self.elem));
        let weight_dims = match self.weight {
            WeightRows::Shared => vec![D],
            WeightRows::PerRow => vec![R, D],
        };
        let w = comp.add_input(ValueSpec::input(weight_dims, self.elem));

        let sq = comp.map(
            vec![x],
            ExprTree::square(),
            ValueSpec::intermediate(vec![R, D], f32_ty),
        );
        let sum_sq = comp.reduce(ReductionAlgebra::Scalar(Monoid::Sum), vec![D], sq, f32_ty);
        let out = comp.map(
            vec![x, sum_sq, w],
            ExprTree::rms_norm_scale(1.0 / (self.dim as f32), self.eps),
            ValueSpec::intermediate(vec![R, D], self.elem),
        );
        comp.mark_output(out);
        comp
    }

    /// Fused residual add + RMSNorm composition:
    /// `sum = Map(add, [residual, x])` (marked output) -> `norm = rms_norm(sum, weight)` (marked output).
    pub fn add_rms_norm_composition(&self) -> ProblemComposition {
        let f32_ty = ElemType::Float(FloatKind::F32);
        let space = Space::new(&[(R, self.rows), (D, self.dim)]);
        let mut comp = ProblemComposition::new(space);
        let residual = comp.add_input(ValueSpec::input(vec![R, D], self.elem));
        let x = comp.add_input(ValueSpec::input(vec![R, D], self.elem));
        let weight_dims = match self.weight {
            WeightRows::Shared => vec![D],
            WeightRows::PerRow => vec![R, D],
        };
        let w = comp.add_input(ValueSpec::input(weight_dims, self.elem));

        let sum = comp.map(
            vec![residual, x],
            ExprTree::add(),
            ValueSpec::intermediate(vec![R, D], self.elem),
        );
        comp.mark_output(sum);

        let sq = comp.map(
            vec![sum],
            ExprTree::square(),
            ValueSpec::intermediate(vec![R, D], f32_ty),
        );
        let sum_sq = comp.reduce(ReductionAlgebra::Scalar(Monoid::Sum), vec![D], sq, f32_ty);
        let norm = comp.map(
            vec![sum, sum_sq, w],
            ExprTree::rms_norm_scale(1.0 / (self.dim as f32), self.eps),
            ValueSpec::intermediate(vec![R, D], self.elem),
        );
        comp.mark_output(norm);
        comp
    }
}
