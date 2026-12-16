//! Declarative [`ProblemComposition`] builders for RMSNorm and fused Add+RMSNorm.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_compose::{CompositionBuilder, DomainError, ProblemComposition, ValueId};
use cubek_std::expr::{ExprTree, ScalarId};

/// Row dimension `R` (flattened product of leading batch/token dimensions).
pub const R: Dimension = Dimension(0);
/// Normalized hidden width dimension `D`.
pub const D: Dimension = Dimension(1);

const F32: ElemType = ElemType::Float(FloatKind::F32);

/// Whether the scale weight `γ` is shared across all rows (`[D]`) or distinct per row (`[R, D]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightRows {
    /// One shared weight row `[D]` broadcast across all `R` rows.
    Shared,
    /// One weight row per input row `[R, D]`.
    PerRow,
}

impl WeightRows {
    /// Logical dimensions spanned by the weight tensor.
    pub const fn dims(self) -> &'static [Dimension] {
        match self {
            Self::Shared => &[D],
            Self::PerRow => &[R, D],
        }
    }
}

/// Mathematical specification of RMSNorm (`out = x / sqrt(mean(x²) + eps) · weight`).
///
/// # Assumptions
///
/// `row_count > 0`, `dim_count > 0`, and `elem` is a floating-point type.
///
/// # Guarantees
///
/// Produces shape-independent [`ProblemComposition`] graphs parameterized by runtime scalars
/// `[1.0 / dim_count, eps]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsNormProblem {
    /// Number of rows `R`.
    pub row_count: usize,
    /// Width `D` reduced per row.
    pub dim_count: usize,
    /// Variance stabilization constant `ε`.
    pub eps: f32,
    /// Input/output floating-point element type.
    pub elem: ElemType,
    /// Weight broadcasting mode.
    pub weight: WeightRows,
}

impl RmsNormProblem {
    /// Runtime scalar arguments `[1.0 / dim_count, eps]` matching [`Self::composition`] and
    /// [`Self::add_rms_norm_composition`].
    pub fn scalars(&self) -> [f32; 2] {
        [1.0 / (self.dim_count as f32), self.eps]
    }

    /// Declarative RMSNorm composition:
    /// `sq = Map(square, x)` -> `sum_sq = Reduce(Sum, [D], sq)` -> `out = x * rsqrt(sum_sq * inv_d + eps) * w`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `row_count == 0` or `dim_count == 0`.
    pub fn composition(&self) -> Result<ProblemComposition, DomainError> {
        let mut g = ProblemComposition::builder(Space::new(&[
            (R, self.row_count),
            (D, self.dim_count),
        ]));
        let x = g.input(&[R, D], self.elem);
        let w = g.input(self.weight.dims(), self.elem);
        let out = append_rms_norm(&mut g, x, w, self.elem);
        g.output(out);
        g.build()
    }

    /// Fused residual add + RMSNorm composition returning `[sum, norm]`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `row_count == 0` or `dim_count == 0`.
    pub fn add_rms_norm_composition(&self) -> Result<ProblemComposition, DomainError> {
        let mut g = ProblemComposition::builder(Space::new(&[
            (R, self.row_count),
            (D, self.dim_count),
        ]));
        let residual = g.input(&[R, D], self.elem);
        let x = g.input(&[R, D], self.elem);
        let w = g.input(self.weight.dims(), self.elem);

        let sum = g.map(&[residual, x], ExprTree::add(), &[R, D], self.elem);
        let norm = append_rms_norm(&mut g, sum, w, self.elem);
        g.outputs(&[sum, norm]);
        g.build()
    }
}

fn append_rms_norm(
    g: &mut CompositionBuilder,
    x: ValueId,
    w: ValueId,
    elem: ElemType,
) -> ValueId {
    let inv_d = g.scalar();
    let eps = g.scalar();
    let sq = g.map(&[x], ExprTree::square(), &[R, D], F32);
    let sum_sq = g.reduce(Monoid::Sum, &[D], sq, F32);
    g.map(&[x, sum_sq, w], rms_norm_scale_expr(inv_d, eps), &[R, D], elem)
}

fn rms_norm_scale_expr(inv_d: ScalarId, eps: ScalarId) -> ExprTree {
    let mut e = ExprTree::builder();
    let x = e.input(0);
    let sum_sq = e.input(1);
    let w = e.input(2);
    let inv_d = e.scalar(inv_d);
    let eps = e.scalar(eps);

    let mean_sq = e.mul(sum_sq, inv_d);
    let denom = e.add(mean_sq, eps);
    let inv_rms = e.rsqrt(denom);
    let scaled = e.mul(x, inv_rms);
    let out = e.mul(scaled, w);
    e.finish(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_and_add_rms_norm_build_valid_compositions() {
        let p = RmsNormProblem {
            row_count: 8,
            dim_count: 64,
            eps: 1e-6,
            elem: F32,
            weight: WeightRows::Shared,
        };
        let c1 = p.composition().expect("valid rms_norm");
        assert_eq!(c1.inputs().len(), 2);
        assert_eq!(c1.outputs().len(), 1);
        assert_eq!(c1.scalar_count, 2);

        let c2 = p.add_rms_norm_composition().expect("valid add_rms_norm");
        assert_eq!(c2.inputs().len(), 3);
        assert_eq!(c2.outputs().len(), 2);
        assert_eq!(c2.scalar_count, 2);
    }
}
