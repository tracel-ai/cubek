//! Declarative pure-math [`ProblemComposition`] builders for RMSNorm and fused Add+RMSNorm.

use cubecl::ir::ElemType;
use cubecl::tile::{Dimension, Monoid, Space};
use cubek_compose::{CompositionBuilder, DomainError, ProblemComposition, ProblemFormats, ValueId};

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
/// Produces shape-independent pure-math [`ProblemComposition`] graphs parameterized by runtime
/// scalars `[1.0 / dim_count, eps]`.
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

    /// Binding-time storage formats matching [`Self::composition`].
    pub fn formats(&self) -> ProblemFormats {
        ProblemFormats::uniform(2, 1, self.elem)
    }

    /// Pure-math RMSNorm composition:
    /// `sq = x * x` -> `sum_sq = sum_D(sq)` -> `out = x * rsqrt(sum_sq * inv_d + eps) * w`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `row_count == 0` or `dim_count == 0`.
    pub fn composition(&self) -> Result<ProblemComposition, DomainError> {
        let mut pc = ProblemComposition::builder(Space::new(&[
            (R, self.row_count),
            (D, self.dim_count),
        ]));
        let x = pc.input(&[R, D]);
        let w = pc.input(self.weight.dims());
        let out = append_rms_norm(&mut pc, x, w);
        pc.output(out);
        pc.build()
    }

    /// Fused residual add + RMSNorm composition returning `[sum, norm]`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `row_count == 0` or `dim_count == 0`.
    pub fn add_rms_norm_composition(&self) -> Result<ProblemComposition, DomainError> {
        let mut pc = ProblemComposition::builder(Space::new(&[
            (R, self.row_count),
            (D, self.dim_count),
        ]));
        let residual = pc.input(&[R, D]);
        let x = pc.input(&[R, D]);
        let w = pc.input(self.weight.dims());

        let sum = pc.map(&[residual, x], |e, [r, x]| e.add(r, x));
        let norm = append_rms_norm(&mut pc, sum, w);
        pc.outputs(&[sum, norm]);
        pc.build()
    }
}

fn append_rms_norm(pc: &mut CompositionBuilder, x: ValueId, w: ValueId) -> ValueId {
    let s_inv_d = pc.scalar();
    let s_eps = pc.scalar();
    let sq = pc.map(&[x], |e, [x]| e.mul(x, x));
    let sum_sq = pc.reduce(Monoid::Sum, &[D], sq);
    pc.map(&[x, sum_sq, w], |e, [x, sum_sq, w]| {
        let inv_d = e.scalar(s_inv_d);
        let eps = e.scalar(s_eps);
        let mean_sq = e.mul(sum_sq, inv_d);
        let denom = e.add(mean_sq, eps);
        let inv_rms = e.rsqrt(denom);
        let scaled = e.mul(x, inv_rms);
        e.mul(scaled, w)
    })
}

#[cfg(test)]
mod tests {
    use cubecl::ir::FloatKind;

    use super::*;

    #[test]
    fn rms_norm_and_add_rms_norm_build_valid_compositions() {
        let p = RmsNormProblem {
            row_count: 8,
            dim_count: 64,
            eps: 1e-6,
            elem: ElemType::Float(FloatKind::F32),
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
