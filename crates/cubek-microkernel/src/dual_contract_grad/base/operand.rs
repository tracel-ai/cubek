use crate::dual_contract::{B, D, DV, G, KV, Q, S};
use cubecl::tile::Dimension;
use cubecl::tile::launch::{VectorRequirement, Vectorization};

/// Operands of recomputed-probability adjoint dual-contraction microkernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DualContractGradOperand {
    /// `[b, kv, g, q, d]`.
    Lhs,
    /// `[b, kv, s, d]`.
    Rhs0,
    /// `[b, kv, s, dv]`.
    Rhs1,
    /// `[b, kv, g, q, dv]`: forward output.
    Out,
    /// `[b, kv, g, q, dv]`: incoming output gradient.
    OutGrad,
    /// `[b, kv, g, q]`: saved forward log-sum-exp per row.
    Logsumexp,
    /// `[b, kv, g, q]`: per-row dot product `Σ_dv out_grad · out`.
    RowDot,
    /// `[b, kv, g, q, d]`: gradient with respect to [`Lhs`](Self::Lhs).
    LhsGrad,
    /// `[b, kv, s, d]`: gradient with respect to [`Rhs0`](Self::Rhs0).
    Rhs0Grad,
    /// `[b, kv, s, dv]`: gradient with respect to [`Rhs1`](Self::Rhs1).
    Rhs1Grad,
}

impl DualContractGradOperand {
    /// All ten operands in canonical order.
    pub const ALL: [Self; 10] = [
        Self::Lhs,
        Self::Rhs0,
        Self::Rhs1,
        Self::Out,
        Self::OutGrad,
        Self::Logsumexp,
        Self::RowDot,
        Self::LhsGrad,
        Self::Rhs0Grad,
        Self::Rhs1Grad,
    ];

    /// Dimensions this operand is bound along, outermost first.
    pub fn dimensions(self) -> &'static [Dimension] {
        match self {
            Self::Lhs | Self::LhsGrad => &[B, KV, G, Q, D],
            Self::Rhs0 | Self::Rhs0Grad => &[B, KV, S, D],
            Self::Rhs1 | Self::Rhs1Grad => &[B, KV, S, DV],
            Self::Out | Self::OutGrad => &[B, KV, G, Q, DV],
            Self::Logsumexp | Self::RowDot => &[B, KV, G, Q],
        }
    }

    /// Innermost dimension along which vector lines run.
    pub fn innermost(self) -> Dimension {
        let dimensions = self.dimensions();
        dimensions[dimensions.len() - 1]
    }
}

impl DualContractGradOperand {
    /// Vectorization requirements for a row-owned adjoint walk (`Out` and `OutGrad` share a line
    /// width; `Logsumexp` and `RowDot` are elementwise).
    pub(crate) fn query_rows() -> Vectorization<Self> {
        let mut rows = Self::key_rows();
        rows.require(VectorRequirement::Together {
            operand: Self::Out,
            with: Self::OutGrad,
        });
        rows
    }

    /// Vectorization requirements for a column-owned adjoint walk (`Logsumexp` and `RowDot` are
    /// elementwise).
    pub(crate) fn key_rows() -> Vectorization<Self> {
        let mut rows = Vectorization::new();
        for operand in [Self::Logsumexp, Self::RowDot] {
            rows.require(VectorRequirement::Elementwise { operand });
        }
        rows
    }
}

/// One value per [`DualContractGradOperand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DualContractGradOperands<T> {
    pub lhs: T,
    pub rhs0: T,
    pub rhs1: T,
    pub out: T,
    pub out_grad: T,
    pub logsumexp: T,
    pub row_dot: T,
    pub lhs_grad: T,
    pub rhs0_grad: T,
    pub rhs1_grad: T,
}

impl<T: Copy> DualContractGradOperands<T> {
    /// Returns the value held for `operand`.
    pub fn get(&self, operand: DualContractGradOperand) -> T {
        match operand {
            DualContractGradOperand::Lhs => self.lhs,
            DualContractGradOperand::Rhs0 => self.rhs0,
            DualContractGradOperand::Rhs1 => self.rhs1,
            DualContractGradOperand::Out => self.out,
            DualContractGradOperand::OutGrad => self.out_grad,
            DualContractGradOperand::Logsumexp => self.logsumexp,
            DualContractGradOperand::RowDot => self.row_dot,
            DualContractGradOperand::LhsGrad => self.lhs_grad,
            DualContractGradOperand::Rhs0Grad => self.rhs0_grad,
            DualContractGradOperand::Rhs1Grad => self.rhs1_grad,
        }
    }
}

impl<T> DualContractGradOperands<T> {
    /// Builds an operand map by evaluating `f` for each operand.
    pub fn from_fn(f: impl Fn(DualContractGradOperand) -> T) -> Self {
        use DualContractGradOperand as Operand;
        Self {
            lhs: f(Operand::Lhs),
            rhs0: f(Operand::Rhs0),
            rhs1: f(Operand::Rhs1),
            out: f(Operand::Out),
            out_grad: f(Operand::OutGrad),
            logsumexp: f(Operand::Logsumexp),
            row_dot: f(Operand::RowDot),
            lhs_grad: f(Operand::LhsGrad),
            rhs0_grad: f(Operand::Rhs0Grad),
            rhs1_grad: f(Operand::Rhs1Grad),
        }
    }

    /// Maps each operand and its value through `f`.
    pub fn map<U>(
        &self,
        f: impl Fn(DualContractGradOperand, &T) -> U,
    ) -> DualContractGradOperands<U> {
        let Ok(mapped) =
            self.try_map(|operand, value| Ok::<_, core::convert::Infallible>(f(operand, value)));
        mapped
    }

    /// Fallibly maps each operand and its value through `f`.
    ///
    /// # Errors
    ///
    /// Returns the first error produced by `f`.
    pub fn try_map<U, E>(
        &self,
        f: impl Fn(DualContractGradOperand, &T) -> Result<U, E>,
    ) -> Result<DualContractGradOperands<U>, E> {
        use DualContractGradOperand as Operand;
        Ok(DualContractGradOperands {
            lhs: f(Operand::Lhs, &self.lhs)?,
            rhs0: f(Operand::Rhs0, &self.rhs0)?,
            rhs1: f(Operand::Rhs1, &self.rhs1)?,
            out: f(Operand::Out, &self.out)?,
            out_grad: f(Operand::OutGrad, &self.out_grad)?,
            logsumexp: f(Operand::Logsumexp, &self.logsumexp)?,
            row_dot: f(Operand::RowDot, &self.row_dot)?,
            lhs_grad: f(Operand::LhsGrad, &self.lhs_grad)?,
            rhs0_grad: f(Operand::Rhs0Grad, &self.rhs0_grad)?,
            rhs1_grad: f(Operand::Rhs1Grad, &self.rhs1_grad)?,
        })
    }
}
