//! Hardware-free structural microkernel contract ([`ElementaryKind`], [`MicrokernelContract`]).

use crate::microkernel::Residency;
use crate::scope::Scope;

/// The indivisible problem kind a single-task microkernel computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementaryKind {
    /// Pointwise expression evaluation at each point of its space.
    PointwiseMap,
    /// Associative fold along one or more dimensions under an algebra.
    Reduction,
    /// Bilinear contraction along one or more shared dimensions under a semiring.
    Contraction,
    /// Running prefix combination along a dimension under an algebra.
    Scan,
    /// Indexed push-combine into output coordinates under an algebra.
    Scatter,
    /// Domain-specific indivisible transform outside the five algebraic forms.
    DomainTransform,
}

/// Hardware-free structural capabilities advertised by a single-task microkernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MicrokernelContract {
    /// The elementary problem kind this microkernel computes.
    pub elementary: ElementaryKind,
    /// The scope instance that executes this microkernel uniformly.
    pub scope: Scope,
    /// Required input tile residency (`Residency::Any` by default).
    pub input_residency: Residency,
    /// Produced output tile residency (`Residency::Any` by default).
    pub output_residency: Residency,
}

impl MicrokernelContract {
    /// Whether this microkernel serves `elementary` within `enclosing_scope`.
    pub const fn matches(self, elementary: ElementaryKind, enclosing_scope: Scope) -> bool {
        matches_kind(self.elementary, elementary) && self.scope.fits_within(enclosing_scope)
    }
}

const fn matches_kind(lhs: ElementaryKind, rhs: ElementaryKind) -> bool {
    matches!(
        (lhs, rhs),
        (ElementaryKind::PointwiseMap, ElementaryKind::PointwiseMap)
            | (ElementaryKind::Reduction, ElementaryKind::Reduction)
            | (ElementaryKind::Contraction, ElementaryKind::Contraction)
            | (ElementaryKind::Scan, ElementaryKind::Scan)
            | (ElementaryKind::Scatter, ElementaryKind::Scatter)
            | (
                ElementaryKind::DomainTransform,
                ElementaryKind::DomainTransform
            )
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_matches_elementary_within_enclosing_scope() {
        let contract = MicrokernelContract {
            elementary: ElementaryKind::PointwiseMap,
            scope: Scope::Plane,
            input_residency: Residency::Any,
            output_residency: Residency::Any,
        };
        assert!(contract.matches(ElementaryKind::PointwiseMap, Scope::Plane));
        assert!(contract.matches(ElementaryKind::PointwiseMap, Scope::Cube));
        assert!(!contract.matches(ElementaryKind::PointwiseMap, Scope::Unit));
        assert!(!contract.matches(ElementaryKind::Contraction, Scope::Cube));
    }
}
