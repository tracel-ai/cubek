//! Combining algebras for reductions, scans, and scatters: [`Algebra`], [`RecurrenceRule`],
//! [`TopKOrder`], and [`NanOrder`].
//!
//! Contraction semirings reuse [`cubecl::tile::Semiring`], and standard monoid reductions reuse
//! [`cubecl::tile::Monoid`] via [`Algebra::Monoid`].

use cubecl::tile::Monoid;

/// Update rule for a linear recurrence scan or reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RecurrenceRule {
    /// Delta-rule state update.
    Delta,
    /// Additive linear state update.
    Additive,
}

/// Output ordering applied to selected top-`k` elements.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum TopKOrder {
    /// Ordered by score descending (with lowest index breaking ties).
    #[default]
    Score,
    /// Ordered by original element index ascending.
    Index,
}

/// Total ordering convention for IEEE floating-point NaN values during selection.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum NanOrder {
    /// Treats NaN as greater than every finite value and `+inf`.
    #[default]
    Highest,
    /// Treats NaN as less than every finite value and `-inf`.
    Lowest,
}

/// Associative combining rule used to merge values along one or more dimensions.
///
/// Selection of an execution method (such as radix selection for [`TopK`](Self::TopK)) belongs to
/// kernel selection rather than this problem-level classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Algebra {
    /// Standard associative monoid (sum, product, maximum, or minimum).
    Monoid(Monoid),
    /// Maximum absolute value.
    MaxAbs,
    /// Largest finite magnitude: NaN and infinity are skipped.
    FiniteMaxAbs,
    /// Logical or bitwise conjunction.
    And,
    /// Logical or bitwise disjunction.
    Or,
    /// Maximum value paired with its first index.
    ArgMax,
    /// Minimum value paired with its first index.
    ArgMin,
    /// Largest `k` values (and their indices when paired with a second output).
    TopK,
    /// Indices of the largest `k` values (and their values when paired with a second output).
    ArgTopK,
    /// Running softmax state combining running maximum and scaled sum.
    OnlineSoftmax,
    /// Linear recurrence governed by the given [`RecurrenceRule`].
    LinearRecurrence(RecurrenceRule),
}

impl Algebra {
    /// Returns `true` for an associative rule whose updated running state can rescale an outer
    /// accumulation across stages.
    pub const fn is_streaming_bridge(self) -> bool {
        matches!(self, Self::OnlineSoftmax)
    }
}

impl From<Monoid> for Algebra {
    fn from(monoid: Monoid) -> Self {
        Self::Monoid(monoid)
    }
}

#[cfg(test)]
mod tests {
    use super::{Algebra, NanOrder, RecurrenceRule, TopKOrder};

    #[test]
    fn recurrence_rules_distinguish_linear_recurrence() {
        assert_ne!(
            Algebra::LinearRecurrence(RecurrenceRule::Delta),
            Algebra::LinearRecurrence(RecurrenceRule::Additive)
        );
    }

    #[test]
    fn streaming_bridge_identifies_rescaling_rules() {
        assert!(Algebra::OnlineSoftmax.is_streaming_bridge());
        assert!(!Algebra::Monoid(cubecl::tile::Monoid::Sum).is_streaming_bridge());
    }

    #[test]
    fn top_k_and_nan_orders_are_distinct() {
        assert_ne!(TopKOrder::Score, TopKOrder::Index);
        assert_ne!(NanOrder::Highest, NanOrder::Lowest);
    }
}
