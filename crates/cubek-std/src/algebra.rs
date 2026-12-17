//! Combining algebras for reductions, scans, scatters, and contractions: [`Algebra`],
//! [`Semiring`], and [`RecurrenceRule`].

/// Update rule for a linear recurrence scan or reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum RecurrenceRule {
    /// Delta-rule state update.
    Delta,
    /// Additive linear state update.
    Additive,
}

/// Associative combining rule used to merge values along one or more dimensions.
///
/// Selection of an execution method (such as radix selection for [`TopK`](Self::TopK)) belongs to
/// kernel selection rather than this problem-level classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Algebra {
    /// Arithmetic sum.
    Add,
    /// Arithmetic product.
    Mul,
    /// Maximum value.
    Max,
    /// Minimum value.
    Min,
    /// Maximum absolute value.
    MaxAbs,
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

/// Pair of operations (combine, pair) used by a contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Semiring {
    /// Standard sum of products.
    AddMul,
    /// Tropical maximum of sums.
    MaxAdd,
}

#[cfg(test)]
mod tests {
    use super::{Algebra, RecurrenceRule, Semiring};

    #[test]
    fn recurrence_rules_distinguish_linear_recurrence() {
        assert_ne!(
            Algebra::LinearRecurrence(RecurrenceRule::Delta),
            Algebra::LinearRecurrence(RecurrenceRule::Additive)
        );
    }

    #[test]
    fn semiring_variants_are_distinct() {
        assert_ne!(Semiring::AddMul, Semiring::MaxAdd);
    }
}
