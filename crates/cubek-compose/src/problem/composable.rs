//! Problem types that lower into a [`ProblemComposition`] and physical [`OperandBindingSpec`]s
//! ([`Composable`]).

use cubecl::tile::launch::Decline;
use cubek_std::operand::OperandBindingSpec;

use super::ProblemComposition;

/// Capability of a domain problem to express itself as a mechanism-free [`ProblemComposition`] and
/// matching physical [`OperandBindingSpec`]s.
///
/// # Assumptions
///
/// - The receiver describes a well-formed domain problem whose dimensions and operand descriptors
///   are mutually consistent.
///
/// # Guarantees
///
/// - [`to_composition`](Self::to_composition) is deterministic and pure, yielding identical graphs
///   for identical receivers.
/// - When given a `composition` produced by [`to_composition`](Self::to_composition) for the same
///   receiver, [`to_bindings`](Self::to_bindings) binds only operands present in `composition` and
///   never panics.
pub trait Composable {
    /// Builds the mechanism-free graph representing this problem.
    fn to_composition(&self) -> ProblemComposition;

    /// Derives the physical operand bindings matching the boundary operands of `composition`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] when `composition` does not have the input or output arity
    /// produced by [`to_composition`](Self::to_composition), or [`Decline::Unserved`] when an
    /// operand cannot be bound for planning.
    fn to_bindings(
        &self,
        composition: &ProblemComposition,
    ) -> Result<Vec<OperandBindingSpec>, Decline>;
}
