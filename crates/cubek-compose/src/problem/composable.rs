//! Problem types that describe themselves into a [`CompositionRecorder`] ([`Composable`]).

use cubecl::tile::launch::Decline;
use cubek_std::operand::OperandBindingSpec;

use super::{CompositionRecorder, ProblemComposition};

/// Property of a domain problem that expresses its mechanism-free math DAG and paired physical
/// [`OperandBindingSpec`]s through a single [`CompositionRecorder`] pass.
///
/// # Assumptions
///
/// - The receiver describes a well-formed domain problem whose dimensions, nodes, and operand
///   bindings are mutually consistent.
///
/// # Guarantees
///
/// - [`describe`](Self::describe) is deterministic, pure, and heap-allocation-free when given an
///   encoding recorder.
/// - [`to_composition`](Self::to_composition) and [`to_bindings`](Self::to_bindings) derive from
///   the exact same [`describe`](Self::describe) call so cached keys and materialized graphs never
///   diverge.
pub trait Composable {
    /// Records the problem's coordinate space, DAG nodes, external outputs, dynamic dimensions,
    /// and physical operand bindings into `recorder`.
    fn describe(&self, recorder: &mut CompositionRecorder);

    /// Materializes the mechanism-free [`ProblemComposition`] described by this problem.
    fn to_composition(&self) -> ProblemComposition {
        let mut recorder = CompositionRecorder::new_materializer();
        self.describe(&mut recorder);
        recorder.into_composition()
    }

    /// Materializes the physical [`OperandBindingSpec`]s described by this problem.
    ///
    /// # Errors
    ///
    /// Returns any [`Decline`] recorded during [`describe`](Self::describe).
    fn to_bindings(&self) -> Result<Vec<OperandBindingSpec>, Decline> {
        let mut recorder = CompositionRecorder::new_materializer();
        self.describe(&mut recorder);
        recorder.into_materialized().map(|(_, bindings)| bindings)
    }
}
