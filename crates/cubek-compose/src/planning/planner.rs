//! Top-level pure planner ([`CompositionPlanner`]) chaining validation, rewriting, and structural
//! fusion.

use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::operand::OperandBindingSpec;

use crate::problem::ProblemComposition;

use super::StagePlan;
use super::fuser::CompositionFuser;
use super::rewriter::CompositionRewriter;
use super::validator::CompositionValidator;

/// Plans a [`ProblemComposition`] into one or more deterministic [`StagePlan`]s without touching a
/// runtime client.
#[derive(Debug, Default)]
pub struct CompositionPlanner {}

impl CompositionPlanner {
    /// Creates a planner instance.
    pub const fn new() -> Self {
        Self {}
    }

    /// Validates, rewrites, and fuses `composition` for `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `composition` fails validation.
    pub fn plan(
        &self,
        _hw: &Hardware,
        composition: ProblemComposition,
        bindings: &[OperandBindingSpec],
    ) -> Result<Vec<StagePlan>, Decline> {
        CompositionValidator::new().validate(&composition)?;
        let rewritten = CompositionRewriter::new().rewrite(composition, bindings);
        Ok(CompositionFuser::new().fuse(rewritten, bindings))
    }
}
