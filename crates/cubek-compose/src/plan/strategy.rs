//! Strategy Data Enum selecting how a composed operation plans its launches.

use crate::plan::PlanSettings;

/// Strategy governing how a composed operation chooses its launch plan.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum Strategy {
    /// Rank all legal plans analytically and execute the fastest admitted candidate, falling back
    /// through remaining candidates on `Decline::Unserved`.
    #[default]
    Heuristic,
    /// Execute one explicit [`PlanSettings`] (used by autotune callers and targeted tests).
    Configured(PlanSettings),
}
