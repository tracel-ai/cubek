//! Execution [`Strategy`] Data Enum for [`ComposedOp`](crate::execute::ComposedOp).

use crate::plan::PlanSettings;

/// How a composed operation selects its Routine or sequence of Routines.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum Strategy {
    /// Select the lowest predicted-time valid plan from `KernelEstimate`, falling back on
    /// `Decline::Unserved` to the universal `UnitRoutine` floor.
    #[default]
    Heuristic,
    /// Execute a caller-chosen [`PlanSettings`] directly (used by autotune and targeted tests).
    Configured(PlanSettings),
}
