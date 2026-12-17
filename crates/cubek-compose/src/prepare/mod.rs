//! Scope-indexed launch preparers ([`LaunchPreparer`], [`UnitLaunchPreparer`],
//! [`PlaneLaunchPreparer`], [`CubeLaunchPreparer`], [`HypercubeLaunchPreparer`],
//! [`PreparedStage`]).

pub mod contraction;
pub mod cube;
pub mod hypercube;
pub mod plane;
pub mod preparer;
pub mod unit;

pub use preparer::PreparedStage;
