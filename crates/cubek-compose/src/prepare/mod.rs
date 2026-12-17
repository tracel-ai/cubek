//! Scope-indexed launch preparers ([`LaunchPreparer`], [`UnitLaunchPreparer`],
//! [`PlaneLaunchPreparer`], [`CubeLaunchPreparer`], [`HypercubeLaunchPreparer`],
//! [`PreparedStage`]).

pub mod attention;
pub mod contraction;
pub mod cube;
pub mod hypercube;
pub mod plane;
pub mod preparer;
pub mod reduce;
pub mod row_ops;
pub mod unit;

pub use preparer::PreparedStage;
