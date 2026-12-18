//! Scope-indexed launch preparers ([`LaunchPreparer`], [`UnitLaunchPreparer`],
//! [`PlaneLaunchPreparer`], [`CubeLaunchPreparer`], [`HypercubeLaunchPreparer`],
//! [`PreparedStage`]).

mod attention;
mod contraction;
pub mod cube;
mod extract;
pub mod hypercube;
pub mod plane;
mod pool;
pub mod preparer;
mod reduce;
mod row_ops;
pub mod unit;

pub use preparer::PreparedStage;
