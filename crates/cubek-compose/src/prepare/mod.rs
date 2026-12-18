//! Scope-indexed launch preparers ([`LaunchPreparer`], [`UnitLaunchPreparer`],
//! [`PlaneLaunchPreparer`], [`CubeLaunchPreparer`], [`HypercubeLaunchPreparer`],
//! [`PreparedStage`]).

mod attention;
mod contraction;
pub mod cube;
mod extract;
pub mod hypercube;
mod map;
pub mod plane;
pub mod preparer;
mod reduce;
mod row_reduce;
mod row_store;
pub mod unit;
mod window_reduce;

pub use preparer::PreparedStage;
