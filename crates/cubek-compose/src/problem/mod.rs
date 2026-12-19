//! Pure, mechanism-free problem graph types: [`Composable`], [`DomainTransformKind`],
//! [`DistributionKind`], [`MapOp`], [`ElementaryProblem`], and [`ProblemComposition`].

mod composable;
mod composition;
mod domain;
mod elementary;
mod map;

pub use composable::Composable;
pub use composition::ProblemComposition;
pub use domain::DomainTransformKind;
pub use elementary::ElementaryProblem;
pub use map::{DistributionKind, MapOp};
