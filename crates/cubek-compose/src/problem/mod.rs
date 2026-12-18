//! Pure, mechanism-free problem graph types: [`DomainTransformKind`], [`DistributionKind`],
//! [`MapOp`], [`ElementaryProblem`], and [`ProblemComposition`].

mod composition;
mod domain;
mod elementary;
mod map;

pub use composition::ProblemComposition;
pub use domain::DomainTransformKind;
pub use elementary::ElementaryProblem;
pub use map::{DistributionKind, MapOp};
