//! Pure, mechanism-free problem graph types: [`DomainTransformKind`], [`DistributionKind`],
//! [`MapOp`], [`ElementaryProblem`], [`ProblemNode`], and [`ProblemComposition`].

mod composition;
mod domain;
mod elementary;
mod map;
mod node;

pub use composition::ProblemComposition;
pub use domain::DomainTransformKind;
pub use elementary::ElementaryProblem;
pub use map::{DistributionKind, MapOp};
pub use node::ProblemNode;
