//! Pure, mechanism-free problem graph types and recording facade: [`Composable`],
//! [`CompositionRecorder`], [`DomainTransformKind`], [`MapOp`], [`ElementaryProblem`], and
//! [`ProblemComposition`].

mod composable;
mod composition;
mod digest_encoder;
mod domain;
mod elementary;
mod graph_materializer;
mod map;
mod recorder;
mod writer;

pub use composable::Composable;
pub use composition::ProblemComposition;
pub use domain::DomainTransformKind;
pub use elementary::ElementaryProblem;
pub use map::MapOp;
pub use recorder::CompositionRecorder;
