//! Runtime execution facades ([`ComposedOp`], [`ComposedCandidate`], [`ComposedSink`], and
//! [`GraphInputs`]).

mod candidate;
mod inputs;
mod operation;
mod sink;

pub use candidate::ComposedCandidate;
pub use inputs::GraphInputs;
pub use operation::ComposedOp;
pub use sink::ComposedSink;
