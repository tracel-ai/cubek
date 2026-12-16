//! Execution facades: [`GraphInputs`], [`ComposedCandidate`], [`ComposedOp`], and [`ComposedSink`].

mod candidate;
mod inputs;
mod operation;
mod sink;

pub use candidate::ComposedCandidate;
pub use inputs::GraphInputs;
pub use operation::ComposedOp;
pub use sink::ComposedSink;
