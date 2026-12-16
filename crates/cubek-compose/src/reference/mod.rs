//! Single canonical `f64` host reference evaluator for [`ProblemComposition`](crate::problem::ProblemComposition).

mod evaluator;
mod tensor;

pub use evaluator::CompositionReference;
pub use tensor::HostTensor;
