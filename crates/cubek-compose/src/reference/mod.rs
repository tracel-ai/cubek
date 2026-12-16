//! Host `f64` reference evaluator ([`CompositionReference`]) and dense host tensor
//! ([`HostTensor`]) for verifying composed GPU kernels.

mod evaluator;
mod tensor;

pub use evaluator::CompositionReference;
pub use tensor::HostTensor;
