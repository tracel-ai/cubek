//! Hypercube-scope multi-cube split radix-histogram top-`k` selection microkernel
//! ([`HypercubeRadixTopKMicrokernel`]) and its tunable settings
//! ([`HypercubeRadixTopKMicrokernelSettings`]).

mod base;
mod microkernel;
mod settings;

pub use base::HypercubeRadixTopKMicrokernel;
pub use settings::HypercubeRadixTopKMicrokernelSettings;
