//! Cube-scope radix-histogram top-`k` selection microkernel ([`CubeRadixTopKMicrokernel`]) and
//! its tunable settings ([`CubeRadixTopKMicrokernelSettings`]).

mod base;
mod microkernel;
mod settings;

pub use base::CubeRadixTopKMicrokernel;
pub use settings::CubeRadixTopKMicrokernelSettings;
