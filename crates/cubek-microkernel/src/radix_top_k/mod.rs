//! Cube- and hypercube-scope radix-histogram top-`k` selection microkernels
//! ([`cube::CubeRadixTopKMicrokernel`], [`hypercube::HypercubeRadixTopKMicrokernel`]),
//! order-preserving key codec ([`OrderKey`]), and shared work-item / scan definitions.

mod base;
pub mod cube;
pub mod hypercube;
mod order_key;
mod selector;

pub use base::{RadixTopKOperand, RadixTopKWorkItem, SelectScan, Threshold};
pub use order_key::OrderKey;
