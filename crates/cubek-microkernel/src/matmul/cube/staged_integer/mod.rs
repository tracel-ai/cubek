//! A cube staging the codes of two inputs packed in 8 bits, as they are stored, for units that
//! multiply them a word at a time with the packed integer dot product: the staged walk of a device
//! with no matrix instruction whose units take four products in the time of one.

mod base;
mod block;
mod microkernel;
mod plan;
mod resolved;
mod settings;

pub use base::CubeStagedIntegerMatmulMicrokernel;
pub use resolved::{CubeStagedIntegerMatmulResolution, CubeStagedIntegerMatmulResolved};
pub use settings::CubeStagedIntegerMatmulMicrokernelSettings;
