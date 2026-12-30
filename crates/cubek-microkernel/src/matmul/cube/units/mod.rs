//! A cube staging both operands for units that contract them in their registers over any contracted
//! dimensions, as a convolution's.

mod base;
mod microkernel;
mod settings;

pub use base::CubeUnitsMatmulMicrokernel;
pub use settings::CubeUnitsMatmulMicrokernelSettings;
