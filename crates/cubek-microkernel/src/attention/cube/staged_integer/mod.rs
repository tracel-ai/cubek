//! A cube staging its keys rounded to 8 bits, for units that score them by packed dot products and
//! sum the values as they are.

mod base;
mod keys;
mod microkernel;
mod plan;
mod rounding;
mod rows;
mod settings;

pub use base::CubeStagedIntegerAttentionMicrokernel;
pub use settings::CubeStagedIntegerAttentionMicrokernelSettings;
