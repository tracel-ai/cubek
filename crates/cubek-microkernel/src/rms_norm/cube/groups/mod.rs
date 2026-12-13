//! A cube's rows, each owned by a group of its units.

mod base;
mod microkernel;
mod settings;

pub use base::{GroupSum, UnitGroupRmsNormMicrokernel};
pub use settings::UnitGroupRmsNormMicrokernelSettings;
