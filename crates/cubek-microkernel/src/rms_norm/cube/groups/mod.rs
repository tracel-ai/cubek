//! A cube's rows, each owned by a group of its units.

mod base;
mod microkernel;
mod settings;

pub use base::{CubeGroupsRmsNormMicrokernel, GroupSum};
pub use settings::CubeGroupsRmsNormMicrokernelSettings;
