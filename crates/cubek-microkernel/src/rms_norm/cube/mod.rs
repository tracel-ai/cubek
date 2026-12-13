//! The cube scope: a cube owns a row, its planes each summing a run of it and meeting in shared
//! memory; or a cube holds several rows, each owned by a group of its units
//! ([`CubeGroupsRmsNormMicrokernel`]).

mod base;
mod groups;
mod microkernel;
mod settings;

pub use base::CubeRmsNormMicrokernel;
pub use groups::{CubeGroupsRmsNormMicrokernel, CubeGroupsRmsNormMicrokernelSettings};
pub use settings::CubeRmsNormMicrokernelSettings;
