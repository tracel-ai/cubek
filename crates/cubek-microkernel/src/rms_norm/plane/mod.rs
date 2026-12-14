//! The plane scope: a plane owns a run of a row, summing across its lanes.

mod base;
mod microkernel;
mod settings;

pub use base::PlaneRmsNormMicrokernel;
pub use settings::PlaneRmsNormMicrokernelSettings;
