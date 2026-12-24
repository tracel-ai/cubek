//! Plane-scope generic row-reduce microkernel: one plane owns a run of a row, combining lanes
//! through a single plane reduction.

mod base;
mod microkernel;
mod settings;

pub use base::PlaneRowReduceMicrokernel;
pub use settings::PlaneRowReduceMicrokernelSettings;
