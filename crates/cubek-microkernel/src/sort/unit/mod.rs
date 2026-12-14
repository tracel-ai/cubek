//! The unit scope: one unit's whole row, sorted in place in its window of the outputs.

mod base;
mod microkernel;
mod settings;

pub use base::UnitSortMicrokernel;
pub use settings::UnitSortMicrokernelSettings;
