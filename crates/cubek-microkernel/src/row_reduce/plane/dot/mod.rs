//! Unit-per-row 2-input dot product microkernel ([`PlaneRowDotMicrokernel`]) with zero plane
//! shuffles.

mod base;
mod microkernel;
mod settings;

pub use base::{PlaneRowDotMicrokernel, ROW_DOT_NO_DIM, RowDotOperand, RowDotWorkItem};
pub use settings::PlaneRowDotMicrokernelSettings;
