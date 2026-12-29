//! Plane-scope generic row-reduce microkernels: [`PlaneRowReduceMicrokernel`] (one plane per row
//! run with plane reduction) and [`dot::PlaneRowDotMicrokernel`] (one unit per row, zero plane
//! shuffles).

mod base;
pub mod dot;
mod microkernel;
mod settings;

pub use base::PlaneRowReduceMicrokernel;
pub use dot::{
    PlaneRowDotMicrokernel, PlaneRowDotMicrokernelSettings, ROW_DOT_NO_DIM, RowDotOperand,
    RowDotWorkItem,
};
pub use settings::PlaneRowReduceMicrokernelSettings;
