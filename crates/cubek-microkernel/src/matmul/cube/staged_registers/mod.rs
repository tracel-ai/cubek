//! A cube staging both operands for units that contract them in their registers: the staged walk of
//! a device with no matrix instruction, or of an element none takes.

mod base;
mod box_side;
mod microkernel;
mod plan;
mod resolved;
mod settings;
mod unit_layout;

pub use base::CubeStagedRegistersMatmulMicrokernel;
pub use box_side::BoxSide;
pub use resolved::{CubeStagedRegistersMatmulResolution, CubeStagedRegistersMatmulResolved};
pub use settings::CubeStagedRegistersMatmulMicrokernelSettings;
pub use unit_layout::MatmulUnitLayout;
