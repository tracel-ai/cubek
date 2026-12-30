//! A cube staging its keys and values for units that contract them in their registers: the staged
//! walk of a device with no matrix instruction, or of an element none takes.

mod base;
mod cells;
mod microkernel;
mod plan;
mod rows;
mod settings;

pub use base::CubeStagedRegistersDualContractMicrokernel;
pub use settings::CubeStagedRegistersDualContractMicrokernelSettings;
