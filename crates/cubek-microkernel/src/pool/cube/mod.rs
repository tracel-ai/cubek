//! The cube scope: one block of a cube's walk, each of its planes taking its rows and each unit
//! its positions and channels.

mod base;
mod microkernel;
mod settings;

pub use base::CubeMaxPoolMicrokernel;
pub use microkernel::*;
pub use settings::CubeMaxPoolMicrokernelSettings;
