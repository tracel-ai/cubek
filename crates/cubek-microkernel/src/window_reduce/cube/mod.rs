//! Cube-scope windowed reduction: one block of a cube's walk, each plane taking its rows and
//! each unit its positions and channels.

mod base;
mod microkernel;
mod settings;

pub use base::CubeWindowReduceMicrokernel;
pub use settings::CubeWindowReduceMicrokernelSettings;
