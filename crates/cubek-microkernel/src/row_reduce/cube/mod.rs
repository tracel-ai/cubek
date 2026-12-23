//! Cube-scope generic row-reduce microkernels: [`CubeRowReduceMicrokernel`] (planes sharing a
//! row across shared memory) and [`CubeGroupsRowReduceMicrokernel`] (arbitrary power-of-two unit
//! groups per row).

mod base;
mod groups;
mod microkernel;
mod settings;

pub use base::CubeRowReduceMicrokernel;
pub use groups::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings, GroupReduce,
};
pub use settings::CubeRowReduceMicrokernelSettings;
