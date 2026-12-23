//! Cube-scope unit-group generic row-reduce microkernel: each row is owned by a power-of-two
//! unit group reducing via shuffles, plane slots, or halving in shared memory under any monoid.

mod base;
mod microkernel;
mod settings;

pub use base::{CubeGroupsRowReduceMicrokernel, GroupReduce};
pub use settings::CubeGroupsRowReduceMicrokernelSettings;
