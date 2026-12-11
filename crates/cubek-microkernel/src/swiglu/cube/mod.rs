//! The cube scope: a cube's rows, each run of one dealt across a group of its units, and a Region
//! of a product its planes drained into memory, gated by the whole cube.

mod base;
mod microkernel;
mod region;
mod region_nvfp4;

pub use base::*;
pub use microkernel::*;
pub use region::*;
pub use region_nvfp4::*;
