//! The cube scope: a cube's rows, each run of one dealt across a group of its units, and a cube
//! gating the box a product drained into its shared memory.

mod base;
mod boxed;
mod microkernel;

pub use base::*;
pub use boxed::*;
pub use microkernel::*;
