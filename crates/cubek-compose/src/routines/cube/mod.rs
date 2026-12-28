//! Cube-scope canonical routine ([`CubeRoutine`]) and its scope kernel.

mod base;
mod kernel;
mod region_destination;
mod region_opened_destination;

pub use base::CubeRoutine;
pub use kernel::cube_composition_kernel;
