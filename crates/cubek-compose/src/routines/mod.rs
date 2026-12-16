//! The four scope Routines (`UnitRoutine`, `PlaneRoutine`, `CubeRoutine`, `HypercubeRoutine`)
//! and their four generic Launch Functions.

pub mod cube;
pub mod hypercube;
pub mod plane;
mod shared;
pub mod unit;

pub use cube::{CubeRoutine, cube_kernel};
pub use hypercube::{HypercubeRoutine, hypercube_kernel};
pub use plane::{PlaneRoutine, plane_kernel};
pub use unit::{UnitRoutine, unit_kernel};
