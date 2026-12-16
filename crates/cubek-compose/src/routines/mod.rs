//! Scope-level Routines (`UnitRoutine`, `PlaneRoutine`, `CubeRoutine`) and their generic Launch
//! Functions (`unit_kernel`, `plane_kernel`, `cube_kernel`).

mod cube;
mod launch_common;
mod plane;
mod preparer;
mod unit;
mod walked;

pub use cube::{CubeRoutine, cube_kernel};
pub use plane::{PlaneRoutine, plane_kernel};
pub use preparer::max_vector_width_for_tensor;
pub use unit::{UnitRoutine, unit_kernel};
