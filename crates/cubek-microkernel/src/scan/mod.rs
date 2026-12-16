//! Single-task prefix scan microkernels (`Unit`, `Plane`, `Cube`) parameterized by [`Monoid`].

mod cube;
mod plane;
mod strided;
mod unit;

pub use cube::cube_scan_microkernel;
pub use plane::plane_scan_microkernel;
pub use unit::{ScanMicrokernel, unit_scan_microkernel};
