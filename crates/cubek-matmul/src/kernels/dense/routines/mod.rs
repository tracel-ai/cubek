//! Matmul settings by scope (`unit`, `plane`, `cube`, `hypercube`) and packed tile dequantizer.

pub(crate) mod cube;
mod hypercube;
mod plane;
mod unit;

#[cfg(test)]
mod estimates;

pub use cube::*;
pub use hypercube::*;
pub use plane::*;
pub use unit::*;
