//! The float product's routines, a folder per scope of the microkernel each places, and a folder
//! per routine inside it.

mod cube;
mod hypercube;
mod plane;
mod unit;

#[cfg(test)]
mod composition;
#[cfg(test)]
mod estimates;
#[cfg(test)]
mod packed_alignment;
#[cfg(test)]
mod tests;

pub use cube::*;
pub use hypercube::*;
pub use plane::*;
pub use unit::*;
