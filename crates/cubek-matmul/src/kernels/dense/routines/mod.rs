//! The float product's routines, a folder per scope of the microkernel each places, and a folder
//! per routine inside it.

mod cube;
mod hypercube;
mod plane;
mod unit;

#[cfg(test)]
mod composition;
#[cfg(all(
    test,
    any(feature = "test-hip", feature = "test-cuda", feature = "test-metal")
))]
mod described_cards;
#[cfg(test)]
mod estimates;
#[cfg(test)]
mod tests;

pub use cube::*;
pub use hypercube::*;
pub use plane::*;
pub use unit::*;

#[cfg(test)]
pub(crate) use composition::{Format, Preparer, ROWS, every_routine, machines, pairings, product};
