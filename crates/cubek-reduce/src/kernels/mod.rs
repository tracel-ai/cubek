//! Reductions lowered onto `cubek-compose`'s canonical scope routines (`UnitRoutine`,
//! `PlaneRoutine`, `CubeRoutine`, and `HypercubeRoutine`) over a problem of any rank reduced
//! along any axis.

#[cfg(test)]
#[macro_use]
pub mod testing;

mod binder;
mod candidate;
mod domain;
mod executor;
mod key;
mod operation;
mod prepared;
mod problem;
mod select;
mod strategy;
mod tensors;
mod workspace;

pub use binder::*;
pub use candidate::*;
pub use cubek_microkernel::reduce::{BATCH, PARTIALS, REDUCED, SLOTS};
pub use domain::*;
pub use executor::*;
pub use key::*;
pub use operation::*;
pub use prepared::*;
pub use problem::*;
pub use select::*;
pub use strategy::*;
pub use tensors::*;
pub use workspace::*;
