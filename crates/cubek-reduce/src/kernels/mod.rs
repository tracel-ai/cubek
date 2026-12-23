//! The reduce routines on the tile stack: each places a reduce microkernel
//! (`cubek_microkernel::reduce`) over a problem of any rank, reduced along any dim, and launches it.

#[cfg(test)]
#[macro_use]
pub mod testing;

mod binder;
mod blueprint;
mod candidate;
mod composition;
mod domain;
mod executor;
mod key;
mod operation;
mod placement;
mod prepared;
mod problem;
mod routines;
mod select;
mod setting_launcher;
mod strategy;
mod tensors;
mod workspace;

pub use binder::*;
pub use blueprint::*;
pub use candidate::*;
pub use cubek_microkernel::reduce::{BATCH, PARTIALS, REDUCED, SLOTS};
pub use domain::*;
pub use executor::*;
pub use key::*;
pub use operation::*;
pub use placement::*;
pub use prepared::*;
pub use problem::*;
pub use routines::*;
pub use select::*;
pub use setting_launcher::*;
pub use strategy::*;
pub use tensors::*;
pub use workspace::*;
