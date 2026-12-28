//! Pseudorandom generation lowered onto `cubek-compose`'s unit- and plane-scope routines.

mod launch;
mod problem;
mod select;
mod strategy;

pub use launch::*;
pub use problem::*;
pub use select::select;
pub use strategy::*;
