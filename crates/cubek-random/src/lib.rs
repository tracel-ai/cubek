//! Tensors filled with random draws: [`random_uniform`], [`random_normal`] and
//! [`random_bernoulli`], each off the seed it is handed, which [`next_seed`] reserves.
//!
//! Each launches through [`kernels::RandomTensor`], an output and its problem, on a routine of
//! [`kernels::RandomRoutine`]: [`kernels::UnitRandomRoutine`] or [`kernels::PlaneRandomRoutine`],
//! as [`kernels::RandomStrategy`] picks.

mod base;
mod bernoulli;
pub mod kernels;
mod normal;
mod tests_utils;
mod uniform;

pub use base::{next_seed, seed};
pub use bernoulli::*;
pub use normal::*;
pub use tests_utils::*;
pub use uniform::*;

#[cfg(feature = "benchmarks")]
pub mod eval;
