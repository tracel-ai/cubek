//! Tensors filled with random draws: [`random_uniform`], [`random_normal`] and
//! [`random_bernoulli`], each off the seed it is handed, which [`next_seed`] reserves.
//!
//! Each describes a 1-D coordinate-seeded generator as a [`cubek_compose::Composable`] problem
//! and launches it through [`kernels::RandomTensor`] on `cubek-compose`'s unit- or plane-scope
//! routine, as [`RandomStrategy`] picks.

mod base;
mod bernoulli;
pub mod kernels;
mod normal;
mod tests_utils;
mod uniform;

pub use base::{next_seed, seed};
pub use bernoulli::*;
pub use kernels::{RandomKernel, RandomStrategy};
pub use normal::*;
pub use tests_utils::*;
pub use uniform::*;

#[cfg(feature = "benchmarks")]
pub mod eval;
