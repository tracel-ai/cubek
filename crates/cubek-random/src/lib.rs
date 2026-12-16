//! Random tensor draws (`random_uniform`, `random_normal`, `random_bernoulli`) implemented as a
//! `DomainTransform` [`MicrokernelSet`](cubek_compose::MicrokernelSet) over `cubek-compose`.

mod launch;
mod microkernel;
mod problem;
mod tests_utils;

pub use launch::{next_seed, random_bernoulli, random_normal, random_uniform, seed};
pub use microkernel::RandomMicrokernelSet;
pub use problem::{RandomProblem, RandomTransform, VALUES};
pub use tests_utils::*;
