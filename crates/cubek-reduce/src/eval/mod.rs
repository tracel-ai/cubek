//! Evaluation and benchmark catalogue for `cubek-reduce`.

#[cfg(feature = "benchmarks")]
pub mod benchmarks;

#[cfg(any(test, feature = "cpu-reference"))]
pub(crate) mod cpu_reference;

pub(crate) mod workspace;
