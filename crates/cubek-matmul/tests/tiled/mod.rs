//! Tests for the routines written on the tile DSL, a folder a scope as `kernels` lays them out.

mod base;
mod cube;
mod finish;
mod grouped_rows;
mod hypercube;
mod indexed;
mod packed;
mod plane;
mod region;
mod rows;
mod storage;
mod strategy;
mod unit;

#[cfg(feature = "benchmarks")]
mod bench_catalog;

pub(crate) use base::*;
