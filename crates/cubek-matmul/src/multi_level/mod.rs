//! Matmul routines written on the batch/global/stage/tile levels.

/// Tensor argument DSL (`MatmulArgs` and friends) shared by the multi-level launch paths.
pub mod args;
/// Components for matrix multiplication
pub mod components;
/// Blueprint, tiling scheme, and precision vocabulary specific to multi-level.
pub mod definition;
/// Legacy shared problem, element types, and setup errors serving `multi_level`.
pub mod shared_definition;
/// Legacy multi-level routine contract.
pub mod routine_contract;
/// Autotune key for the multi-level architecture.
pub mod tune_key;
/// Contains matmul kernels
pub mod routines;
/// Shared memory stages the levels read tiles out of.
pub mod stage;
/// The tile abstraction the innermost level computes on.
pub mod tile;

#[cfg(feature = "benchmarks")]
pub mod eval;

mod cube_dim_resource;
mod instruction;
mod plane_flow;
mod routine;
mod select_kernel;
mod size;
#[allow(clippy::module_inception)]
mod strategy;

pub use cube_dim_resource::*;
pub use instruction::*;
pub use plane_flow::*;
pub use routine::*;
pub use select_kernel::*;
pub use size::*;
pub use strategy::Strategy;
