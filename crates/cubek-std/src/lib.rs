//! Shared kernel foundations: hardware properties ([`Hardware`]), execution scopes ([`scope`]),
//! routine and microkernel traits ([`routine`], [`microkernel`]), storage layouts ([`layout`]),
//! caller-owned workspaces ([`workspace`]), retained arrival counters ([`launch::ArrivalCounters`]),
//! and autotune key primitives ([`tune_key::KeyedExtent`], [`tune_key::LineAlignment`]).

pub mod config;
pub mod cube_count;
pub mod devices;
pub mod expr;
pub mod launch;
pub mod layout;
pub mod legacy;
pub mod matmul_dimensions;
pub mod microkernel;
pub mod routine;
pub mod scope;
pub mod selector;
pub mod storage;
pub mod tensor;
pub mod tune_key;
pub mod workspace;

mod error;
mod hardware;
mod input_binding;
mod matrix_layout;
mod size;
mod stage_ident;

pub use error::*;
pub use hardware::*;
pub use input_binding::*;
pub use matrix_layout::*;
pub use size::*;
pub use stage_ident::*;

#[cfg(feature = "benchmarks")]
pub mod eval;
