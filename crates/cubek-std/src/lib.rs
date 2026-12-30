//! Shared kernel foundations: hardware properties ([`Hardware`]), routine and microkernel
//! traits ([`routine`], [`microkernel`]), storage layouts ([`layout`]), launch plans ([`plan`]),
//! retained arrival counters ([`launch::ArrivalCounters`]), execution scopes ([`scope::Scope`]),
//! algebras ([`algebra`]), band visibility ([`band`]), operand metadata and validated operands
//! ([`operand::TensorId`], [`operand::NodeId`], [`operand::StoredOperand`]), output-sink contracts
//! ([`sink`]), and autotune key primitives ([`tune_key::KeyedExtent`], [`tune_key::LineAlignment`]).

pub mod algebra;
pub mod band;
pub mod config;
pub mod cube_count;
#[cfg(feature = "devices")]
pub mod devices;
pub mod launch;
pub mod layout;
pub mod legacy;
pub mod matmul_dimensions;
pub mod microkernel;
pub mod operand;
pub mod plan;
pub mod routine;
pub mod scope;
pub mod selector;
pub mod sink;
pub mod storage;
pub mod tensor;
pub mod tune_key;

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
