//! Storage-tiled tensor relayout ([`Relayout`]), strategy ([`RelayoutStrategy`]), and settings
//! ([`CubeRelayoutRoutineSettings`]).

mod microkernel;
mod operation;
mod routine;
mod strategy;

pub use operation::Relayout;
pub use routine::CubeRelayoutRoutineSettings;
pub use strategy::RelayoutStrategy;
