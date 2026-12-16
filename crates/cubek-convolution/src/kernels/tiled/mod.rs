//! Compositional tiled convolution (`Forward`, `BackwardData`, `BackwardWeight`) built on
//! `cubek-compose` using [`ConvMicrokernelSet`].

mod launch;
mod microkernel;
mod problem;

pub use launch::{CONV_TILED_INVALID, ConvLauncher, ConvTensors};
pub use microkernel::ConvMicrokernelSet;
pub use problem::{ConvBias, ConvRoutineKind, ConvTransform, TiledConvProblem};
