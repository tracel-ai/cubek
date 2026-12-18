//! The `swiglu` benchmark category: standalone SwiGLU (plain and encoded NVFP4) and fused gated
//! matmul (`CubeStagedGatedProductRoutine`, float and NVFP4).

mod benchmark;
mod category;
mod problem;
mod strategy;

pub use benchmark::bench;
pub use category::Category;
pub use problem::{SwigluDtype, SwigluKind, SwigluSpec, problems};
pub use strategy::{SwigluStrategy, strategies};
