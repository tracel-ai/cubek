//! The `rms_norm` benchmark category: decode and prefill rows with plain float and encoded NVFP4
//! outputs across `CubeGroups`, `Plane`, and `Cube` routines.

mod benchmark;
mod category;
mod problem;
mod strategy;

pub use benchmark::bench;
pub use category::Category;
pub use problem::{RmsNormDtype, RmsNormOutput, RmsNormSpec, problems};
pub use strategy::{RmsNormStrategy, strategies};
