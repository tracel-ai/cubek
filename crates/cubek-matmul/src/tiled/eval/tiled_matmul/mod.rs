//! The `tiled_matmul` benchmark category: `bf16`, `nvfp4`, `mxfp4`, `mxfp8`, `fp8`, and `c32`
//! across the tiled matmul strategies.

mod benchmark;
mod category;
mod problem;
mod strategy;

pub use benchmark::bench;
pub use category::Category;
pub use problem::{TiledMatmulFormat, TiledMatmulSpec, problems};
pub use strategy::strategies;
