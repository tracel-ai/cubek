//! The `quant` benchmark category: quantization and dequantization across packed and block-scaled
//! schemes.

mod benchmark;
mod category;
mod problem;
mod strategy;

pub use benchmark::bench;
pub use category::Category;
pub use problem::{QuantSchemeKind, QuantSpec, problems};
pub use strategy::{QuantStrategy, strategies};
