//! The `attention` benchmark category: prefill and decode shapes across float, paged, FP8, and
//! packed codebook caches.

mod benchmark;
mod category;
mod problem;
mod strategy;

pub use benchmark::bench;
pub use category::Category;
pub use problem::{AttentionDtype, AttentionSpec, DualContractCacheKind, problems};
pub use strategy::strategies;
