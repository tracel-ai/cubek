//! Elementary tile-step readers for dense float tiles and codebook-packed caches with optional
//! QJL residual fix-up ([`CodebookStepReader`], [`TileStepReader`], [`PackedCodebookStepReader`]).

mod base;
mod packed;
mod tile;

pub use base::{CodebookStepReader, CodebookStepReaderExpand, StepWalk};
pub use packed::PackedCodebookStepReader;
pub use tile::TileStepReader;
