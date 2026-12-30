//! Elementary tile-step readers for dense float tiles and codebook-packed caches with optional
//! QJL residual fix-up ([`CodebookStepReader`], [`TileStepReader`], [`PackedCodebookStepReader`]):
//! the lines one step loads, what a unit holds of them, and how they meet its rows.

mod base;
mod line_deal;
mod packed;
mod residency;
mod tile;

pub use base::{CodebookStepReader, CodebookStepReaderExpand, StepWalk};
pub use line_deal::{DealtRows, HeldRows, LineDeal};
pub use packed::PackedCodebookStepReader;
pub use residency::CodebookResidency;
pub use tile::TileStepReader;
