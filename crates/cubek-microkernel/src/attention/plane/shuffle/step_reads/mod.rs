//! Where a plane shuffle's keys and values come from: the lines one step loads, from a float
//! operand or out of a packed cache's words, what a unit holds of them, and how they meet the
//! plane's rows.

mod base;
mod line_deal;
mod packed;
mod tile;

pub use base::{HeldRows, StepReads, StepReadsExpand, StepWalk};
pub use line_deal::LineDeal;
pub(crate) use line_deal::dealt_line;
pub use packed::PackedStepReads;
pub use tile::TileStepReads;
