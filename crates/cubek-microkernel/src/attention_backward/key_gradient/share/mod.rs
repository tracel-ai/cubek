//! What shares a walk owned by keys out into the query's gradient: the sharer each plane splits
//! the stage's rows through, and the adder that meets its planes once a stage.

mod adder;
mod sharer;

pub use adder::QueryGradientAdder;
pub use sharer::QueryGradientSharer;
