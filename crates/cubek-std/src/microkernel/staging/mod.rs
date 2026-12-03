//! What every family's staged walk shares, whatever operands it stages: the room its ring of
//! stages is laid out in, how a stage lays out its rows, and what a stage of each operand costs.

mod ring_room;
mod stage_layout;
mod staged_operand;

pub use ring_room::*;
pub use stage_layout::*;
pub use staged_operand::*;
