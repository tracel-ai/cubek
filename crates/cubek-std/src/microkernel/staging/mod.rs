//! What every family's staged walk shares, whatever operands it stages: the layout its ring of
//! stages takes, how a stage lays out its rows, what a stage of each operand costs, and
//! the fragment schedules a race tries beside a ring's whole load.

mod fragments_ahead;
mod ring_layout;
mod stage_layout;
mod staged_operand;

pub use fragments_ahead::*;
pub use ring_layout::*;
pub use stage_layout::*;
pub use staged_operand::*;
