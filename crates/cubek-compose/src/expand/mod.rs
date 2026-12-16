//! Compile-time expansion engine (`TileTable`, `MicrokernelSet`, `StandardMicrokernelSet`, `expand`).

mod set;
mod tile_table;
mod unroll;

pub use set::{MicrokernelSet, StandardMicrokernelSet};
pub use tile_table::TileTable;
pub use unroll::expand;
